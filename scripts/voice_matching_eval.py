"""Test real voiceprints against simulated backend storage, without STT or an LLM.

Manifest: {"references": [{"person": "p1", "file": "p1-reference.wav"}],
           "queries": [{"id": "another-recording", "file": "query.wav",
                        "segments": [{"person": "p1", "start": 0, "end": 12}]}]}
Paths are relative to the manifest. Ground truth is used for scoring only.
"""

import argparse
import asyncio
import hashlib
import json
import sys
import subprocess
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.features.memory.service import ExtractionService
from app.features.memory.voice_matching import MIN_MARGIN, MIN_SIMILARITY, usable
from app.features.voice.pipeline import VoicePipeline
from app.features.voice.speaker_id import cosine_similarity
from app.providers.diarization.pyannote import PyannoteDiarizer
from app.providers.speaker_embedding.pyannote import PyannoteEmbedder
from app.schemas.memory import ExtractRequest, MemoryState, Person
from app.schemas.voice import Diarization, Voiceprint
from app.utils.audio import to_wav_16k, to_wav_16k_mono, wav_duration


class NoLLM:
    name = "fixture:no-llm"

    def __init__(self, speakers=()):
        self.speakers = list(dict.fromkeys(speakers))

    def generate(self, system, prompt, schema):
        # Extraction synthesizes missing customer rows itself. No names or gold identities
        # are sent to the service; only the real voiceprints decide who is who.
        from app.schemas.memory import ExtractedPerson
        return schema(people=[ExtractedPerson(speaker=s, known_person_id=None, name=None, surname=None,
                                             title=None, role_in_deal="unknown") for s in self.speakers],
                      facts=[], resolved_promise_ids=[])


def ground_truth(turns, segments):
    """Dominant real person per detected speaker, plus purity and undetected people."""
    overlap = {}
    for turn in turns:
        votes = overlap.setdefault(turn.speaker, Counter())
        for segment in segments:
            votes[segment["person"]] += max(0.0, min(turn.end, segment["end"]) - max(turn.start, segment["start"]))
    result = {}
    for speaker, votes in overlap.items():
        if sum(votes.values()):
            person, seconds = votes.most_common(1)[0]
            result[speaker] = (person, seconds / sum(votes.values()))
    heard = {person for person, purity in result.values() if purity >= .8}
    return result, {s["person"] for s in segments} - heard


def speaker_truth(analyzed, query):
    """Ground truth is consulted only for scoring, never for the production decision.

    The AI Hub annotation identifies the physical owner of each isolated microphone
    channel. A VAD false positive on a quiet track must not be called a different person's
    voice just because the other participant was speaking at that time.
    """
    turns = Diarization.model_validate(analyzed["diarization"]).turns
    if analyzed.get("route") == "independent_channels" and query.get("channel_speakers"):
        truth = {label: (query["channel_speakers"][label], 1.0)
                 for label in {t.speaker for t in turns} if label in query["channel_speakers"]}
        return truth, {s["person"] for s in query["segments"]} - {p for p, _ in truth.values()}
    return ground_truth(turns, query["segments"])


def compare(memory, analyzed, query):
    """Run the production extraction service using real voices and anonymous placeholder text."""
    diarization = Diarization.model_validate(analyzed["diarization"])
    voices = {s: Voiceprint.model_validate(v) for s, v in analyzed["voices"].items() if v is not None}
    if not diarization.turns:
        return {"id": query["id"], "rows": [],
                "undetected_people": sorted({s["person"] for s in query["segments"]}),
                "person_cases": [{"person": p, "outcome": "undetected_or_mixed",
                                  "reference_relation": query.get("reference_relation", {}).get(p, "unspecified")}
                                 for p in sorted({s["person"] for s in query["segments"]})],
                "environment": query.get("environment", "unspecified"),
                "speech_seconds": {"gold_speech": sum(s["end"]-s["start"] for s in query["segments"]),
                                   "undetected": sum(s["end"]-s["start"] for s in query["segments"])},
                "seconds": analyzed["seconds"], "audio_seconds": analyzed["audio_seconds"]}
    request = ExtractRequest.model_validate({
        "company": "voice-test", "memory": memory.model_dump(mode="json"),
        "conversation": {"id": query["id"], "kind": "meeting", "title": "voice-test",
                         "occurred_at": datetime.now(timezone.utc).isoformat(),
                         "voices": {s: v.model_dump() for s, v in voices.items()},
                         "utterances": [{"id": f"{query['id']}-u{n}", "start": t.start, "end": t.end,
                                         "speaker": t.speaker, "role": "customer", "text": "음성 비교 시험"}
                                        for n, t in enumerate(diarization.turns)]}})
    result = ExtractionService(NoLLM(t.speaker for t in diarization.turns)).extract(request)
    predicted = {label: p.id for p in result.people for cid, label in p.appearances if cid == query["id"]}
    truth, missing = speaker_truth(analyzed, query)
    ids = {p.id for p in memory.people}
    rows = []
    for label in sorted({t.speaker for t in diarization.turns}):
        expected, purity = truth.get(label, (None, 0.0))
        chosen = predicted.get(label)
        actual = chosen if chosen in ids else None
        scores = sorted([(cosine_similarity(voices[label].vector, p.voiceprint.vector), p.id)
                         for p in memory.people if label in voices and p.voiceprint
                         and usable(voices[label]) and usable(p.voiceprint)
                         and voices[label].engine == p.voiceprint.engine
                         and len(voices[label].vector) == len(p.voiceprint.vector)], reverse=True)
        if purity < .8:
            outcome = "mixed_speakers"
        elif expected in ids:
            outcome = "correct_known" if actual == expected else "missed_known" if actual is None else "wrong_person"
        else:
            outcome = "correct_new" if actual is None else "wrong_person"
        rows.append({"speaker": label, "expected": expected, "predicted": actual,
                     "purity": round(purity, 4), "outcome": outcome,
                     "best": {"person": scores[0][1], "score": round(scores[0][0], 4)} if scores else None,
                     "runner_up": round(scores[1][0], 4) if len(scores) > 1 else None})
    cases = []
    for person in sorted({s["person"] for s in query["segments"]}):
        observed = [r for r in rows if r["expected"] == person and r["purity"] >= .8]
        if not observed:
            outcome = "undetected_or_mixed"
        elif any(r["outcome"] == "wrong_person" for r in observed):
            outcome = "wrong_person"
        elif any(r["outcome"] == "missed_known" for r in observed):
            outcome = "missed_known"
        else:
            outcome = "correct_known" if person in ids else "correct_new"
        cases.append({"person": person, "outcome": outcome})
    for case in cases:
        case["reference_relation"] = query.get("reference_relation", {}).get(case["person"], "unspecified")
    speech = Counter()
    for gold in query["segments"]:
        total = gold["end"] - gold["start"]
        overlapping = [t for t in diarization.turns if t.end > gold["start"] and t.start < gold["end"]]
        if analyzed.get("route") == "independent_channels" and query.get("channel_speakers"):
            # A different microphone's activity cannot cover this person's missing speech.
            # Ownership annotations are grading data only; production predictions are complete.
            overlapping = [t for t in overlapping if query["channel_speakers"].get(t.speaker) == gold["person"]]
        boundaries = sorted({gold["start"], gold["end"],
                             *(max(gold["start"], t.start) for t in overlapping),
                             *(min(gold["end"], t.end) for t in overlapping)})
        for start, end in zip(boundaries, boundaries[1:]):
            active = [t for t in overlapping if t.start < end and t.end > start]
            actual = {predicted.get(t.speaker) for t in active}
            matched = actual & ids
            if not active:
                category = "undetected"
            elif gold["person"] in ids:
                category = ("known_correct" if gold["person"] in actual else
                            "known_wrong_person" if matched else "known_unlinked")
            else:
                own_new = any(predicted.get(t.speaker) not in ids and
                              truth.get(t.speaker, (None,))[0] == gold["person"] for t in active)
                category = "new_unlinked" if own_new or not matched else "new_wrongly_linked"
            speech[category] += end-start
        speech["gold_speech"] += total
    return {"id": query["id"], "rows": rows, "undetected_people": sorted(missing), "person_cases": cases,
            "environment": query.get("environment", "unspecified"),
            "route": analyzed.get("route", "mono_diarization"),
            "speech_seconds": {k: round(v, 3) for k, v in speech.items()},
            "seconds": analyzed["seconds"], "audio_seconds": analyzed["audio_seconds"]}


async def analyze(path, pipeline, cache_dir, offset=0, cache_only=False, improved=False):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    settings = [pipeline.diarizer.model, pipeline.diarizer.segmentation_step, pipeline.embedder.name, offset]
    if improved:
        settings.append("channels-quality-v3")
    key = hashlib.sha256((digest + json.dumps(settings)).encode()).hexdigest()
    cache = cache_dir / f"{key}.json"
    if cache.is_file():
        return json.loads(cache.read_text())
    if cache_only:
        raise FileNotFoundError("audio analysis is not cached yet")
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "source.wav"
        start = time.monotonic()
        if improved:
            if offset:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(offset), "-i", str(path),
                                "-ar", "16000", "-c:a", "pcm_s16le", str(source)], check=True)
            else:
                to_wav_16k(path, source)
            independent = await pipeline._independent_speakers(source, Path(tmp))
        else:
            independent = None
        if independent is not None:
            channels, voices = independent
            diarization = Diarization(turns=channels.turns)
            duration = wav_duration(source)
            route = "independent_channels"
        else:
            wav = Path(tmp) / "audio.wav"
            if improved:
                to_wav_16k_mono(source, wav)
            elif offset:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(offset), "-i", str(path),
                                "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)], check=True)
            else:
                to_wav_16k_mono(path, wav)
            if improved:
                diarization, voices = await pipeline._mono_speakers(wav)
            else:
                diarization = pipeline.diarizer.diarize(wav)
                voices = await pipeline._speaker_voices(wav, diarization)
            duration = wav_duration(wav)
            route = "mono_diarization"
        result = {"diarization": diarization.model_dump(),
                  "voices": {s: voices[s].model_dump() if s in voices else None
                             for s in {t.speaker for t in diarization.turns}},
                  "route": route, "seconds": round(time.monotonic() - start, 3), "audio_seconds": duration}
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result))
    return result


async def run(args):
    import torch
    torch.set_num_threads(args.threads)
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    settings = get_settings()
    token = settings.hf_token.get_secret_value()
    pipeline = VoicePipeline(None, PyannoteDiarizer(token, settings.pyannote_model, args.step),
                             PyannoteEmbedder(token, settings.pyannote_model))
    cache_dir = args.cache_dir or args.out.parent / "voice-cache"
    signature = hashlib.sha256((json.dumps(manifest["references"], sort_keys=True) + pipeline.embedder.name).encode()).hexdigest()
    people = []
    seen = set()
    if args.gallery and args.gallery.is_file():
        saved = json.loads(args.gallery.read_text())
        if saved["reference_signature"] != signature:
            raise ValueError("gallery belongs to different reference files or model")
        people = [Person.model_validate(p) for p in saved["people"]]
    else:
        for ref in manifest["references"]:
            if ref["person"] in seen:
                raise ValueError("reference person ids must be unique")
            seen.add(ref["person"])
            analysis = await analyze(manifest_path.parent / ref["file"], pipeline, cache_dir)
            voices = analysis["voices"]
            # A reference must contain only one person. Don't silently select one of several voices.
            if len(voices) != 1:
                raise ValueError(f"reference {ref['person']}: expected one speaker, got {len(voices)}")
            reference_voice = Voiceprint.model_validate(next(iter(voices.values())))
            if not usable(reference_voice):
                raise ValueError(f"reference {ref['person']}: unusable voiceprint")
            people.append(Person(id=ref["person"], name=None, title=None, role_in_deal="unknown", appearances=[],
                                 voiceprint=reference_voice))
            print(f"기준 목소리 준비 {len(people)}/{len(manifest['references'])}", flush=True)
        if args.gallery:
            args.gallery.parent.mkdir(parents=True, exist_ok=True)
            args.gallery.write_text(json.dumps({"reference_signature": signature,
                                               "people": [p.model_dump() for p in people]}))
    if args.references_only:
        print(f"기준 목소리 {len(people)}명 저장 완료", flush=True)
        return
    memory = MemoryState(people=people)
    results = []
    queries = manifest["queries"][args.shard_index::args.shards]
    if args.reverse:
        queries.reverse()
    for query in queries:
        try:
            analysis = await analyze(manifest_path.parent / query["file"], pipeline, cache_dir, query.get("offset", 0), args.cached_only, args.improved)
        except FileNotFoundError:
            if args.cached_only:
                print(f"{query['id']}: 분석 대기", flush=True)
                continue
            raise
        if "segments" not in query:
            query = query | {"segments": [{"person": query["person"], "start": 0,
                                           "end": analysis["audio_seconds"]}]}
        result = compare(memory, analysis, query)
        results.append(result)
        detail_dir = args.out.parent / f"queries-step{args.step}"
        detail_dir.mkdir(parents=True, exist_ok=True)
        (detail_dir / f"{query['id']}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"{query['id']}: {dict(Counter(r['outcome'] for r in result['rows']))}", flush=True)
    counts = Counter(row["outcome"] for result in results for row in result["rows"])
    speech = Counter()
    for result in results:
        speech.update(result.get("speech_seconds", {}))
    summary = {"step": args.step, "threshold": MIN_SIMILARITY, "margin": MIN_MARGIN,
               "reference_people": len(people), "recordings": len(results), "counts": dict(counts),
               "shard": args.shard_index, "shards": args.shards,
               "speech_seconds": {k: round(v, 3) for k, v in speech.items()},
               "person_cases": dict(Counter(c["outcome"] for r in results for c in r["person_cases"])),
               "mixed_speakers_linked_to_known": sum(row["outcome"] == "mixed_speakers" and row["predicted"] is not None
                                                      for r in results for row in r["rows"]),
               "undetected_people": sum(len(r["undetected_people"]) for r in results),
               "query_audio_seconds": round(sum(r["audio_seconds"] for r in results), 2),
               "processing_seconds": round(sum(r["seconds"] for r in results), 2)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"source": manifest.get("source"), "summary": summary, "results": results},
                                   ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/voice_matching/results.json"))
    parser.add_argument("--step", type=float, default=.5, choices=[.1, .25, .5])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--improved", action="store_true", help="run the channel-preserving, validated voice path")
    parser.add_argument("--cached-only", action="store_true", help="only rescore existing audio analyses; never run a model")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--gallery", type=Path, help="saved reference voiceprints, reused across query settings")
    parser.add_argument("--references-only", action="store_true")
    parser.add_argument("--reverse", action="store_true", help="process the selected shard in reverse order")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard_index < args.shards:
        parser.error("shard-index must be between 0 and shards-1")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
