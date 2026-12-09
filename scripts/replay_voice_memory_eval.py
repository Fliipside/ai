"""Replay analyzed recordings through real memory updates, with no gold identities used for linking.

Starts with no stored people. Stores /extract's real voiceprints, then sends them back for
later calls. Gold speaker IDs are used only after each decision to score it.
Uses the existing analysis cache; no audio inference, STT, or LLM calls.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.features.memory.service import ExtractionService
from app.features.memory.voice_matching import MIN_SIMILARITY, MIN_MARGIN
from app.providers.diarization.pyannote import embedder_name
from app.schemas.memory import ExtractRequest, MemoryState
from app.schemas.voice import Diarization
from scripts.voice_matching_eval import NoLLM, speaker_truth


def cached_analysis(query, cache, model, step, improved=False):
    digest = hashlib.sha256(Path(query["file"]).read_bytes()).hexdigest()
    settings = [model, step, embedder_name(model), query.get("offset", 0)]
    if improved:
        settings.append("channels-quality-v3")
    key = hashlib.sha256((digest + json.dumps(settings)).encode()).hexdigest()
    return json.loads((cache / f"{key}.json").read_text())


def replay(manifest, cache, model, step, improved=False):
    memory = MemoryState()
    seen_real, voice_origins, observed_owners = set(), {}, defaultdict(set)
    results, pending = [], []
    total_counts, by_env = Counter(), defaultdict(Counter)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for n, query in enumerate(manifest["queries"]):
        try:
            analyzed = cached_analysis(query, cache, model, step, improved)
        except FileNotFoundError:
            pending.append(query["id"])
            # Preserve chronology: later calls cannot be scored as a complete replay yet.
            break
        diarization = Diarization.model_validate(analyzed["diarization"])
        before = {p.id for p in memory.people}
        before_origins = {p: set(v) for p, v in voice_origins.items()}
        truth, _ = speaker_truth(analyzed, query)
        predictions = {}
        if diarization.turns:
            request = ExtractRequest.model_validate({
                "company": "voice-replay", "memory": memory.model_dump(mode="json"),
                "conversation": {"id": query["id"], "kind": "call", "title": "voice-replay",
                                 "occurred_at": (start + timedelta(days=n)).isoformat(),
                                 "voices": analyzed["voices"],
                                 "utterances": [{"id": f"{query['id']}-u{i}", "speaker": t.speaker,
                                                 "role": "customer", "start": t.start, "end": t.end,
                                                 "text": "음성 비교 시험"}
                                                for i, t in enumerate(diarization.turns)]}})
            result = ExtractionService(NoLLM(t.speaker for t in diarization.turns)).extract(request)
            predictions = {label: p.id for p in result.people for cid, label in p.appearances if cid == query["id"]}
            people = {p.id: p for p in memory.people}
            people.update({p.id: p for p in result.people})
            memory = MemoryState(people=list(people.values()), facts=[],
                                 conversations=[*memory.conversations, request.conversation.model_dump(
                                     exclude={"utterances", "voices"})])
        rows = []
        for speaker in sorted({t.speaker for t in diarization.turns}):
            real, purity = truth.get(speaker, (None, 0))
            pid = predictions.get(speaker)
            origin = before_origins.get(pid, set())
            if purity < .8:
                outcome = "mixed_speakers"
            elif pid is None:
                outcome = "unattributed"
            elif real in seen_real:
                outcome = ("correct_revisit" if pid in before and origin == {real}
                           else "linked_to_mixed_record" if pid in before and real in origin
                           else "wrong_person" if pid in before else "missed_revisit")
            else:
                outcome = "new_wrongly_merged" if pid in before else "correct_new"
            rows.append({"speaker": speaker, "real_person": real, "purity": round(purity, 4),
                         "stored_person": pid, "outcome": outcome,
                         "stored_voice_owners_before": sorted(origin)})
        cases = []
        for person in sorted({s["person"] for s in query["segments"]}):
            observed = [r for r in rows if r["real_person"] == person and r["purity"] >= .8]
            if not observed:
                outcome = "undetected_or_mixed"
            else:
                outcomes = {r["outcome"] for r in observed}
                outcome = next((s for s in ["wrong_person", "linked_to_mixed_record", "new_wrongly_merged", "missed_revisit", "unattributed"] if s in outcomes),
                               "correct_revisit" if person in seen_real else "correct_new")
            cases.append({"person": person, "seen_before": person in seen_real, "outcome": outcome})
            total_counts[outcome] += 1
            by_env[query.get("environment", "unspecified")][outcome] += 1
        # Register provenance only after the production decision has been scored.
        # Voice references never change in production, so later wrong links do not redefine
        # the original owner's identity. Mixed first references stay marked as mixed.
        for speaker, pid in predictions.items():
            votes = Counter()
            for turn in diarization.turns:
                if turn.speaker != speaker:
                    continue
                for gold in query["segments"]:
                    votes[gold["person"]] += max(0.0, min(turn.end, gold["end"]) - max(turn.start, gold["start"]))
            total = sum(votes.values())
            owners = ({query["channel_speakers"][speaker]}
                      if analyzed.get("route") == "independent_channels" and speaker in query.get("channel_speakers", {})
                      else {person for person, seconds in votes.items() if total and seconds / total >= .2})
            observed_owners[pid].update(owners)
            if pid not in before:
                voice_origins[pid] = owners
        seen_real.update(s["person"] for s in query["segments"])
        results.append({"id": query["id"], "environment": query.get("environment"), "person_cases": cases, "rows": rows})
    pure_profiles = defaultdict(list)
    for pid, owners in voice_origins.items():
        if len(owners) == 1:
            pure_profiles[next(iter(owners))].append(pid)
    summary = {"complete": len(results) == len(manifest["queries"]), "recordings": len(results),
               "expected_recordings": len(manifest["queries"]), "pending_at": pending,
               "step": step, "improved": improved, "min_similarity": MIN_SIMILARITY, "min_margin": MIN_MARGIN, "real_people_seen": len(seen_real), "stored_people": len(memory.people),
               "person_case_counts": dict(total_counts), "by_environment": {k: dict(v) for k, v in by_env.items()},
               "wrongly_merged_stored_people": sum(len(v) > 1 for v in observed_owners.values()),
               "initially_mixed_voice_profiles": sum(len(v) > 1 for v in voice_origins.values()),
               "real_people_split_into_multiple_profiles": sum(len(v) > 1 for v in pure_profiles.values()),
               "duplicate_profiles": sum(len(v)-1 for v in pure_profiles.values() if len(v)>1),
               "notes": ["Starts empty; production voiceprints are saved unchanged and returned on each next call.",
                         "No gold speaker IDs, names, channels, or reference labels are passed to matching.",
                         "File order is a simulated arrival order; actual recording dates are unknown.",
                         "Channel ownership is used only for grading independent-channel results; mono grading uses >=20% labeled speech overlap."]}
    return {"summary": summary, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--step", type=float, default=.25)
    parser.add_argument("--improved", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = replay(json.loads(args.manifest.read_text()), args.cache, get_settings().pyannote_model, args.step, args.improved)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
