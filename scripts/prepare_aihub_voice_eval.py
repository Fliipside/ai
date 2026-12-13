"""Select half of AI Hub indoor/outdoor files, with disjoint reference and query speech.

Only the selected files provide reference audio. Queries use the original full conversation,
except the reference prefix (at most 120 seconds), which is excluded to prevent leakage.
Gold channel/speaker labels are used only to prepare clean references and score predictions.
"""
import argparse
import hashlib
import json
import random
import subprocess
import unicodedata
import wave
from collections import Counter
from pathlib import Path


def seconds(value):
    return float(str(value).replace(",", ""))


def nfc(text):
    return unicodedata.normalize("NFC", text)


def subtract(spans, others):
    result = []
    for start, end in spans:
        pieces = [(start, end)]
        for a, b in others:
            pieces = [(x, min(y, a)) for x, y in pieces if x < a and min(y, a) > x] + [
                (max(x, b), y) for x, y in pieces if y > b and y > max(x, b)]
        result.extend(pieces)
    return result


def prepare(root, out, seed, selected_files=None):
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    labels = {p.stem: p for p in root.rglob("*.json")}
    selected, inventory = [], []
    for environment in ["실내", "실외"]:
        folder = next(p for p in root.rglob("*") if p.is_dir() and nfc(p.name).endswith(environment)
                      and "원천데이터" in nfc(str(p)))
        files = sorted(folder.glob("*.wav"))
        chosen = sorted(p for p in files if str(p.resolve()) in selected_files) if selected_files is not None else sorted(rng.sample(files, len(files) // 2))
        inventory.append({"environment": environment, "available": len(files), "selected": len(chosen)})
        for path in chosen:
            data = json.loads(labels[path.stem].read_text(encoding="utf-8-sig"))
            with wave.open(str(path)) as wav:
                duration, rate, channels = wav.getnframes() / wav.getframerate(), wav.getframerate(), wav.getnchannels()
            segments = [{"person": "p" + data[u["SpeakerNo"]]["ID"],
                         "start": seconds(u["StartTime"]), "end": min(seconds(u["EndTime"]), duration)}
                        for u in data["Conversation"] if seconds(u["EndTime"]) > seconds(u["StartTime"])
                        and seconds(u["StartTime"]) < duration and seconds(u["EndTime"]) > 0]
            selected.append({"file": str(path.resolve()), "label": str(labels[path.stem].resolve()),
                             "id": "call-" + hashlib.sha256(path.name.encode()).hexdigest()[:12],
                             "environment": environment, "duration": duration, "rate": rate, "channels": channels,
                             "speaker_channels": {"p" + data[f"Speaker{c+1}"]["ID"]: c for c in range(2)},
                             "segments": segments})
    # Select the gallery once, before any predictions. About one fifth of the people remain new.
    people = sorted({s["person"] for record in selected for s in record["segments"]})
    holdout = set(rng.sample(people, max(1, round(len(people) * .2))))
    references, excluded, insufficient = [], {}, []
    refdir = out / "references"
    refdir.mkdir(exist_ok=True)
    for person in people:
        if person in holdout:
            continue
        options = []
        for record in selected:
            mine = [(max(0, s["start"]), min(120, s["end"])) for s in record["segments"]
                    if s["person"] == person and s["start"] < 120]
            others = [(s["start"], s["end"]) for s in record["segments"] if s["person"] != person]
            pure = sorted(subtract(mine, others), key=lambda t: t[1] - t[0], reverse=True)
            pure = [(a, b) for a, b in pure if b - a >= 1]
            if record["duration"] >= 180 and sum(b-a for a,b in pure) >= 10:
                options.append((sum(b-a for a,b in pure), record, pure))
        if not options:
            insufficient.append(person)
            continue
        _, record, spans = max(options, key=lambda entry: entry[0])
        picked, remaining = [], 30.0
        for start, end in spans:
            picked.append((start, min(end, start + remaining)))
            remaining -= picked[-1][1] - start
            if remaining <= 0:
                break
        picked.sort()
        # Read only selected speaker's channel. This represents a known, clean stored voice;
        # queries are downmixed by the normal analysis path and get no channel/speaker hints.
        raw = out / "reference-source.wav"
        channel = record["speaker_channels"][person]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", record["file"],
                        "-t", "120", "-af", f"pan=mono|c0=c{channel}", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(raw)], check=True)
        frames = []
        with wave.open(str(raw), "rb") as wav:
            for start, end in picked:
                wav.setpos(int(start * wav.getframerate()))
                frames.append(wav.readframes(int((end-start) * wav.getframerate())))
        dest = refdir / f"{person}.wav"
        with wave.open(str(dest), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"".join(frames))
        references.append({"person": person, "file": str(dest.resolve()), "source_id": record["id"],
                           "seconds": round(sum(b-a for a,b in picked), 3)})
        excluded[record["id"]] = 121.0
    (out / "reference-source.wav").unlink(missing_ok=True)
    reference_source = {r["person"]: r["source_id"] for r in references}
    queries = []
    for record in selected:
        offset = excluded.get(record["id"], 0)
        segments = [{**s, "start": max(0, s["start"] - offset), "end": s["end"] - offset}
                    for s in record["segments"] if s["end"] > offset]
        queries.append({"id": record["id"], "file": record["file"], "offset": offset,
                        "segments": segments, "environment": record["environment"],
                        "reference_relation": {p: "within_recording" if reference_source.get(p) == record["id"]
                                               else "different_recording" if p in reference_source else "new_person"
                                               for p in sorted({s["person"] for s in segments})}})
    manifest = {"source": "User-downloaded AI Hub 감정이 태깅된 자유대화 (성인), indoor/outdoor samples",
                "selection_seed": seed, "inventory": inventory, "selected_files": len(selected),
                "original_audio_hours": round(sum(r["duration"] for r in selected)/3600, 3),
                "query_audio_hours": round(sum(r["duration"] - excluded.get(r["id"], 0) for r in selected)/3600, 3),
                "people": len(people), "held_out_people": sorted(holdout), "insufficient_reference_people": insufficient,
                "reference_method": "up to 30s of labeled, nonoverlapping speech in a separate speaker channel; query prefix excluded",
                "references": references, "queries": queries,
                "notes": "Same-recording and different-recording recognition are reported separately. Dates are not verified."}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k not in ["references", "queries"]}, ensure_ascii=False))
    print("reference_people", len(references), "relation_cases", dict(Counter(v for q in queries for v in q["reference_relation"].values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/voice_matching/aihub_half"))
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--selection-manifest", type=Path, help="reuse exactly the source file selection of a saved manifest")
    args = parser.parse_args()
    selected = ({q["file"] for q in json.loads(args.selection_manifest.read_text())["queries"]}
                if args.selection_manifest else None)
    prepare(args.root, args.out, args.seed, selected)
