"""Make a small reproducible real-speech test from OpenSLR LibriSpeech test-clean.

Download https://www.openslr.org/resources/12/test-clean.tar.gz into data/voice_matching/public,
then run this script. Uses 8 reference people and 2 people absent from stored memory.
Different clips are used for reference, individual queries, and simulated meetings.
Recording dates are unknown; this is clean English audiobook speech, not Korean sales calls.
"""
import argparse
import json
import subprocess
import tarfile
import wave
from collections import defaultdict
from pathlib import Path

SOURCE = "https://www.openslr.org/12"


def flac_seconds(stream):
    head = stream.read(42)
    if head[:4] != b"fLaC" or len(head) < 26:
        return 0
    packed = int.from_bytes(head[18:26], "big")
    rate, samples = packed >> 44, packed & ((1 << 36) - 1)
    return samples / rate if rate else 0


def prepare(archive, out):
    out.mkdir(parents=True, exist_ok=True)
    audio = out / "audio"
    audio.mkdir(exist_ok=True)
    candidates = defaultdict(list)
    with tarfile.open(archive, "r:*") as tar:
        for member in tar.getmembers():
            parts = Path(member.name).parts
            if not member.isfile() or not member.name.endswith(".flac") or len(parts) != 5:
                continue
            person, chapter = parts[2], parts[3]
            if flac_seconds(tar.extractfile(member)) >= 8:
                candidates[person].append((chapter, member))
        people = sorted(p for p, clips in candidates.items() if len(clips) >= 3)[:10]
        if len(people) != 10:
            raise ValueError("need 10 people with at least three separate clips of eight seconds")
        manifest = {"source": SOURCE, "license": "CC BY 4.0 (OpenSLR SLR12)",
                    "limits": "Clean English audiobook speech. Dates unknown. Simulated meetings have no overlap.",
                    "references": [], "queries": [], "clips": []}
        by_person = {}
        for index, person in enumerate(people):
            clips = sorted(candidates[person], key=lambda pair: pair[1].name)
            selected = [clips[0]]
            # Prefer different chapters; never reuse the same utterance.
            for _ in range(2):
                remaining = [p for p in clips if p not in selected]
                chapters = {c for c, _ in selected}
                selected.append(next((p for p in remaining if p[0] not in chapters), remaining[0]))
            pid = f"p{index + 1:02d}"
            files = []
            for n, (chapter, member) in enumerate(selected):
                raw = audio / f"{pid}-{n}.flac"
                raw.write_bytes(tar.extractfile(member).read())
                wav = audio / f"{pid}-{n}.wav"
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-t", "10",
                                "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)], check=True)
                with wave.open(str(wav), "rb") as stream:
                    duration = stream.getnframes() / stream.getframerate()
                files.append((str(wav.relative_to(out)), duration))
                manifest["clips"].append({"person": pid, "original": member.name, "chapter": chapter,
                                          "file": str(wav.relative_to(out)), "seconds": duration})
            by_person[pid] = files
            if index < 8:
                manifest["references"].append({"person": pid, "file": files[0][0]})
            manifest["queries"].append({"id": f"single-{pid}", "file": files[1][0],
                                         "segments": [{"person": pid, "start": 0, "end": files[1][1]}]})
        for n, group in enumerate([["p01", "p02", "p09"], ["p03", "p04", "p10"],
                                   ["p05", "p06", "p07", "p08"]], start=1):
            path = audio / f"meeting-{n}.wav"
            segments, frames = [], []
            cursor = 0.0
            for pid in group:
                filename, duration = by_person[pid][2]
                with wave.open(str(out / filename), "rb") as stream:
                    frames.append(stream.readframes(stream.getnframes()))
                segments.append({"person": pid, "start": cursor, "end": cursor + duration})
                frames.append(b"\0" * int(.3 * 16000) * 2)
                cursor += duration + .3
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(b"".join(frames))
            manifest["queries"].append({"id": f"meeting-{n}", "file": str(path.relative_to(out)),
                                         "segments": segments})
    target = out / "manifest.json"
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"기준 8명, 처음 만나는 사람 2명, 시험 녹음 13개 준비: {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/voice_matching/public/test-clean.tar.gz"))
    parser.add_argument("--out", type=Path, default=Path("data/voice_matching/public"))
    args = parser.parse_args()
    prepare(args.archive, args.out)


if __name__ == "__main__":
    main()
