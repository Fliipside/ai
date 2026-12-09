"""Combine per-recording voice tests, separating identification cases and speech-time errors."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def summarize(manifest_path, gallery_path, results_dir):
    manifest = json.loads(manifest_path.read_text())
    gallery = json.loads(gallery_path.read_text())
    known = {p["id"] for p in gallery["people"]}
    queries = {q["id"]: q for q in manifest["queries"]}
    results, incomplete = {}, []
    for path in results_dir.glob("*.json"):
        try:
            result = json.loads(path.read_text())
        except json.JSONDecodeError:
            incomplete.append(path.name)
            continue
        if result["id"] in queries:
            results[result["id"]] = result
    cases, speech = Counter(), Counter()
    by_environment, by_relation, by_speech_amount = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    expected_speech = Counter()
    expected_cases = sum(len({s["person"] for s in q["segments"]}) for q in queries.values())
    for cid, result in results.items():
        query = queries[cid]
        for segment in query["segments"]:
            expected_speech["known" if segment["person"] in known else "new"] += segment["end"] - segment["start"]
        for case in result["person_cases"]:
            cases[case["outcome"]] += 1
            by_environment[query.get("environment", "unspecified")][case["outcome"]] += 1
            relation = query.get("reference_relation", {}).get(case["person"], "unspecified")
            by_relation[relation][case["outcome"]] += 1
            seconds = sum(s["end"]-s["start"] for s in query["segments"] if s["person"] == case["person"])
            bucket = "under_3s" if seconds < 3 else "3_to_10s" if seconds < 10 else "10s_or_more"
            by_speech_amount[bucket][case["outcome"]] += 1
        speech.update(result.get("speech_seconds", {}))
    def ratio(num, den):
        return round(num / den * 100, 2) if den else None
    correct = cases["correct_known"] + cases["correct_new"]
    return {
        "selected_recordings": len(queries), "completed_recordings": len(results),
        "complete": len(results) == len(queries) and not incomplete,
        "pending_recordings": sorted(queries.keys() - results.keys()), "incomplete_result_files": incomplete,
        "expected_person_appearances": expected_cases, "completed_person_appearances": sum(cases.values()),
        "reference_people": len(known), "case_counts": dict(cases),
        "case_correct_percent": ratio(correct, sum(cases.values())),
        "by_environment": {k: dict(v) for k, v in by_environment.items()},
        "by_reference_relation": {k: dict(v) for k, v in by_relation.items()},
        "by_speaker_speech_amount": {k: dict(v) for k, v in by_speech_amount.items()},
        "gold_speech_seconds": {k: round(v, 3) for k, v in expected_speech.items()},
        "speech_seconds": {k: round(v, 3) for k, v in speech.items()},
        "known_speech_correct_percent": ratio(speech["known_correct"], expected_speech["known"]),
        "known_speech_wrong_person_percent": ratio(speech["known_wrong_person"], expected_speech["known"]),
        "new_speech_wrongly_linked_percent": ratio(speech["new_wrongly_linked"], expected_speech["new"]),
        "mixed_detected_voices": sum(row["outcome"] == "mixed_speakers" for r in results.values() for row in r["rows"]),
        "mixed_voices_linked_to_known": sum(row["outcome"] == "mixed_speakers" and row["predicted"] is not None
                                             for r in results.values() for row in r["rows"]),
        "query_audio_minutes_completed": round(sum(r["audio_seconds"] for r in results.values()) / 60, 2),
        "processing_minutes_total": round(sum(r["seconds"] for r in results.values()) / 60, 2),
        "notes": ["Person-appearance correctness does not imply every utterance was attributed correctly.",
                  "Speech-time metrics score activity per real speaker; independent-channel ownership is used only for grading, never matching.",
                  "These are acoustic activity proxies, not STT sentence or extracted-fact accuracy.",
                  "Different-recording cases use the dataset's speaker IDs; recording dates are not verified.",
                  "References use labeled single-speaker channel excerpts; query diarization gets no gold hints."]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("gallery", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = summarize(args.manifest, args.gallery, args.results)
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
