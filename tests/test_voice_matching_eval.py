from scripts.voice_matching_eval import ground_truth
from app.schemas.voice import SpeakerTurn


def test_one_detected_speaker_covering_two_real_people_is_marked_impure():
    truth, missing = ground_truth([SpeakerTurn(start=0, end=20, speaker="A")],
                                 [{"person": "p1", "start": 0, "end": 10},
                                  {"person": "p2", "start": 10, "end": 20}])
    assert truth["A"][1] == .5
    assert missing == {"p1", "p2"}


def test_speaker_order_is_scored_by_time_and_missing_people_are_counted():
    truth, missing = ground_truth([SpeakerTurn(start=10, end=20, speaker="A"),
                                  SpeakerTurn(start=0, end=9, speaker="B")],
                                 [{"person": "p1", "start": 0, "end": 10},
                                  {"person": "p2", "start": 10, "end": 20},
                                  {"person": "p3", "start": 20, "end": 30}])
    assert truth == {"A": ("p2", 1.0), "B": ("p1", 1.0)}
    assert missing == {"p3"}


def test_mixed_voice_link_is_not_scored_as_a_correct_person():
    from app.schemas.memory import MemoryState, Person
    from app.schemas.voice import Voiceprint
    from scripts.voice_matching_eval import compare

    memory = MemoryState(people=[Person(id="p1", name=None, title=None, role_in_deal="unknown",
                                        appearances=[], voiceprint=Voiceprint(engine="test", vector=[1, 0]))])
    result = compare(memory, {"diarization": {"turns": [{"speaker": "A", "start": 0, "end": 20}]},
                              "voices": {"A": {"engine": "test", "vector": [1, 0]}},
                              "seconds": 1, "audio_seconds": 20},
                     {"id": "q1", "segments": [{"person": "p1", "start": 0, "end": 10},
                                                  {"person": "p2", "start": 10, "end": 20}]})
    assert result["person_cases"] == [{"person": "p1", "outcome": "undetected_or_mixed", "reference_relation": "unspecified"},
                                      {"person": "p2", "outcome": "undetected_or_mixed", "reference_relation": "unspecified"}]
    assert result["rows"][0]["predicted"] == "p1"
    assert result["rows"][0]["outcome"] == "mixed_speakers"
    assert result["speech_seconds"]["known_correct"] == 10
    assert result["speech_seconds"]["new_wrongly_linked"] == 10


def test_aihub_times_with_thousands_separator_and_reference_overlap_exclusion():
    from scripts.prepare_aihub_voice_eval import seconds, subtract
    assert seconds("1,002.22") == 1002.22
    assert subtract([(0, 10)], [(2, 4), (6, 8)]) == [(0, 2), (4, 6), (8, 10)]
    assert subtract([(0, 3)], [(0, 4)]) == []


def test_summary_keeps_partial_status_and_separates_person_success_from_speech_errors(tmp_path):
    import json
    from scripts.summarize_voice_matching import summarize

    manifest = tmp_path / "manifest.json"
    gallery = tmp_path / "gallery.json"
    results = tmp_path / "results"
    results.mkdir()
    manifest.write_text(json.dumps({"queries": [
        {"id": "q1", "environment": "실내", "reference_relation": {"p1": "different_recording", "p2": "new_person"},
         "segments": [{"person": "p1", "start": 0, "end": 10}, {"person": "p2", "start": 10, "end": 20}]},
        {"id": "q2", "segments": [{"person": "p1", "start": 0, "end": 10}]}
    ]}))
    gallery.write_text(json.dumps({"people": [{"id": "p1"}]}))
    (results / "q1.json").write_text(json.dumps({
        "id": "q1", "person_cases": [{"person": "p1", "outcome": "correct_known"},
                                        {"person": "p2", "outcome": "correct_new"}],
        "speech_seconds": {"known_correct": 9, "known_wrong_person": 1, "new_wrongly_linked": 2,
                           "new_unlinked": 8}, "rows": [], "audio_seconds": 20, "seconds": 1}))
    result = summarize(manifest, gallery, results)
    assert not result["complete"]
    assert result["pending_recordings"] == ["q2"]
    assert (result["expected_person_appearances"], result["completed_person_appearances"]) == (3, 2)
    assert result["case_correct_percent"] == 100
    assert result["known_speech_correct_percent"] == 90
    assert result["new_speech_wrongly_linked_percent"] == 20


def test_replay_saves_real_output_before_recognizing_the_next_recording(monkeypatch, tmp_path):
    from scripts import replay_voice_memory_eval as module

    def analyzed(label, vector, duration=10):
        return {"diarization": {"turns": [{"speaker": label, "start": 0, "end": duration}]},
                "voices": {label: {"engine": "test", "vector": vector}}, "seconds": 1, "audio_seconds": duration}
    replies = {"q1": analyzed("A", [1, 0]), "q2": analyzed("changed-label", [1, .01]),
               "q3": analyzed("A", [0, 1])}
    monkeypatch.setattr(module, "cached_analysis", lambda q, *args: replies[q["id"]])
    manifest = {"queries": [{"id": cid, "segments": [{"person": person, "start": 0, "end": 10}]}
                             for cid, person in [("q1", "real-1"), ("q2", "real-1"), ("q3", "real-2")]]}
    report = module.replay(manifest, tmp_path, "test", .25)
    assert report["summary"]["complete"]
    assert report["summary"]["person_case_counts"] == {"correct_new": 2, "correct_revisit": 1}
    assert report["summary"]["stored_people"] == 2
    assert report["results"][0]["rows"][0]["stored_person"] == report["results"][1]["rows"][0]["stored_person"]


def test_replay_does_not_credit_a_mixed_stored_voice_as_the_right_person(monkeypatch, tmp_path):
    from scripts import replay_voice_memory_eval as module

    replies = {
        "q1": {"diarization": {"turns": [{"speaker": "A", "start": 0, "end": 20}]},
               "voices": {"A": {"engine": "test", "vector": [1, 1]}}},
        "q2": {"diarization": {"turns": [{"speaker": "B", "start": 0, "end": 10}]},
               "voices": {"B": {"engine": "test", "vector": [1, .5]}}}}
    monkeypatch.setattr(module, "cached_analysis", lambda q, *args: replies[q["id"]])
    report = module.replay({"queries": [
        {"id": "q1", "segments": [{"person": "real-1", "start": 0, "end": 10},
                                     {"person": "real-2", "start": 10, "end": 20}]},
        {"id": "q2", "segments": [{"person": "real-1", "start": 0, "end": 10}]}]}, tmp_path, "test", .25)
    assert report["summary"]["person_case_counts"] == {"undetected_or_mixed": 2, "linked_to_mixed_record": 1}
    assert report["summary"]["initially_mixed_voice_profiles"] == 1


def test_cached_only_rescoring_never_runs_audio_inference(tmp_path):
    import asyncio
    from types import SimpleNamespace
    import pytest
    from scripts.voice_matching_eval import analyze

    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"not-real-audio")
    pipeline = SimpleNamespace(diarizer=SimpleNamespace(model="test", segmentation_step=.25),
                               embedder=SimpleNamespace(name="test"))
    with pytest.raises(FileNotFoundError, match="not cached"):
        asyncio.run(analyze(audio, pipeline, tmp_path / "cache", cache_only=True))


def test_overlapping_independent_tracks_are_scored_without_double_counting_or_identity_leakage():
    from copy import deepcopy
    from app.schemas.memory import MemoryState,Person
    from app.schemas.voice import Voiceprint
    from scripts.voice_matching_eval import compare
    memory=MemoryState(people=[Person(id=p,name=None,title=None,role_in_deal='unknown',appearances=[],
                                      voiceprint=Voiceprint(engine='test',vector=v))
                               for p,v in [('p1',[1,0]),('p2',[0,1])]])
    analysis={'route':'independent_channels','diarization':{'turns':[
        {'speaker':s,'start':0,'end':10} for s in ['CHANNEL_0','CHANNEL_1']]},
        'voices':{'CHANNEL_0':{'engine':'test','vector':[1,0]},'CHANNEL_1':{'engine':'test','vector':[0,1]}},
        'seconds':1,'audio_seconds':10}
    query={'id':'q','segments':[{'person':p,'start':0,'end':10} for p in ['p1','p2']],
           'channel_speakers':{'CHANNEL_0':'p1','CHANNEL_1':'p2'}}
    scored=compare(memory,analysis,query)
    assert all(c['outcome']=='correct_known' for c in scored['person_cases'])
    assert scored['speech_seconds']['gold_speech']==20
    assert scored['speech_seconds']['known_correct']==20
    swapped=deepcopy(query);swapped['channel_speakers']={'CHANNEL_0':'p2','CHANNEL_1':'p1'}
    wrong=compare(memory,analysis,swapped)
    # Changing the answer key changes only scores, never the production matching decisions.
    assert {r['speaker']:r['predicted'] for r in scored['rows']}=={r['speaker']:r['predicted'] for r in wrong['rows']}
    assert all(c['outcome']=='wrong_person' for c in wrong['person_cases'])
