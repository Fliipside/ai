"""Voice identity stays in code; API storage round trips preserve #24 voiceprints."""
from copy import deepcopy

import pytest

from app.features.memory.voice_matching import match_by_voice
from app.schemas.memory import CompanyMemory, Conversation, Person
from app.schemas.voice import Speaker, Voiceprint
from tests.test_memory_extract_api import Backend, FIRST, SECOND, REPLIES, ScriptedLLM, client_with


def voice(vector, engine="pyannote"):
    return Voiceprint(engine=engine, vector=vector)


def known(pid, vector, engine="pyannote"):
    return Person(id=pid, name=None, title=None, role_in_deal="unknown", appearances=[],
                  voiceprint=voice(vector, engine))


def match(people, voices):
    conv = Conversation.model_validate(SECOND | {"voices": voices, "utterances": [
        {**SECOND["utterances"][1], "speaker": s, "id": f"u-{s}"} for s in voices if s != "me"
    ] + [SECOND["utterances"][0]]})
    memory = CompanyMemory(company="회사", conversations=[], people=people, facts=[])
    return {s: p.id for s, p in match_by_voice(memory, conv).items()}


def test_distinct_voices_match_independent_of_order_and_labels():
    assert match([known("p1", [1, 0]), known("p2", [0, 1])],
                 {"B": voice([1, .01]), "A": voice([.01, 1]), "me": voice([1, 0])}) == {"B": "p1", "A": "p2"}


@pytest.mark.parametrize("vector,engine", [([-1, 0], "pyannote"), ([1, 0], "other"),
                                           ([1, 0, 0], "pyannote"), ([0, 0], "pyannote"),
                                           ([], "pyannote"), ([float("nan"), 1], "pyannote"),
                                           ([float("inf"), 1], "pyannote")])
def test_incompatible_invalid_or_different_voice_does_not_match(vector, engine):
    assert match([known("p1", [1, 0])], {"A": voice(vector, engine)}) == {}


def test_ambiguous_people_and_speakers_are_not_merged():
    assert match([known("p1", [1, 0]), known("p2", [1, .01])], {"A": voice([1, 0])}) == {}
    assert match([known("p1", [1, 0])], {"A": voice([1, 0]), "B": voice([1, .01])}) == {}


def test_losing_speaker_is_not_assigned_to_a_second_choice():
    # Both prefer p1; B's runner-up p2 is still above threshold but must not be used.
    result = match([known("p1", [1, 0, 0]), known("p2", [.7, .714, 0])],
                   {"A": voice([1, 0, 0]), "B": voice([.8, 0, .6])})
    assert result == {"A": "p1"}


def test_api_round_trip_connects_unnamed_voice_with_one_call_per_conversation():
    first, second = deepcopy(FIRST), deepcopy(SECOND)
    # Use the actual #24 response field to populate the extraction input.
    speaker = Speaker(speaker="A", role="customer", speech_seconds=10, voiceprint=voice([1, 0]))
    first["voices"] = {speaker.speaker: speaker.voiceprint.model_dump()}
    second["voices"] = {"A": voice([1, .01]).model_dump()}
    second["utterances"][1]["text"] = "네, 라인은 5개로 늘리기로 했어요."
    replies = deepcopy(REPLIES)
    replies[1]["people"][0].update(name=None, surname=None, title=None, known_person_id=None)
    llm = ScriptedLLM(replies)
    backend, client = Backend(), client_with(llm)
    for conv in (first, second):
        response = client.post("/api/v1/memory/extract", json={"company": "회사", "conversation": conv,
                                                              "memory": backend.memory()})
        assert response.status_code == 200
        backend.save(conv, response.json()["data"])
    assert len(llm.prompts) == 2
    [person] = backend.people.values()
    assert len(person["appearances"]) == 2
    assert person["voiceprint"] == first["voices"]["A"]  # reference isn't silently replaced
    assert person["inferred_in"] == []
    assert "- A: P1" in llm.prompts[1]
    assert "vector" not in llm.prompts[1]  # biometric vector is never sent to the LLM


def test_partial_voice_input_does_not_fall_back_to_names():
    first, second = deepcopy(FIRST), deepcopy(SECOND)
    first["voices"] = {"A": voice([1, 0]).model_dump()}
    # Only our salesperson's voice was returned; customer A is missing.
    second["voices"] = {"me": voice([0, 1]).model_dump()}
    llm, backend = ScriptedLLM(REPLIES), Backend()
    client = client_with(llm)
    for conv in (first, second):
        response = client.post("/api/v1/memory/extract", json={"company": "회사", "conversation": conv,
                                                              "memory": backend.memory()})
        assert response.status_code == 200
        backend.save(conv, response.json()["data"])
    assert len(backend.people) == 2
    assert len(llm.prompts) == 2


def test_unknown_voice_label_is_rejected():
    response = client_with(ScriptedLLM(REPLIES)).post("/api/v1/memory/extract", json={
        "company": "회사", "conversation": FIRST | {"voices": {"typo": voice([1, 0]).model_dump()}}})
    assert response.status_code == 422


def test_voice_identity_overrides_a_wrong_model_person_id():
    first, second = deepcopy(FIRST), deepcopy(SECOND)
    first["voices"] = {"A": voice([1, 0]).model_dump()}
    # Even if the model repeats a name/id, a different voice is kept separate.
    second["voices"] = {"A": voice([0, 1]).model_dump()}
    llm, backend = ScriptedLLM(REPLIES), Backend()
    client = client_with(llm)
    for conv in (first, second):
        response = client.post("/api/v1/memory/extract", json={"company": "회사", "conversation": conv,
                                                              "memory": backend.memory()})
        assert response.status_code == 200
        backend.save(conv, response.json()["data"])
    assert len(backend.people) == 2
    assert backend.facts[f"{second['id']}-F01"]["said_by"] == f"{second['id']}-P1"


def test_null_voice_from_analysis_is_accepted_without_matching():
    response = client_with(ScriptedLLM(REPLIES)).post("/api/v1/memory/extract", json={
        "company": "회사", "conversation": FIRST | {"voices": {"A": None}}})
    assert response.status_code == 200
    assert response.json()["data"]["people"][0]["voiceprint"] is None


def test_missing_llm_person_row_still_saves_and_reuses_customer_voice():
    first, second = deepcopy(FIRST), deepcopy(SECOND)
    for conv in (first, second):
        conv["voices"] = {"A": voice([1, 0]).model_dump()}
    replies = deepcopy(REPLIES)
    for reply in replies:
        reply["people"] = []
    llm, backend = ScriptedLLM(replies), Backend()
    client = client_with(llm)
    for conv in (first, second):
        response = client.post("/api/v1/memory/extract", json={"company": "회사", "conversation": conv,
                                                              "memory": backend.memory()})
        assert response.status_code == 200
        backend.save(conv, response.json()["data"])
    [person] = backend.people.values()
    assert len(person["appearances"]) == 2
    assert person["voiceprint"] == first["voices"]["A"]
    assert backend.facts[f"{second['id']}-F01"]["said_by"] == person["id"]


def test_a_moderately_similar_new_voice_is_not_attached_to_an_existing_person():
    # The real trial exposed a false match near 0.60 under the previous 0.50 threshold.
    assert match([known("p1", [1, 0])], {"A": voice([.6, .8])}) == {}
    assert match([known("p1", [1, 0])], {"A": voice([.9, .43589])}) == {"A": "p1"}
