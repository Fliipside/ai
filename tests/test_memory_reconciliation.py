from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from app.api.v1.memory import get_reconciliation_service, get_extraction_service
from app.core.errors import AppError
from app.features.memory.reconciliation import ReconciliationService
from app.main import create_app
from app.schemas.memory import ReconcileRequest, Person
from app.schemas.voice import Voiceprint
from tests.test_memory_review import states, ReviewReply


def request():
    before, after, conv = states()
    return ReconcileRequest.model_validate(
        {
            "company": "회사",
            "conversation": conv.model_dump(),
            "memory": before.model_dump(exclude={"company"}),
            "extraction": {
                "model": "stored-model",
                "people": [],
                "facts": [after.facts[1].model_dump()],
            },
        }
    )


def test_reuses_fact_ids_content_and_sources_without_extracting(monkeypatch):
    from app.features.memory.extraction import MemoryBuilder

    monkeypatch.setattr(
        MemoryBuilder, "add", lambda *a: pytest.fail("must not extract cached text")
    )
    body = request()
    original = deepcopy(body.model_dump())
    review = ReviewReply(
        facts=[{"fact_id": "F2", "type": "promise", "supersedes_fact_id": "F1"}],
        promises=[],
    )
    result = ReconciliationService(review).reconcile(body)
    current = next(f for f in result.facts if f.id == "new")
    assert current.content == body.extraction.facts[0].content
    assert current.type == "price_reaction" and current.source_utterance_ids == ["u1"]
    assert current.supersedes == "old"
    assert next(f for f in result.facts if f.id == "old").superseded_by == "new"
    assert body.model_dump() == original


def test_reconciliation_endpoint_does_not_use_extraction_dependency():
    app = create_app()
    app.dependency_overrides[get_reconciliation_service] = (
        lambda: ReconciliationService()
    )

    def no_extraction():
        pytest.fail("extract dependency must not be constructed")

    app.dependency_overrides[get_extraction_service] = no_extraction
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/memory/reconcile", json=request().model_dump(mode="json")
        )
    assert response.status_code == 200
    assert response.json()["data"]["facts"][0]["id"] == "new"


def test_cached_empty_meeting_can_complete_a_newly_inserted_earlier_promise():
    body = request()
    old = body.memory.facts[0]
    old.type = "promise"
    old.status = "open"
    old.owner = "me"
    body.extraction.facts = []
    result = ReconciliationService(
        ReviewReply(
            facts=[],
            promises=[
                {"fact_id": "F1", "status": "done", "source_utterance_ids": ["U1"]}
            ],
        )
    ).reconcile(body)
    assert len(result.facts) == 1 and result.facts[0].id == "old"
    assert result.facts[0].status == "done" and result.facts[0].resolved_in == "second"


def test_review_failure_is_retryable_instead_of_publishing_incomplete_links():
    class Fail:
        def generate(self, *args):
            raise AppError(status_code=502, code="LLM_UNAVAILABLE", message="test")

    with pytest.raises(AppError):
        ReconciliationService(Fail()).reconcile(request())


def test_future_completion_in_legacy_snapshot_is_not_applied_early():
    body = request()
    f = body.extraction.facts[0]
    f.type = "promise"
    f.status = "done"
    f.resolved_in = "not-replayed-yet"
    result = ReconciliationService().reconcile(body)
    assert result.facts[0].status == "open" and result.facts[0].resolved_in is None


def test_cached_update_cannot_reopen_a_previously_completed_promise():
    body = request()
    old = body.memory.facts[0]
    old.type = "promise"
    old.status = "done"
    old.resolved_in = "first"
    update = old.model_copy(deep=True)
    update.status = "open"
    update.resolved_in = None
    body.extraction.facts.append(update)
    result = ReconciliationService().reconcile(body)
    assert not any(f.id == "old" for f in result.facts)


def test_cached_fact_with_unknown_utterance_is_rejected():
    body = request()
    body.extraction.facts[0].source_utterance_ids = ["missing"]
    with pytest.raises(AppError) as exc:
        ReconciliationService().reconcile(body)
    assert exc.value.code == "INVALID_CACHED_EXTRACTION"


def test_duplicate_cached_meeting_is_rejected():
    body = request()
    body.memory.conversations.append(body.conversation)
    with pytest.raises(AppError) as exc:
        ReconciliationService().reconcile(body)
    assert exc.value.status_code == 409


def test_cached_voiceless_identity_uses_newly_discovered_voice_without_extraction():
    body = request()
    person = {
        "id": "published",
        "name": None,
        "title": None,
        "role_in_deal": "unknown",
        "appearances": [],
        "voiceprint": None,
    }
    alias = dict(
        person,
        id="earlier-voice",
        appearances=[["first", "A"]],
        voiceprint={"engine": "fake", "vector": [1, 0]},
    )
    body.memory.people = [Person.model_validate(p) for p in [person, alias]]
    body.memory.facts[0].said_by = "earlier-voice"
    body.conversation.voices = {"B": Voiceprint(engine="fake", vector=[1, 0])}
    body.conversation.utterances[0].speaker = "B"
    body.conversation.utterances[0].role = "customer"
    body.extraction.people = [
        Person.model_validate(dict(person, appearances=[["second", "B"]]))
    ]
    body.extraction.facts[0].said_by = "published"
    result = ReconciliationService().reconcile(body)
    p = next(p for p in result.people if p.id == "earlier-voice")
    assert ("first", "A") in p.appearances and ("second", "B") in p.appearances
    assert result.facts[0].said_by == "earlier-voice"
    assert p.voiceprint.vector == [1, 0]
