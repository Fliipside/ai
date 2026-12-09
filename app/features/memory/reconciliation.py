"""Reuse extracted data from storage; review only links affected by added history."""

from app.core.errors import AppError
from app.features.memory.review import review_memory
from app.features.memory.voice_matching import match_by_voice, usable
from app.features.memory.service import MAX_PROMPT_MEMORY_LINES
from app.features.memory.extraction import prompt_memory
from app.schemas.memory import CompanyMemory, ExtractResult, ReconcileRequest


class ReconciliationService:
    def __init__(self, reviewer=None):
        self.reviewer = reviewer

    def reconcile(self, request: ReconcileRequest) -> ExtractResult:
        conv, cached = request.conversation, request.extraction
        if any(c.id == conv.id for c in request.memory.conversations):
            raise AppError(
                status_code=409,
                code="CONVERSATION_ALREADY_EXTRACTED",
                message="이미 반영된 대화입니다.",
            )
        before = CompanyMemory(company=request.company, **request.memory.model_dump())
        memory = before.model_copy(deep=True)
        memory.conversations.append(conv)
        conversations = {c.id for c in memory.conversations}
        sources = {u.id for u in conv.utterances}
        people = {p.id: p for p in memory.people}
        by_voice = match_by_voice(before, conv)
        cached_person_ids = {}
        # Cached rows can contain appearances from an earlier context. Keep only
        # replayed conversations, merging with newly discovered earlier attendance.
        for incoming in cached.people:
            p = incoming.model_copy(deep=True)
            canonical = people.get(p.id)
            # Legacy records may have lost their voice reference before storage.
            # Use the newly available acoustic match without calling extraction;
            # backend canonicalization restores the published person id afterward.
            matches = {
                by_voice[label].id
                for cid, label in p.appearances
                if cid == conv.id and label in by_voice
            }
            if (
                canonical is not None
                and (canonical.voiceprint is None or not usable(canonical.voiceprint))
                and len(matches) == 1
            ):
                p.id = next(iter(matches))
                cached_person_ids[incoming.id] = p.id
            previous = people.get(p.id)
            for field in (
                "appearances",
                "mentioned_in",
                "identity_sources",
                "inferred_in",
            ):
                values = [
                    v
                    for v in getattr(p, field)
                    if (v[0] if isinstance(v, tuple) else v) in conversations
                ]
                for value in getattr(previous, field, []) if previous else []:
                    if value not in values:
                        values.append(value)
                setattr(p, field, values)
            if previous:
                for field in (
                    "name",
                    "surname",
                    "title",
                    "anonymous_label",
                    "voiceprint",
                ):
                    if getattr(p, field) is None:
                        setattr(p, field, getattr(previous, field))
                if p.role_in_deal == "unknown":
                    p.role_in_deal = previous.role_in_deal
            people[p.id] = p
        memory.people = list(people.values())
        facts = {f.id: f for f in memory.facts}
        current = [
            f.model_copy(deep=True)
            for f in cached.facts
            if f.conversation_id == conv.id
        ]
        for f in current:
            if f.said_by in cached_person_ids:
                f.said_by = cached_person_ids[f.said_by]
            if f.approver_id in cached_person_ids:
                f.approver_id = cached_person_ids[f.approver_id]
            if not f.source_utterance_ids or not set(f.source_utterance_ids) <= sources:
                raise AppError(
                    status_code=422,
                    code="INVALID_CACHED_EXTRACTION",
                    message="저장된 정보의 근거 발화가 맞지 않습니다.",
                )
            facts[f.id] = f
        # Only accept prior updates to facts that actually exist in the new history.
        # Missing facts are not invented from a previous context's update rows.
        for incoming in cached.facts:
            if incoming.conversation_id != conv.id and incoming.id in facts:
                old = facts[incoming.id]
                if incoming.superseded_by in {f.id for f in current}:
                    old.superseded_by = incoming.superseded_by
                if incoming.status == "done" and incoming.resolved_in == conv.id:
                    old.status = "done"
                    old.resolved_in = conv.id
        for f in facts.values():
            for field in ("supersedes", "superseded_by"):
                if getattr(f, field) not in facts:
                    setattr(f, field, None)
            if f.resolved_in not in conversations:
                f.resolved_in = None
                if f.type == "promise" and f.status == "done":
                    f.status = "open"
        known = set(people)
        for f in facts.values():
            if f.said_by not in (None, "me") and f.said_by not in known:
                raise AppError(
                    status_code=422,
                    code="INVALID_CACHED_EXTRACTION",
                    message="저장된 정보의 화자 참조가 맞지 않습니다.",
                )
            if f.approver_id and f.approver_id not in known:
                raise AppError(
                    status_code=422,
                    code="INVALID_CACHED_EXTRACTION",
                    message="저장된 승인 담당자 참조가 맞지 않습니다.",
                )
        memory.facts = list(facts.values())
        open_tasks, current_facts = prompt_memory(before)
        if (
            len(before.people) + len(open_tasks) + len(current_facts)
            > MAX_PROMPT_MEMORY_LINES
        ):
            raise AppError(
                status_code=413,
                code="MEMORY_TOO_LARGE",
                message="연결을 검토할 이전 기억이 너무 큽니다.",
            )
        # No extraction model is constructed/called. Failure is retryable and must
        # not publish an unreconciled historical rebuild as a complete snapshot.
        if self.reviewer is not None:
            review_memory(self.reviewer, before, memory, conv)
        old_people = {p.id: p.model_dump() for p in before.people}
        old_facts = {f.id: f.model_dump() for f in before.facts}
        return ExtractResult(
            model=cached.model,
            people=[p for p in memory.people if old_people.get(p.id) != p.model_dump()],
            facts=[f for f in memory.facts if old_facts.get(f.id) != f.model_dump()],
        )
