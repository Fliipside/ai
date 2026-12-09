"""Review version links and completion evidence without changing people or fact content."""

from collections import Counter
from typing import Literal

from pydantic import BaseModel

from app.features.memory.prompt_files import load_prompt, schema_words
from app.providers.llm.base import StructuredLLM
from app.schemas.memory import CompanyMemory, Conversation, FactType


class FactReview(BaseModel):
    fact_id: str
    type: FactType  # Advisory only: the reviewer cannot reclassify extracted facts.
    supersedes_fact_id: str | None


class TaskReview(BaseModel):
    fact_id: str
    status: Literal["open", "done"]
    source_utterance_ids: list[str]


class MemoryReview(BaseModel):
    facts: list[FactReview]
    promises: list[TaskReview]


REVIEW_PROMPT = load_prompt("memory_review_system.txt", schema_words(MemoryReview))


def review_memory(
    llm: StructuredLLM,
    before: CompanyMemory,
    memory: CompanyMemory,
    conversation: Conversation,
) -> None:
    occurred = {c.id: c.occurred_at for c in before.conversations}
    old_current = [
        f for f in before.facts
        if not f.superseded_by and (f.type != "promise" or f.status == "open")
        and occurred.get(f.conversation_id, conversation.occurred_at) <= conversation.occurred_at
    ]
    new = [f for f in memory.facts if f.conversation_id == conversation.id]
    if (
        not new and not any(f.type == "promise" for f in old_current)
        or not old_current and not any(f.type == "promise" for f in new)
    ):
        return

    rows = [*old_current, *new]
    short = {f.id: f"F{n}" for n, f in enumerate(rows, 1)}
    real = {v: k for k, v in short.items()}
    utterance = {u.id: f"U{n}" for n, u in enumerate(conversation.utterances, 1)}
    real_u = {v: k for k, v in utterance.items()}
    person_ids = {p.id: f"P{n}" for n, p in enumerate(memory.people, 1)}
    speakers = {
        speaker: person_ids[p.id]
        for p in memory.people for cid, speaker in p.appearances if cid == conversation.id
    }

    def actor(person):
        return "me" if person == "me" else person_ids.get(person or "", "미상")

    def row(f):
        return (
            f"{short[f.id]} [{f.type}] [말한 사람 {actor(f.said_by)}; 할 사람 {f.owner or '-'}] "
            f"{f.content} (기한 {f.due_at or f.due_text or '-'}; "
            f"근거 {','.join(utterance.get(i, i) for i in f.source_utterance_ids)})"
        )

    prompt = "\n".join([
        f"고객사: {memory.company}, 대화 날짜: {conversation.occurred_at.date()}",
        "이전 현재 정보·미완료 약속:", *[row(f) for f in old_current],
        "이번 대화에서 추출한 정보:", *[row(f) for f in new],
        "이번 대화 원문:", *[
            f'{utterance[u.id]} {"me" if u.role == "me" else speakers.get(u.speaker, u.speaker)}: {u.text}'
            for u in conversation.utterances
        ],
    ])
    result = llm.generate(REVIEW_PROMPT, prompt, MemoryReview)
    by_id = {f.id: f for f in memory.facts}
    old = {f.id: f for f in old_current}
    new_ids = {f.id for f in new}
    count = Counter(check.fact_id for check in result.facts)
    for check in result.facts:
        if count[check.fact_id] != 1:
            continue
        fid = real.get(check.fact_id)
        if fid not in new_ids:
            continue
        target = real.get(check.supersedes_fact_id) if check.supersedes_fact_id else None
        if check.supersedes_fact_id and target not in old:
            continue
        current = by_id[fid]
        # An uncertain answer cannot erase a link already established by extraction.
        if target is None or old[target].conversation_id == conversation.id:
            continue
        if (current.supersedes and current.supersedes in by_id
                and by_id[current.supersedes].superseded_by == fid):
            by_id[current.supersedes].superseded_by = None
        current.supersedes = None
        previous = by_id[target]
        if previous.superseded_by is None or previous.superseded_by in new_ids:
            # A bundled earlier record can have several independently changed successors.
            current.supersedes = target
            previous.superseded_by = previous.superseded_by or fid

    for prior in old.values():
        successors = [f.id for f in new if f.supersedes == prior.id]
        stored = by_id[prior.id]
        if successors:
            stored.superseded_by = successors[0]
        elif stored.superseded_by in new_ids:
            stored.superseded_by = None

    valid_sources = {u.id for u in conversation.utterances}
    unresolved = {check.fact_id for check in result.promises if check.status == "open"}
    for check in result.promises:
        if check.status != "done" or check.fact_id in unresolved:
            continue
        fact = by_id.get(real.get(check.fact_id))
        if fact is None or fact.type != "promise":
            continue
        sources = [real_u.get(i, i) for i in check.source_utterance_ids]
        if any(i in valid_sources for i in sources):
            fact.status = "done"
            fact.resolved_in = conversation.id
