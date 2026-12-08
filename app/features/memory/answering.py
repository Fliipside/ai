# [기능 처리] 저장된 관계 기억으로 질문에 답하기
# 고객사의 사람·대화별 정보(바뀐 정보, 약속 상태 포함)와 backend가 검색한 원문 발췌를 LLM에 주고,
# 기록에 있는 사실만으로 답하게 합니다. 추천·조언은 하지 않습니다(다음 행동 추천은 별도 기능).
# 작은 모델(gpt-6-luna)도 빠짐없이 답하도록 두 번 부릅니다: 1) 관련 기록을 한 문장씩 쓴 초안,
# 2) 초안 근거와 같은 대화에서 나온 다른 정보를 보여 주고 빠진 것을 덧붙이기.

import logging
from datetime import date

from app.core.errors import AppError
from app.features.memory.chunking import KIND_LABELS, ROLE_LABELS
from app.features.memory.extraction import format_date, person_label
from app.features.memory.prompt_files import load_prompt, schema_words
from app.features.memory.relations import FACT_LABELS, ROLE_IN_DEAL_LABELS
from app.providers.llm.base import StructuredLLM
from app.schemas.memory import AskDraft, AskMissing, AskPassage, AskPoint, AskResult, CompanyMemory, MemoryFact

logger = logging.getLogger(__name__)

# Words the records are written with. The instructions refer to them through placeholders filled
# from here (see prompt_files), so changing one here changes both.
# Short ids (F1, F2..., C1, C2...) stand for facts and passages: the reply would mangle long real ids.
FACT_ID = "F"
PASSAGE_ID = "C"
OPEN, DONE = "남음", "완료"  # promise state
CHANGED = "바뀜"  # a fact replaced by a later one
GUESSED = "추정"  # a conversation a person was linked to without being named
TODAY = "오늘"
DRAFT = "초안"
NEAR = "함께 볼 정보"  # the second call's other facts of the draft's conversations

PROMPT_WORDS = schema_words(AskDraft, AskMissing) | {
    "fact_id": f"{FACT_ID}1", "passage_id": f"{PASSAGE_ID}1",
    "label_me": ROLE_LABELS["me"], "label_customer": ROLE_LABELS["customer"],
    "label_open": OPEN, "label_done": DONE, "mark_changed": CHANGED, "mark_guessed": GUESSED,
    "heading_today": TODAY, "heading_near": NEAR,
}
ASK_PROMPT = load_prompt("ask_system.txt", PROMPT_WORDS)
ASK_MORE_PROMPT = load_prompt("ask_more_system.txt", PROMPT_WORDS)


def deadline_note(fact: MemoryFact, today: date) -> str:
    """Whether an open promise is overdue today. Worked out here: small models get the date
    arithmetic wrong (a deadline two days ago was called not yet due). Days left are not shown;
    answers repeated them without saying from which day, which read as wrong."""
    if fact.type != "promise" or fact.status == "done" or fact.superseded_by or not fact.due_at:
        return ""
    try:
        due = date.fromisoformat(fact.due_at[:10])
    except ValueError:
        return ""
    return f"{TODAY} 기준 기한 지남" if due < today else f"{TODAY}이 기한" if due == today else ""


def fact_line(fact: MemoryFact, short: dict[str, str], said: str, today: date) -> str:
    line = f"- {short[fact.id]} [{FACT_LABELS[fact.type]}] {said}: {fact.content}"
    if fact.type == "promise":
        owner = ROLE_LABELS[fact.owner] if fact.owner else "미상"
        due = fact.due_at or fact.due_text or "없음"
        state = OPEN if fact.status != "done" else DONE
        note = deadline_note(fact, today)
        line += f" (할 사람 {owner}, 기한 {due}, {state}{', ' + note if note else ''})"
    if fact.superseded_by in short:
        line += f" ({CHANGED} → {short[fact.superseded_by]})"
    return line


def render_ask_prompt(memory: CompanyMemory, question: str, passages: list[AskPassage], today: date,
                      short: dict[str, str]) -> str:
    """`short` maps fact ids to their short ids; passages are numbered in the order given."""
    conversations = sorted(memory.conversations, key=lambda c: c.occurred_at)
    day = {c.id: format_date(c.occurred_at.date()) for c in conversations}
    lines = [f"고객사: {memory.company}", f"{TODAY}: {format_date(today)}", "", "고객 쪽 사람 (이름·직함, 역할, 나온 대화):"]
    lines += [
        f"- {person_label(p)}, {ROLE_IN_DEAL_LABELS[p.role_in_deal]}, "
        + ", ".join(day.get(c, c) + (f" ({GUESSED})" if c in p.inferred_in else "")
                    for c in dict.fromkeys(c for c, _ in p.appearances))
        for p in memory.people
    ] or ["- 없음"]

    labels = {p.id: person_label(p) for p in memory.people}

    def said(f: MemoryFact) -> str:
        return ROLE_LABELS["me"] if f.said_by == "me" else labels.get(f.said_by or "", "고객(누군지 모름)")

    lines += ["", "대화별 정보 (오래된 대화부터, id [종류] 말한 사람: 내용):"]
    for c in conversations:
        facts = [f for f in memory.facts if f.conversation_id == c.id]
        lines += ["", f"{day[c.id]} {KIND_LABELS.get(c.kind, c.kind)} \"{c.title}\""]
        lines += [fact_line(f, short, said(f), today) for f in facts] or ["- 기록된 정보 없음"]
        done = [f for f in memory.facts if f.resolved_in == c.id]
        lines += [f"- 이 대화에서 지켜진 약속: {short[f.id]}" for f in done]

    if passages:
        lines += ["", "대화 원문 발췌 (질문과 관련해 검색된 부분):"]
        lines += [f"[{PASSAGE_ID}{n}] {p.text}" for n, p in enumerate(passages, start=1)]
    lines += ["", f"질문: {question}"]
    return "\n".join(lines)


def numbered(points: list[AskPoint]) -> str:
    return "\n".join(f"{n}. {p.text}" for n, p in enumerate(points, start=1))


def written(points: list[AskPoint]) -> list[AskPoint]:
    return [p.model_copy(update={"text": p.text.strip()}) for p in points if p.text and p.text.strip()]


def add_missing(llm: StructuredLLM, memory: CompanyMemory, records: str, points: list[AskPoint],
                short: dict[str, str]) -> list[AskPoint]:
    """The draft plus the related facts it left out. Details said in the same conversation as the
    draft's evidence (the reason, the size, what came of it) are what a short draft drops, so they
    are listed for the model to check one by one."""
    fact_of = {s: r for r, s in short.items()}
    cited = {fact_of[i] for p in points for i in p.fact_ids if i in fact_of}
    conversations = {f.conversation_id for f in memory.facts if f.id in cited}
    near = [f for f in memory.facts if f.conversation_id in conversations and f.id not in cited and not f.superseded_by]
    near_text = "\n".join(f"- {short[f.id]} {f.content}" for f in near) or "- 없음"
    more = llm.generate(ASK_MORE_PROMPT, f"{records}\n\n{DRAFT}:\n{numbered(points)}\n\n{NEAR}:\n{near_text}", AskMissing)
    return points + written(more.missing)


def answer_question(llm: StructuredLLM, memory: CompanyMemory, question: str, passages: list[AskPassage],
                    today: date) -> AskResult:
    short = {f.id: f"{FACT_ID}{n}" for n, f in enumerate(memory.facts, start=1)}
    fact_of = {s: r for r, s in short.items()}
    passage_of = {f"{PASSAGE_ID}{n}": p.id for n, p in enumerate(passages, start=1)}
    records = render_ask_prompt(memory, question, passages, today, short)
    draft = llm.generate(ASK_PROMPT, records, AskDraft)
    points = written(draft.points)
    if draft.answerable and points:
        try:
            points = add_missing(llm, memory, records, points, short)
        except AppError as exc:
            # The draft already answers; a failed second call only costs the extra details.
            logger.warning("Second /ask call failed (%s); answering with the draft", exc.code)

    # Ids the model made up point at nothing and are dropped.
    cited_facts = list(dict.fromkeys(fact_of[i] for p in points for i in p.fact_ids if i in fact_of))
    cited_passages = list(dict.fromkeys(passage_of[i] for p in points for i in p.passage_ids if i in passage_of))
    return AskResult(
        model=llm.name,
        answer=" ".join(p.text for p in points),
        # An answer that points at nothing in the records is not one the user can check.
        answerable=draft.answerable and bool(cited_facts or cited_passages),
        fact_ids=cited_facts,
        passage_ids=cited_passages,
    )
