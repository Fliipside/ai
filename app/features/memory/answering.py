# [기능 처리] 저장된 관계 기억으로 질문에 답하기
# 고객사의 사람·대화별 정보(바뀐 정보, 약속 상태 포함)와 backend가 검색한 원문 발췌를 LLM에 주고,
# 기록에 있는 사실만으로 답하게 합니다. 추천·조언은 하지 않습니다(다음 행동 추천은 별도 기능).

from datetime import date
from pathlib import Path

from app.features.memory.chunking import KIND_LABELS
from app.features.memory.extraction import format_date, person_label
from app.features.memory.relations import FACT_LABELS, ROLE_IN_DEAL_LABELS
from app.providers.llm.base import StructuredLLM
from app.schemas.memory import AskAnswer, AskPassage, AskResult, CompanyMemory, MemoryFact

ASK_PROMPT = (Path(__file__).parent / "prompts" / "ask_system.txt").read_text(encoding="utf-8").strip()


def fact_line(fact: MemoryFact, short: dict[str, str], said: str) -> str:
    line = f"- {short[fact.id]} [{FACT_LABELS[fact.type]}] {said}: {fact.content}"
    if fact.type == "promise":
        owner = {"me": "나", "customer": "고객"}.get(fact.owner or "", "미상")
        due = fact.due_at or fact.due_text or "없음"
        state = "남음" if fact.status != "done" else "완료"
        line += f" (할 사람 {owner}, 기한 {due}, {state})"
    if fact.superseded_by in short:
        line += f" (바뀜 → {short[fact.superseded_by]})"
    return line


def render_ask_prompt(memory: CompanyMemory, question: str, passages: list[AskPassage], today: date,
                      short: dict[str, str]) -> str:
    """`short` maps fact ids to F1, F2...; passages are shown as C1, C2... in the order given."""
    conversations = sorted(memory.conversations, key=lambda c: c.occurred_at)
    day = {c.id: format_date(c.occurred_at.date()) for c in conversations}
    lines = [f"고객사: {memory.company}", f"오늘: {format_date(today)}", "", "고객 쪽 사람 (이름·직함, 역할, 나온 대화):"]
    lines += [
        f"- {person_label(p)}, {ROLE_IN_DEAL_LABELS[p.role_in_deal]}, "
        + ", ".join(day.get(c, c) + (" (추정)" if c in p.inferred_in else "")
                    for c in dict.fromkeys(c for c, _ in p.appearances))
        for p in memory.people
    ] or ["- 없음"]

    labels = {p.id: person_label(p) for p in memory.people}

    def said(f: MemoryFact) -> str:
        return "나" if f.said_by == "me" else labels.get(f.said_by or "", "고객(누군지 모름)")

    lines += ["", "대화별 정보 (오래된 대화부터, id [종류] 말한 사람: 내용):"]
    for c in conversations:
        facts = [f for f in memory.facts if f.conversation_id == c.id]
        lines += ["", f"{day[c.id]} {KIND_LABELS.get(c.kind, c.kind)} \"{c.title}\""]
        lines += [fact_line(f, short, said(f)) for f in facts] or ["- 기록된 정보 없음"]
        done = [f for f in memory.facts if f.resolved_in == c.id]
        lines += [f"- 이 대화에서 지켜진 약속: {short[f.id]}" for f in done]

    if passages:
        lines += ["", "대화 원문 발췌 (질문과 관련해 검색된 부분):"]
        lines += [f"[C{n}] {p.text}" for n, p in enumerate(passages, start=1)]
    lines += ["", f"질문: {question}"]
    return "\n".join(lines)


def answer_question(llm: StructuredLLM, memory: CompanyMemory, question: str, passages: list[AskPassage],
                    today: date) -> AskResult:
    # Short ids (F1, C1) keep the reply from mangling long real ids.
    short = {f.id: f"F{n}" for n, f in enumerate(memory.facts, start=1)}
    fact_of = {s: r for r, s in short.items()}
    passage_of = {f"C{n}": p.id for n, p in enumerate(passages, start=1)}
    reply = llm.generate(ASK_PROMPT, render_ask_prompt(memory, question, passages, today, short), AskAnswer)

    # Ids the model made up point at nothing and are dropped.
    cited_facts = list(dict.fromkeys(fact_of[i] for i in reply.fact_ids if i in fact_of))
    cited_passages = list(dict.fromkeys(passage_of[i] for i in reply.passage_ids if i in passage_of))
    return AskResult(
        model=llm.name,
        answer=reply.answer.strip(),
        # An answer that points at nothing in the records is not one the user can check.
        answerable=reply.answerable and bool(cited_facts or cited_passages),
        fact_ids=cited_facts,
        passage_ids=cited_passages,
    )
