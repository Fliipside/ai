# [기능 처리] 대화에서 핵심 정보 추출 + 고객사별 관계 기억 쌓기
# 대화를 날짜순으로 하나씩 LLM에 보내 요구사항·가격 반응·약속·구매 시기·구매 신호·결정을 뽑고,
# 사람(화자) 연결, 바뀐 정보(supersedes), 지켜진 약속(resolved)을 이전 기억에 반영합니다.

import re
import logging
from datetime import date, timedelta

from app.core.errors import AppError
from app.features.memory.review import review_memory
from app.features.memory.chunking import KIND_LABELS, ROLE_LABELS
from app.features.memory.due_dates import deadline
from app.features.memory.prompt_files import fill, load_prompt, schema_words
from app.features.memory.voice_matching import match_by_voice, remember_voice
from app.providers.llm.base import StructuredLLM
from app.schemas.memory import (
    CompanyMemory,
    Conversation,
    ConversationExtraction,
    ExtractedPerson,
    ExtractedApprover,
    MemoryFact,
    Person,
)

# Words the prompts are written with. The instructions refer to them through placeholders filled
# from here and from the reply schemas (see prompt_files), so changing one here changes both.
SELLER = "me"  # our salesperson's speaker label
CALENDAR = "날짜 참고"
KNOWN_PEOPLE = "지금까지 알려진 고객 쪽 사람"
VOICE_MATCHES = "목소리로 확인한 사람"
OPEN_PROMISES = "아직 지켜지지 않은 약속"
EARLIER_FACTS = "이전에 기록된 정보"

EXTRACTION_WORDS = schema_words(ConversationExtraction) | {
    "seller": SELLER, "calendar": CALENDAR, "known_people": KNOWN_PEOPLE,
    "open_promises": OPEN_PROMISES, "earlier_facts": EARLIER_FACTS, "voice_matches": VOICE_MATCHES,
}

# General rules only; no names or sentences from the evaluation scenarios.
SYSTEM_PROMPT = load_prompt("extraction_system.txt", EXTRACTION_WORDS)


def format_date(value: date) -> str:
    return f"{value.isoformat()} ({value.strftime('%a')})"


WEEKDAYS = "월화수목금토일"


def week_calendar(day: date) -> str:
    """This week's and next week's dates with their weekdays. Given these, a small model reads
    "다음 주 화요일" off the list instead of counting days (gpt-6-luna got 17 of 171 deadlines wrong)."""
    monday = day - timedelta(days=day.weekday())
    weeks = [
        f"{name}: " + ", ".join(f"{(start + timedelta(n)).isoformat()}({WEEKDAYS[n]})" for n in range(7))
        for name, start in (("이번 주", monday), ("다음 주", monday + timedelta(days=7)))
    ]
    return f"{CALENDAR} (대화 날짜 기준):\n" + "\n".join(weeks)


def speaker_label(role: str, speaker: str) -> str:
    return SELLER if role == "me" else speaker


def person_label(person: Person) -> str:
    if person.name:
        return f"{person.name} {person.title or ''}".strip()
    if person.surname and person.title:
        return f"{person.surname} {person.title}"
    if person.anonymous_label:
        return f"{person.anonymous_label} · {person.title}" if person.title else person.anonymous_label
    return f"{person.title or '고객'}(이름 미상)"


class PromptIds:
    """Short ids shown to the LLM (P1, F1, U1) in place of real ids.

    Real ids can be long (e.g. "<analysis job uuid>-0001"); copying them costs tokens, and a
    single wrong character makes apply_extraction drop the fact.
    """

    def __init__(self, memory: CompanyMemory, conversation: Conversation) -> None:
        self.short: dict[str, str] = {}
        for prefix, ids in (
            ("P", [p.id for p in memory.people]),
            ("F", [f.id for f in memory.facts]),
            ("U", [u.id for u in conversation.utterances]),
        ):
            self.short.update({real: f"{prefix}{n}" for n, real in enumerate(ids, start=1)})
        self.real = {short: real for real, short in self.short.items()}

    def restore(self, value: str | None) -> str | None:
        # Unknown values pass through; apply_extraction drops ids that point at nothing.
        return self.real.get(value, value) if value else value

    def restore_extraction(self, extraction: ConversationExtraction) -> ConversationExtraction:
        return extraction.model_copy(update={
            "people": [
                p.model_copy(update={"known_person_id": self.restore(p.known_person_id),
                                     "source_utterance_ids": [self.restore(i) for i in p.source_utterance_ids]})
                for p in extraction.people
            ],
            "facts": [
                f.model_copy(update={
                    "source_utterance_ids": [self.restore(i) for i in f.source_utterance_ids],
                    "supersedes_fact_id": self.restore(f.supersedes_fact_id),
                })
                for f in extraction.facts
            ],
            "resolved_promise_ids": [self.restore(i) for i in extraction.resolved_promise_ids],
            "promise_updates": [update.model_copy(update={
                "fact_id": self.restore(update.fact_id),
                "source_utterance_ids": [self.restore(i) for i in update.source_utterance_ids],
            }) for update in extraction.promise_updates],
        })


def prompt_memory(memory: CompanyMemory) -> tuple[list[MemoryFact], list[MemoryFact]]:
    """What the prompt shows from earlier facts: open promises and current (not replaced) other facts."""
    open_promises = [f for f in memory.facts if f.type == "promise" and f.status == "open" and not f.superseded_by]
    current = [f for f in memory.facts if f.type != "promise" and f.superseded_by is None]
    return open_promises, current


# Without a voiceprint match every speaker comes as A, B... with role "unknown", our salesperson
# too. Told nothing, the model left most of their facts unattributed and twice listed them as a
# customer. Only these conversations get the note, so the others' prompts stay as they were.
NO_SELLER_NOTE = fill("화자 역할이 모두 미확인이다(목소리 등록 전). 말한 내용으로 우리 쪽 영업 담당자를 판단해, 그 화자가 "
                      "말한(약속은 약속한) 정보의 $speaker는 $seller로 쓰고 $people에는 넣지 않는다. 누구인지 확실하지 않으면 "
                      "라벨을 그대로 쓴다.", EXTRACTION_WORDS)


def seller_unknown(conversation: Conversation) -> bool:
    return not any(u.role == "me" for u in conversation.utterances)


def render_prompt(company: str, conversation: Conversation, memory: CompanyMemory, ids: PromptIds) -> str:
    when = format_date(conversation.occurred_at.date())
    lines = [
        f"고객사: {company}",
        f"대화: {when} {KIND_LABELS.get(conversation.kind, conversation.kind)} \"{conversation.title}\"",
        week_calendar(conversation.occurred_at.date()),
        "",
        f"{KNOWN_PEOPLE} (id 이름·직함, 역할, 나온 대화):",
    ]
    titles = {c.id: c.title for c in memory.conversations}
    lines += [
        f"- {ids.short[p.id]} {person_label(p)}, {p.role_in_deal}, "
        + ", ".join(titles.get(c, c) for c in dict.fromkeys(
            [c for c, _ in p.appearances] + p.mentioned_in))
        for p in memory.people
    ] or ["- 없음"]

    matches = match_by_voice(memory, conversation)
    lines += ["", f"{VOICE_MATCHES} (화자 라벨: 이전 사람 id):"]
    lines += [f"- {speaker}: {ids.short[p.id]}" for speaker, p in matches.items()] or ["- 없음"]

    # Earlier facts retain the person ids, so changes and fulfilled promises can be linked.
    def said(f: MemoryFact) -> str:
        return SELLER if f.said_by == "me" else ids.short.get(f.said_by or "", "고객")

    open_promises, current = prompt_memory(memory)
    lines += ["", f"{OPEN_PROMISES} (id [할 사람] 말한 사람: 내용):"]
    lines += [
        f"- {ids.short[f.id]} [{f.owner}] {said(f)}: {f.content} (기한 {f.due_at or f.due_text or '없음'})"
        for f in open_promises
    ] or ["- 없음"]

    lines += ["", f"{EARLIER_FACTS} (id [종류] 말한 사람: 내용):"]
    lines += [f"- {ids.short[f.id]} [{f.type}] {said(f)}: {f.content}" for f in current] or ["- 없음"]

    if seller_unknown(conversation):
        lines += ["", NO_SELLER_NOTE]
    lines += ["", "대화 (발화 id | 화자 라벨(역할): 내용):"]
    lines += [
        f"[{ids.short[u.id]}] {speaker_label(u.role, u.speaker)}({ROLE_LABELS[u.role]}): {u.text}"
        for u in conversation.utterances
    ]
    return "\n".join(lines)


def valid_date(value: str | None) -> str | None:
    try:
        return date.fromisoformat(value).isoformat() if value else None
    except ValueError:
        return None


def clean(value: str | None) -> str | None:
    return (value or "").strip() or None


logger = logging.getLogger(__name__)


class MemoryBuilder:
    """Builds one company's memory by extracting its conversations in date order."""

    def __init__(self, llm: StructuredLLM, reviewer: StructuredLLM | None = None) -> None:
        self.llm = llm
        self.reviewer = reviewer

    def build(self, company: str, conversations: list[Conversation]) -> CompanyMemory:
        memory = CompanyMemory(company=company, conversations=[], people=[], facts=[])
        for conversation in sorted(conversations, key=lambda c: c.occurred_at):
            self.add(memory, conversation)
        return memory

    def add(self, memory: CompanyMemory, conversation: Conversation) -> None:
        """Extract one conversation with the memory so far and apply it to that memory."""
        before = memory.model_copy(deep=True) if self.reviewer is not None else None
        ids = PromptIds(memory, conversation)
        extraction = self.llm.generate(
            SYSTEM_PROMPT, render_prompt(memory.company, conversation, memory, ids), ConversationExtraction
        )
        extraction = ids.restore_extraction(extraction)
        apply_extraction(memory, conversation, extraction)
        if self.reviewer is not None:
            checked = memory.model_copy(deep=True)
            try:
                review_memory(self.reviewer, before, checked, conversation)
            except AppError as exc:
                logger.warning("Memory review failed; keeping extraction: %s", exc.code)
            else:
                memory.facts = checked.facts


def full_name(extracted: ExtractedPerson) -> str | None:
    """The name with the surname in front; models sometimes give only the given name ("지훈" + "박")."""
    name, surname = clean(extracted.name), clean(extracted.surname)
    if name and surname and len(name) <= 2 and not name.startswith(surname):
        return surname + name
    return name


# The prompt asks for what someone does ("구매 담당") when no title is said, so such a duty
# can sit next to any real title and never rules a person out. Two real titles must agree.
# "책임자" and not "책임": 책임 and 책임연구원 are real titles.
DUTY_WORDS = ("담당", "실무", "책임자")


def is_duty(title: str) -> bool:
    return any(w in title for w in DUTY_WORDS)


def titles_agree(a: str | None, b: str | None) -> bool:
    if not a or not b or a in b or b in a:
        return True
    return is_duty(a) or is_duty(b)


def named_in(conversation: Conversation, *names: str | None, not_by: str | None = None) -> bool:
    """Whether any of these names is said in the conversation (spaces ignored), leaving out what
    the speaker `not_by` says."""
    said = (u.text for u in conversation.utterances if speaker_label(u.role, u.speaker) != not_by)
    text = "".join([conversation.title, *said]).replace(" ", "")
    return any(n and n.replace(" ", "") in text for n in names)


def find_person(memory: CompanyMemory, conversation: Conversation, extracted: ExtractedPerson,
                taken: set[str]) -> tuple[Person | None, bool]:
    """Without voice, match only an unambiguous name explicitly present in this conversation."""
    people = [p for p in memory.people if p.id not in taken]
    name, title = full_name(extracted), clean(extracted.title)
    surname = clean(extracted.surname) or (name[:1] if name else None)
    if name:
        candidates = [p for p in people if p.name == name]
        if len(candidates) == 1 and named_in(conversation, name, clean(extracted.name)):
            return candidates[0], False
        return None, False
    if surname and title:
        candidates = [p for p in people
                      if (p.surname == surname or (p.name or "").startswith(surname))
                      and titles_agree(title, p.title)
                      and named_in(conversation, p.name, surname + title.split()[-1])]
        if len(candidates) == 1:
            return candidates[0], False
    return None, False


# The prompt shows speakers as "A(고객)"; with short labels the model sometimes copies the role too.
ROLE_SUFFIX = re.compile(r"\s*\([^()]*\)$")


def with_own_labels(extraction: ConversationExtraction, speakers: set[str]) -> ConversationExtraction:
    def own(label: str) -> str:
        label = label.strip()
        return label if label in speakers else ROLE_SUFFIX.sub("", label)

    return extraction.model_copy(update={
        "people": [p.model_copy(update={"speaker": own(p.speaker)}) for p in extraction.people],
        "facts": [f.model_copy(update={"speaker": own(f.speaker)}) for f in extraction.facts],
    })


def unused_id(memory: CompanyMemory, prefix: str, n: int, width: int = 1) -> str:
    """`{prefix}{n}`, or the next number free of every stored id (backend may send any ids)."""
    used = {i.id for items in (memory.conversations, memory.people, memory.facts) for i in items}
    while f"{prefix}{n:0{width}d}" in used:
        n += 1
    return f"{prefix}{n:0{width}d}"


def ensure_anonymous_label(memory: CompanyMemory, person: Person) -> None:
    """Persist a distinct label; never derive identity from A/B labels of a later recording."""
    if person.anonymous_label:
        return
    used = {p.anonymous_label for p in memory.people}
    n = 1
    while f"담당자 {n} (이름 미상)" in used:
        n += 1
    person.anonymous_label = f"담당자 {n} (이름 미상)"


def evidenced_identity(conversation: Conversation, extracted: ExtractedPerson) -> ExtractedPerson:
    """Voice establishes continuity; new identity attributes need current utterance evidence."""
    sources = {u.id: u for u in conversation.utterances}
    evidence = [sources[i].text for i in extracted.source_utterance_ids if i in sources]
    text = "".join(evidence).replace(" ", "")
    name, surname, title = full_name(extracted), clean(extracted.surname), clean(extracted.title)
    return extracted.model_copy(update={
        "name": extracted.name if name and name.replace(" ", "") in text else None,
        "surname": surname if surname and surname.replace(" ", "") in text else None,
        "title": title if title and title.replace(" ", "") in text else None,
        "role_in_deal": extracted.role_in_deal if evidence else "unknown",
    })


def find_mentioned_person(memory: CompanyMemory, extracted: ExtractedPerson) -> Person | None:
    """Give an explicitly named, previously mention-only person their first voice reference.

    Never override a stored voice mismatch or resolve duplicate names using context.
    """
    name, surname, title = full_name(extracted), clean(extracted.surname), clean(extracted.title)
    candidates = [p for p in memory.people if name and p.name == name]
    if not candidates and surname and title:
        candidates = [p for p in memory.people if p.surname == surname and p.title == title
                      and (not name or p.name is None)]
    if len(candidates) == 1:
        person = candidates[0]
        if person.mentioned_in and not person.appearances and person.voiceprint is None:
            return person
    return None


def approval_person(memory: CompanyMemory, conversation: Conversation, target: ExtractedApprover,
                    sources: list[str], person_of_speaker: dict[str, str]) -> str | None:
    """Represent a stated approval dependency, without inventing attendance or a voice."""
    text = "".join(u.text for u in conversation.utterances if u.id in sources).replace(" ", "")
    if "최종" not in text or not any(word in text for word in ("승인", "결재", "결정")):
        return None
    name, surname, title = clean(target.name), clean(target.surname), clean(target.title)
    if name and surname and len(name) <= 2 and not name.startswith(surname):
        name = surname + name
    if name and name.replace(" ", "") not in text:
        return None
    if title and title.replace(" ", "") not in text:
        return None
    if surname and surname.replace(" ", "") not in text:
        return None
    by_label = person_of_speaker.get(target.speaker or "")
    if by_label:
        person = next(p for p in memory.people if p.id == by_label)
        # A named third party must never replace the voice-matched participant.
        if name and name != person.name:
            return None
        if surname and surname != person.surname:
            return None
    else:
        if not name and not (surname and title):
            return None
        candidates = ([p for p in memory.people if p.name == name] if name else
                      [p for p in memory.people if (p.surname == surname or (p.name or "").startswith(surname))
                       and p.title == title])
        if len(candidates) > 1:
            return None
        if candidates:
            person = candidates[0]
        else:
            person = Person(id=unused_id(memory, f"{conversation.id}-P", len(memory.people)+1),
                            name=name, surname=surname or (name or "")[:1] or None,
                            title=title, role_in_deal="unknown", appearances=[])
            memory.people.append(person)
    ensure_anonymous_label(memory, person)
    if conversation.id not in person.mentioned_in:
        person.mentioned_in.append(conversation.id)
    for source in sources:
        evidence = (conversation.id, source)
        if evidence not in person.identity_sources:
            person.identity_sources.append(evidence)
    return person.id


def apply_extraction(memory: CompanyMemory, conversation: Conversation, extraction: ConversationExtraction) -> None:
    """Add one conversation's extraction, dropping anything that does not point at real data."""
    # A conversation may come after later ones (backend retrying a failed one). What it says can
    # then change or settle only what was said before it; a newer fact stays the current one.
    occurred = {c.id: c.occurred_at for c in memory.conversations}
    not_newer = {f.id for f in memory.facts if occurred.get(f.conversation_id, conversation.occurred_at)
                 <= conversation.occurred_at}
    memory.conversations.append(conversation)
    utterance_ids = {u.id for u in conversation.utterances}
    speakers = {speaker_label(u.role, u.speaker) for u in conversation.utterances}
    extraction = with_own_labels(extraction, speakers)

    by_voice = match_by_voice(memory, conversation)
    if conversation.voices:
        # Identity must not depend on whether the model remembered to emit a person row.
        present = {p.speaker for p in extraction.people}
        sellers = {u.speaker for u in conversation.utterances if u.role == "me"} | {SELLER}
        customers = ({u.speaker for u in conversation.utterances if u.role != "me"}
                     & conversation.voices.keys()) | by_voice.keys()
        customers |= {u.speaker for u in conversation.utterances if u.role == "customer"}
        customers -= sellers
        for speaker in sorted(customers - present - {SELLER}):
            extraction.people.append(ExtractedPerson(speaker=speaker, known_person_id=None, name=None,
                                                      surname=None, title=None, role_in_deal="unknown"))
    person_of_speaker: dict[str, str] = {}
    for extracted in extraction.people:
        if extracted.speaker not in speakers or extracted.speaker == SELLER or extracted.speaker in person_of_speaker:
            continue
        # Voice is authoritative when supplied, including partial or unmatched voices.
        # Without voice data only an explicitly stated, unique name can link a person.
        person = by_voice.get(extracted.speaker)
        inferred = False
        if not conversation.voices:
            person, inferred = find_person(memory, conversation, extracted, set(person_of_speaker.values()))
        if conversation.voices:
            extracted = evidenced_identity(conversation, extracted)
            if person is None:
                person = find_mentioned_person(memory, extracted)
                if person is not None and person.id in person_of_speaker.values():
                    person = None
        # Do not carry a name copied from an earlier person onto a new/unmatched speaker.
        if full_name(extracted) and not named_in(conversation, full_name(extracted), clean(extracted.name)):
            extracted = extracted.model_copy(update={"name": None, "surname": None})
        if person is None:
            # Scoped to the conversation so it never collides with ids backend already stores.
            person = Person(id=unused_id(memory, f"{conversation.id}-P", len(person_of_speaker) + 1),
                            name=None, title=None,
                            role_in_deal=extracted.role_in_deal, appearances=[])
            memory.people.append(person)
        ensure_anonymous_label(memory, person)
        person.name = person.name or full_name(extracted)
        person.surname = person.surname or clean(extracted.surname) or (person.name or "")[:1] or None
        title = clean(extracted.title)
        # A duty guessed from what was said never replaces a title someone actually used.
        if title and not (person.title and is_duty(title) and not is_duty(person.title)):
            person.title = title
        if extracted.role_in_deal != "unknown":
            person.role_in_deal = extracted.role_in_deal
        if full_name(extracted) or clean(extracted.surname) or title or extracted.role_in_deal != "unknown":
            for source in extracted.source_utterance_ids:
                evidence = (conversation.id, source)
                if source in utterance_ids and evidence not in person.identity_sources:
                    person.identity_sources.append(evidence)
        person.appearances.append((conversation.id, extracted.speaker))
        if inferred:
            person.inferred_in.append(conversation.id)
        voice = conversation.voices.get(extracted.speaker)
        if voice is not None:
            remember_voice(person, voice)
        person_of_speaker[extracted.speaker] = person.id

    facts = {f.id: f for f in memory.facts}
    created_ids: set[str] = set()
    for n, extracted in enumerate(extraction.facts, start=1):
        sources = [i for i in extracted.source_utterance_ids if i in utterance_ids]
        if not sources:
            continue
        said_by = "me" if extracted.speaker == SELLER else person_of_speaker.get(extracted.speaker)
        fact = MemoryFact(
            id=unused_id(memory, f"{conversation.id}-F", n, width=2),
            conversation_id=conversation.id,
            type=extracted.type,
            said_by=said_by,
            content=extracted.content,
            source_utterance_ids=sources,
        )
        if extracted.type == "promise":
            fact.owner = extracted.owner or ("me" if extracted.speaker == SELLER else "customer")
            fact.due_text = extracted.due_text
            fact.due_at = deadline(extracted.due_text, conversation.occurred_at.date(), extracted.due_date)
            fact.status = extracted.status or "open"
            if fact.status == "done":
                fact.resolved_in = conversation.id
        previous = facts.get(extracted.supersedes_fact_id or "")
        if previous is not None and (previous.superseded_by is None or previous.superseded_by in created_ids):
            if previous.id in not_newer:
                fact.supersedes = previous.id
                previous.superseded_by = previous.superseded_by or fact.id
            else:
                # The prompt shows only current facts, so a late conversation can only be matched
                # with the newer fact on the same point; that one replaced this, not the reverse.
                fact.superseded_by = previous.id
                previous.supersedes = previous.supersedes or fact.id
        if extracted.type == "decision" and extracted.approver is not None:
            fact.approver_id = approval_person(memory, conversation, extracted.approver,
                                               sources, person_of_speaker)
        memory.facts.append(fact)
        created_ids.add(fact.id)

    reviewed = {update.fact_id for update in extraction.promise_updates}
    unresolved = {update.fact_id for update in extraction.promise_updates if update.status == "open"}
    # Explicit item checks take precedence over the legacy list; conflicting checks stay open.
    resolved = set(extraction.resolved_promise_ids) - reviewed
    for update in extraction.promise_updates:
        if (update.status == "done" and update.fact_id not in unresolved
                and any(i in utterance_ids for i in update.source_utterance_ids)):
            resolved.add(update.fact_id)
    for fact_id in resolved:
        promise = facts.get(fact_id)
        if promise is not None and promise.id in not_newer and promise.type == "promise" and promise.status == "open":
            promise.status = "done"
            promise.resolved_in = conversation.id
