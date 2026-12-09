# [데이터 형식] 대화 기억 API의 요청·응답 모양
# 필드 이름, 필수 여부, 길이 제한을 정합니다. backend와 맞춰야 하는 계약입니다.

from datetime import date, datetime
from zoneinfo import ZoneInfo
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from app.schemas.voice import Utterance, Voiceprint

InteractionKind = Literal["meeting", "call"]
QueryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
KST = ZoneInfo("Asia/Seoul")
# Fixed node ids in the relationship map; "me" is also said_by for our side.
RESERVED_IDS = {"company", "me"}


def not_reserved(value: str) -> str:
    if value in RESERVED_IDS:
        raise ValueError(f"id must not be one of {sorted(RESERVED_IDS)}")
    return value


def korean_time(value: datetime) -> datetime:
    # Dates shown to the LLM and on screens ("내일까지" resolved from the conversation day) are
    # Korean days, where the recordings are made. backend keeps times in UTC, so a meeting at
    # 08:30 KST arrives as 23:30 the day before; a time without an offset is read as Korean time.
    try:
        return value.replace(tzinfo=KST) if value.tzinfo is None else value.astimezone(KST)
    except OverflowError as exc:
        # e.g. 9999-12-31T23:59-12:00 is past the last date Python can hold in Korean time.
        raise ValueError("time is out of range") from exc


ConversationTime = Annotated[datetime, AfterValidator(korean_time)]


class StoredUtterance(Utterance):
    # Stable id so chunks can point back to the original speech and time.
    id: str


class MemoryChunk(BaseModel):
    text: str
    start: float
    end: float
    utterance_ids: list[str]


class InteractionContext(BaseModel):
    # Becomes the "회사 | 날짜 미팅/통화 | 제목" header embedded with every chunk; the date is the
    # Korean day, whatever offset occurred_at was sent with.
    company: str = Field(min_length=1)
    kind: InteractionKind
    occurred_at: ConversationTime
    title: str


class ChunkRequest(BaseModel):
    utterances: list[StoredUtterance] = Field(max_length=5000)
    context: InteractionContext | None = None


class EmbeddedChunk(MemoryChunk):
    # Text that was embedded: `text` with the context header, if any.
    embed_text: str
    vector: list[float]


class ChunkResult(BaseModel):
    # Store with the vectors; only vectors from the same model are comparable.
    model: str
    chunks: list[EmbeddedChunk]


class QueryRequest(BaseModel):
    text: QueryText


class QueryVector(BaseModel):
    model: str
    vector: list[float]


class RerankCandidate(BaseModel):
    id: str
    # Send the chunk's embed_text so the reranker also sees the context header.
    text: str


class RerankRequest(BaseModel):
    query: QueryText
    candidates: list[RerankCandidate] = Field(max_length=50)
    top_k: int | None = Field(default=None, ge=1)


class RankedCandidate(BaseModel):
    id: str
    score: float


class RerankResult(BaseModel):
    model: str
    results: list[RankedCandidate]


# Key information extraction (one conversation -> facts) and relationship memory.

FactType = Literal["requirement", "price_reaction", "promise", "purchase_timing", "buying_signal", "decision"]
DealRole = Literal["champion", "influencer", "decision_maker", "procurement", "unknown"]
PromiseOwner = Literal["me", "customer"]


class ConversationRef(BaseModel):
    # A conversation without its utterances: enough to name it in the prompt and the map.
    id: Annotated[str, Field(min_length=1), AfterValidator(not_reserved)]
    kind: InteractionKind
    occurred_at: ConversationTime
    title: str


class Conversation(ConversationRef):
    utterances: list[StoredUtterance] = Field(min_length=1, max_length=5000)
    # Copy speakers[].voiceprint from /voice/analyze, keyed by speaker label.
    voices: dict[str, Voiceprint | None] = Field(default_factory=dict, max_length=100)

    @model_validator(mode="after")
    def utterance_ids_are_unique(self) -> Self:
        # Facts point back to utterances by id, so an id must name one utterance.
        if len({u.id for u in self.utterances}) != len(self.utterances):
            raise ValueError("utterance ids must be unique within a conversation")
        speakers = {u.speaker for u in self.utterances}
        if self.voices.keys() - speakers - {"me"}:
            raise ValueError("voice labels must occur in the conversation")
        return self


# What the LLM returns for one conversation. Every field is required (null when unknown)
# so the structured output schema stays strict.
class ExtractedPerson(BaseModel):
    speaker: str  # label in this conversation, e.g. "A" or "SPEAKER_01"
    known_person_id: str | None  # compatibility field; the model must return null (code matches people)
    name: str | None  # full name, only when said
    surname: str | None  # family name alone, e.g. "박" from "박 대리님"
    title: str | None
    role_in_deal: DealRole
    # Evidence for this speaker's own identity/role, not people mentioned in their speech.
    source_utterance_ids: list[str] = Field(default_factory=list)


class ExtractedApprover(BaseModel):
    # An explicitly stated final approver, possibly absent from this conversation.
    speaker: str | None  # current speaker label only if the referent is unambiguous
    name: str | None
    surname: str | None
    title: str | None


class ExtractedFact(BaseModel):
    type: FactType
    speaker: str  # "me" or a customer speaker label
    content: str
    source_utterance_ids: list[str]
    owner: PromiseOwner | None  # promise only: who must act
    due_text: str | None  # promise only: the deadline as said
    due_date: str | None  # promise only: YYYY-MM-DD resolved from the conversation date
    supersedes_fact_id: str | None  # an earlier fact this one changes
    approver: ExtractedApprover | None = None  # decision only; explicit final approval
    status: Literal["open", "done"] | None = None  # promise: pending work versus reported completion


class PromiseUpdate(BaseModel):
    fact_id: str
    status: Literal["open", "done"]
    source_utterance_ids: list[str]


class ConversationExtraction(BaseModel):
    # Review every old task explicitly before emitting new work.
    promise_updates: list[PromiseUpdate] = Field(default_factory=list)
    resolved_promise_ids: list[str]  # earlier open promises fulfilled in this conversation
    people: list[ExtractedPerson]
    facts: list[ExtractedFact]


class Person(BaseModel):
    id: str
    name: str | None
    surname: str | None = None
    title: str | None
    role_in_deal: DealRole
    # (conversation id, speaker label) pairs this person spoke as
    appearances: list[tuple[str, str]]
    # conversations where this person was recognized from context rather than by name
    inferred_in: list[str] = []
    voiceprint: Voiceprint | None = None
    anonymous_label: str | None = None  # stable display while name is unknown
    mentioned_in: list[str] = Field(default_factory=list)  # mentions are not attendance
    identity_sources: list[tuple[str, str]] = Field(default_factory=list)  # (conversation, utterance)


class MemoryFact(BaseModel):
    id: str
    conversation_id: str
    type: FactType
    said_by: str | None  # "me", a person id, or None when the speaker is not identified
    content: str
    source_utterance_ids: list[str]
    owner: PromiseOwner | None = None
    due_text: str | None = None
    due_at: str | None = None
    status: Literal["open", "done"] | None = None  # promise only
    resolved_in: str | None = None
    supersedes: str | None = None
    superseded_by: str | None = None
    approver_id: str | None = None  # linked final approver, supported by this fact's sources


class CompanyMemory(BaseModel):
    company: str
    # Conversations already applied; earlier ones may come without utterances (from MemoryState).
    conversations: list[ConversationRef]
    people: list[Person]
    facts: list[MemoryFact]


# POST /memory/extract: backend keeps the memory and sends it with each new conversation.

class MemoryState(BaseModel):
    # Everything stored so far for this customer company; empty for its first conversation.
    conversations: list[ConversationRef] = Field(default=[], max_length=1000)
    people: list[Person] = Field(default=[], max_length=500)
    facts: list[MemoryFact] = Field(default=[], max_length=5000)

    @model_validator(mode="after")
    def ids_are_unique(self) -> Self:
        # Each id gets one short alias in the prompt and one node in the relationship map,
        # so a repeated id, even across kinds, would make it ambiguous.
        ids = [i.id for items in (self.conversations, self.people, self.facts) for i in items]
        if len(set(ids)) != len(ids):
            raise ValueError("conversation, person and fact ids must all be unique")
        for i in ids:
            not_reserved(i)
        return self


class ExtractRequest(BaseModel):
    company: str = Field(min_length=1)
    conversation: Conversation
    memory: MemoryState = MemoryState()


class ExtractResult(BaseModel):
    model: str
    # Upsert both by id: new ones plus earlier ones this conversation changed
    # (a person seen again, a promise now done, a fact replaced by a newer one).
    people: list[Person]
    facts: list[MemoryFact]


class ReconcileRequest(ExtractRequest):
    # Already extracted data, loaded from backend storage. No extraction LLM is used.
    extraction: ExtractResult


# POST /memory/ask: a question answered from the stored memory only, no advice.

class AskPassage(BaseModel):
    id: str = Field(min_length=1)
    # A chunk's embed_text from backend's search, so the answer can use the original wording.
    text: str = Field(min_length=1, max_length=4000)


class AskRequest(BaseModel):
    company: str = Field(min_length=1)
    question: QueryText
    # Send only what the viewer may see; facts of conversations left out are dropped.
    memory: MemoryState
    passages: list[AskPassage] = Field(default=[], max_length=10)
    # "Today" for questions like what is overdue; today in Korea when left out.
    as_of: date | None = None


# What the LLM returns. Every field is required so the structured output schema stays strict.
# The answer comes as one sentence per point: written as one paragraph, a small model (gpt-6-luna)
# dropped details while compressing them; one sentence per fact keeps them.
class AskPoint(BaseModel):
    text: str
    fact_ids: list[str]  # facts this sentence is based on
    passage_ids: list[str]

    @field_validator("fact_ids", "passage_ids", mode="before")
    @classmethod
    def none_is_empty(cls, value):
        # Models sometimes answer null for "none", which would cost a retry.
        return [] if value is None else value


class AskDraft(BaseModel):
    answerable: bool  # false when the records do not hold the answer
    points: list[AskPoint]


class AskMissing(BaseModel):
    """Related facts the draft left out, added after it."""
    missing: list[AskPoint]


class AskResult(BaseModel):
    model: str
    answer: str
    # false: the stored memory does not hold the answer; show the answer as "기록 없음".
    answerable: bool
    fact_ids: list[str]  # facts the answer is based on (their source_utterance_ids lead to the original)
    passage_ids: list[str]


# POST /memory/graph and /memory/timeline: drawn from the stored memory, no LLM call.

class RelationRequest(BaseModel):
    company: str = Field(min_length=1)
    # Send only what the viewer may see; facts of conversations left out are dropped.
    memory: MemoryState
    # Promises due before this day are marked overdue; today in Korea when left out.
    as_of: date | None = None


GraphNodeType = Literal["company", "me", "person", "conversation", "fact"]
GraphEdgeType = Literal["sells_to", "member_of", "attended", "mentioned_in", "said", "todo", "changed", "resolved_in", "approval_by"]


class GraphNode(BaseModel):
    id: str
    type: GraphNodeType
    # Style group: a role for people, a fact type or superseded / open_promise / overdue for facts.
    group: str
    label: str
    title: str | None = None  # full text of a fact
    role_in_deal: DealRole | None = None
    # person only: conversations where this person was linked by a guess, not by a name said there
    inferred_in: list[str] | None = None
    fact_type: FactType | None = None
    status: Literal["open", "done"] | None = None
    due_at: str | None = None


class GraphEdge(BaseModel):
    # vis-network names the ends from/to; `from` is a Python keyword, hence the alias.
    model_config = ConfigDict(populate_by_name=True)

    from_: str = Field(alias="from")
    to: str
    type: GraphEdgeType
    label: str
    dashes: bool = False
    evidence_fact_id: str | None = None  # approval edge's supporting fact


class RelationGraph(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class TimelinePerson(BaseModel):
    id: str
    label: str
    role_in_deal: DealRole
    first_seen: bool  # this is the first conversation this person appears in
    inferred: bool = False  # linked to the earlier person by a guess here; worth a check by the user


class TimelineEvent(BaseModel):
    # fact: new information, promise: a new promise, changed: replaces an earlier fact
    # (previous_content), promise_done: an earlier promise fulfilled in this conversation.
    type: Literal["fact", "promise", "changed", "promise_done"]
    fact_id: str
    fact_type: FactType
    content: str
    said_by: str | None  # "나", a person's label, or None when not identified
    owner: PromiseOwner | None = None
    due_at: str | None = None
    previous_content: str | None = None


class TimelineEntry(BaseModel):
    conversation_id: str
    occurred_at: datetime
    kind: InteractionKind
    title: str
    participants: list[TimelinePerson]
    events: list[TimelineEvent]


class UpcomingPromise(BaseModel):
    fact_id: str
    conversation_id: str
    owner: PromiseOwner | None
    content: str
    due_at: str | None
    due_text: str | None
    overdue: bool


class Timeline(BaseModel):
    company: str
    as_of: str | None
    entries: list[TimelineEntry]  # oldest conversation first
    upcoming: list[UpcomingPromise]  # open promises, earliest due first, undated last
