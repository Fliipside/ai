# [API 입구] 대화 기억 API (/api/v1/memory/...)
# backend 요청을 받아 service.py로 넘기고 결과를 돌려줍니다.
# /chunks: 대화 → 청크+벡터, /embed-query: 질문 → 벡터, /rerank: 검색 후보 재정렬
# /extract: 대화 1건 + 지금까지의 기억 → 새로 생기거나 바뀐 사람·핵심 정보
# /graph, /timeline: 저장된 기억 → 관계도(점과 선), 대화별 타임라인 (LLM 없음)
# /ask: 저장된 기억 + 검색된 원문 → 기록에 있는 사실만으로 답

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated

from fastapi import APIRouter, Depends, Request

from app.features.memory.reconciliation import ReconciliationService
from app.features.memory.service import (
    AskService,
    ExtractionService,
    MemoryService,
    relation_graph,
    relation_timeline,
)
from app.providers.llm import create_llm, create_memory_reviewer
from app.providers.rerank import create_reranker
from app.providers.text_embedding import create_text_embedder
from app.schemas.memory import (
    AskRequest,
    AskResult,
    ChunkRequest,
    ChunkResult,
    ExtractRequest,
    ExtractResult,
    ReconcileRequest,
    QueryRequest,
    QueryVector,
    RelationGraph,
    RelationRequest,
    RerankRequest,
    RerankResult,
    Timeline,
)
from app.schemas.response import ApiResponse

router = APIRouter()

# /extract and /ask wait on the LLM for up to minutes. On the shared default pool (CPU count + 4
# threads) a few of them would block /chunks, /embed-query and voice analysis meanwhile.
LLM_THREADS = ThreadPoolExecutor(max_workers=16, thread_name_prefix="llm")


async def on_llm_thread(func, body):
    return await asyncio.get_running_loop().run_in_executor(LLM_THREADS, func, body)


def get_memory_service(request: Request) -> MemoryService:
    # Models load once per process on first use (cached in the providers).
    settings = request.app.state.settings
    return MemoryService(create_text_embedder(settings), create_reranker(settings))


def app_llm(request: Request, extraction: bool = False):
    # One gateway client per use per process, created on the first call that needs it.
    # Extraction gets longer limits (see EXTRACTION_LIMITS); /ask keeps the short ones.
    state = request.app.state
    name = "extraction_llm" if extraction else "llm"
    if getattr(state, name, None) is None:
        setattr(state, name, create_llm(state.settings, extraction=extraction))
    return getattr(state, name)


def get_extraction_service(request: Request) -> ExtractionService:
    state = request.app.state
    reviewer = None
    if state.settings.memory_review_enabled:
        if getattr(state, "memory_reviewer", None) is None:
            state.memory_reviewer = create_memory_reviewer(state.settings)
        reviewer = state.memory_reviewer
    return ExtractionService(app_llm(request, extraction=True), reviewer)


def get_reconciliation_service(request: Request) -> ReconciliationService:
    state = request.app.state
    reviewer = None
    if state.settings.memory_review_enabled:
        if getattr(state, "memory_reviewer", None) is None:
            state.memory_reviewer = create_memory_reviewer(state.settings)
        reviewer = state.memory_reviewer
    return ReconciliationService(reviewer)


def get_ask_service(request: Request) -> AskService:
    return AskService(app_llm(request))


Service = Annotated[MemoryService, Depends(get_memory_service)]
Extraction = Annotated[ExtractionService, Depends(get_extraction_service)]
Ask = Annotated[AskService, Depends(get_ask_service)]


@router.post("/chunks", response_model=ApiResponse[ChunkResult])
async def chunks(body: ChunkRequest, service: Service) -> ApiResponse[ChunkResult]:
    # One interaction's utterances -> chunks with vectors for backend to store in pgvector.
    return ApiResponse[ChunkResult].ok(await asyncio.to_thread(service.chunk, body))


@router.post("/embed-query", response_model=ApiResponse[QueryVector])
async def embed_query(body: QueryRequest, service: Service) -> ApiResponse[QueryVector]:
    # Question -> vector for backend's pgvector search.
    return ApiResponse[QueryVector].ok(await asyncio.to_thread(service.embed_query, body.text))


@router.post("/rerank", response_model=ApiResponse[RerankResult])
async def rerank(body: RerankRequest, service: Service) -> ApiResponse[RerankResult]:
    # Reorder backend's top pgvector matches, best first.
    return ApiResponse[RerankResult].ok(await asyncio.to_thread(service.rerank, body))


@router.post("/extract", response_model=ApiResponse[ExtractResult])
async def extract(body: ExtractRequest, service: Extraction) -> ApiResponse[ExtractResult]:
    # Code matches voices; extract facts, then optionally confirm links and task completion.
    # Backend stores the analysis first, then upserts the returned memory changes.
    return ApiResponse[ExtractResult].ok(await on_llm_thread(service.extract, body))


@router.post("/reconcile", response_model=ApiResponse[ExtractResult])
async def reconcile(body: ReconcileRequest,
                    service: Annotated[ReconciliationService, Depends(get_reconciliation_service)]) -> ApiResponse[ExtractResult]:
    # Preserve cached people/fact content; only revisit version/completion relationships.
    return ApiResponse[ExtractResult].ok(await on_llm_thread(service.reconcile, body))


@router.post("/graph", response_model=ApiResponse[RelationGraph])
async def graph(body: RelationRequest) -> ApiResponse[RelationGraph]:
    # Stored memory -> nodes and edges for the relationship map. Up to about a second for the
    # largest memory, so it runs off the event loop like the other endpoints.
    return ApiResponse[RelationGraph].ok(await asyncio.to_thread(relation_graph, body))


@router.post("/timeline", response_model=ApiResponse[Timeline])
async def timeline(body: RelationRequest) -> ApiResponse[Timeline]:
    # Stored memory -> what happened in each conversation, then the promises still open.
    return ApiResponse[Timeline].ok(await asyncio.to_thread(relation_timeline, body))


@router.post("/ask", response_model=ApiResponse[AskResult])
async def ask(body: AskRequest, service: Ask) -> ApiResponse[AskResult]:
    # One LLM call, usually 5-20 seconds. Answers only from the stored memory and passages, no advice.
    return ApiResponse[AskResult].ok(await on_llm_thread(service.ask, body))
