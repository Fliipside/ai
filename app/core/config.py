# [공통 설정] 환경 변수(.env)로 바꿀 수 있는 설정값
# API 키, 화자 분리 엔진, 임베딩·재정렬 모델 이름 등을 읽어 옵니다.

from functools import lru_cache
from typing import Literal

from dotenv import find_dotenv, load_dotenv
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def load_environment() -> None:
    env_file = find_dotenv(usecwd=True)
    if env_file:
        load_dotenv(env_file, override=False)


load_environment()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    app_name: str = "Flipside AI"
    api_v1_prefix: str = "/api/v1"

    groq_api_key: SecretStr = SecretStr("")
    groq_stt_model: str = "whisper-large-v3"

    diarization_engine: Literal["pyannote", "sherpa_onnx"] = "pyannote"
    hf_token: SecretStr = SecretStr("")
    # Hugging Face repo id or a local directory with the same layout.
    pyannote_model: str = "pyannote/speaker-diarization-community-1"
    # Window step as a ratio of the 10s window (pyannote default 0.1); larger is faster.
    pyannote_segmentation_step: float = 0.5
    sherpa_segmentation_model: str = ""
    sherpa_embedding_model: str = ""
    # Cosine distance for merging speakers when the speaker count is not given.
    sherpa_cluster_threshold: float = 0.5
    sherpa_num_threads: int = 4

    # Cosine similarity needed to label a speaker as "me". On our recordings (pyannote)
    # the user scored about 0.84 and other people about 0.2.
    voice_match_threshold: float | None = 0.5
    # Longer recordings are rejected before any model runs (Groq allows 7,200 audio s/hour).
    voice_max_audio_seconds: float = 3600
    voice_enroll_min_seconds: float = 5
    # Retry-After sent while another analysis is running.
    voice_busy_retry_seconds: int = 60
    # Load models at startup so the first request does not wait for them.
    voice_preload_models: bool = False

    # Hugging Face sentence-transformers model for conversation memory search.
    text_embedding_model: str = "BAAI/bge-m3"
    # Cross-encoder that reorders the top pgvector matches.
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    # Load both search models in the background at startup, so the first search after a deploy
    # does not wait for them (about 2 GB each, downloaded on the first run).
    memory_preload_models: bool = False

    # LLM for /extract and /ask: any OpenAI-compatible API. gpt-6-luna on the contest gateway; for OpenAI
    # directly set LLM_BASE_URL=https://api.openai.com/v1 and an OpenAI key.
    # gpt-6-luna costs about a tenth of claude-sonnet-5-5; its accuracy against it is in README (핵심 정보 추출·관계 기억 구성).
    llm_api_key: SecretStr = SecretStr("")
    llm_base_url: str = "https://gateway.aitestbed.kr/v1"
    llm_model: str = "gpt-6-luna"
    # Sent as reasoning_effort (low | medium | high); empty = model default. With gpt-6-luna, /ask at
    # medium answered 3 points better on unseen scenarios than at low (about 20 s and 2 won a question).
    llm_reasoning_effort: str | None = "medium"
    # /extract copies facts from the supplied conversation; identity is resolved by code.
    # Keep reasoning low by default. None falls back to LLM_REASONING_EFFORT.
    llm_extraction_reasoning_effort: str | None = "low"
    # Optional fact-link/task review after extraction; never used for speaker identity.
    memory_review_enabled: bool = True

@lru_cache
def get_settings() -> Settings:
    return Settings()
