# [AI 모델] LLM 고르기
# 설정(LLM_API_KEY, LLM_MODEL, LLM_BASE_URL, LLM_REASONING_EFFORT, LLM_EXTRACTION_REASONING_EFFORT)을 보고 사용할 LLM을 만들어 줍니다.

from app.core.config import Settings
from app.providers.llm.base import StructuredLLM


# Extraction reads a whole meeting. An hour-long one (150-650 utterances) took 110-160 seconds
# a call, most of it hidden reasoning, and wrote up to 57 facts (about 13,000 characters), past the
# 120-second and 4096-token limits that fit /ask. It runs in backend's job queue, so it may take longer.
# gpt-6-luna's hidden reasoning counts toward max_tokens too: a 389-utterance meeting with 172 facts
# needed 18,145 tokens in 114 seconds (16,000 cut it off), so the limit has room for twice that.
EXTRACTION_LIMITS = {"max_tokens": 32000, "call_timeout": 420, "total_timeout": 600}


def create_llm(settings: Settings, extraction: bool = False) -> StructuredLLM:
    from app.providers.llm.gateway import GatewayLLM

    return GatewayLLM(
        api_key=settings.llm_api_key.get_secret_value(),
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        reasoning_effort=(extraction and settings.llm_extraction_reasoning_effort) or settings.llm_reasoning_effort,
        **(EXTRACTION_LIMITS if extraction else {}),
    )
