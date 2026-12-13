# [AI 모델] LLM 고르기
# 설정(LLM_API_KEY, LLM_MODEL, LLM_BASE_URL, LLM_REASONING_EFFORT, LLM_EXTRACTION_REASONING_EFFORT)을 보고 사용할 LLM을 만들어 줍니다.

from app.core.config import Settings
from app.providers.llm.base import StructuredLLM


# Safety ceilings for large structured replies, not a target reasoning budget.
# Reasoning effort is configured separately; extraction defaults to low.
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


def create_memory_reviewer(settings: Settings) -> StructuredLLM:
    from app.providers.llm.gateway import GatewayLLM
    return GatewayLLM(api_key=settings.llm_api_key.get_secret_value(), model=settings.llm_model,
                      base_url=settings.llm_base_url, reasoning_effort="low",
                      max_tokens=16384, call_timeout=90, total_timeout=120)
