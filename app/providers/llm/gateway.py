# [AI 모델] 대회 지원 LLM 게이트웨이 (OpenAI 호환, 기본 claude-sonnet-5-5 + 사고 low)
# 지시문과 대화를 보내고, 정해진 모양(JSON)대로 검증된 결과를 받습니다. 토큰 사용량도 셉니다.

import asyncio
import json
import logging
import re
import time
from collections import Counter
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.core.errors import AppError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

GATEWAY_URL = "https://gateway.aitestbed.kr/v1"
CLAUDE_SONNET = "claude-sonnet-5-5"
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")
# Below this many seconds left, another call would only time out.
MIN_CALL_SECONDS = 10


def short_errors(exc: ValidationError) -> str:
    """Where and why the reply did not fit, without its values: they hold customer names and facts."""
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or '(전체)'}: {e['msg']}"
                     for e in exc.errors(include_url=False, include_input=False))[:1000]


class TransientLLMError(Exception):
    """Timeout, dropped connection, rate limit or gateway 5xx: worth one more try."""


def compact_schema(schema: type[BaseModel]) -> str:
    """A short JSON-like outline of the schema; much smaller than the full JSON Schema."""
    full = schema.model_json_schema()
    defs = full.get("$defs", {})

    def outline(node: dict) -> str:
        if "$ref" in node:
            return outline(defs[node["$ref"].split("/")[-1]])
        if "anyOf" in node:
            return "|".join(outline(n) for n in node["anyOf"])
        if "enum" in node:
            return "|".join(json.dumps(v, ensure_ascii=False) for v in node["enum"])
        kind = node.get("type")
        if kind == "object":
            return "{" + ", ".join(f'"{k}": {outline(v)}' for k, v in node.get("properties", {}).items()) + "}"
        if kind == "array":
            return "[" + outline(node.get("items", {})) + ", ...]"
        return {"string": "문자열", "integer": "정수", "number": "숫자", "boolean": "true|false"}.get(kind, kind or "값")

    return outline(full)


class GatewayLLM:
    def __init__(self, api_key: str, model: str = CLAUDE_SONNET, base_url: str = GATEWAY_URL,
                 reasoning_effort: str | None = "low", attempts: int = 2, max_tokens: int = 4096,
                 call_timeout: float = 120, total_timeout: float = 240) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.reasoning_effort = reasoning_effort
        self.attempts = attempts
        # One extraction took 10-40 seconds. total_timeout bounds all attempts together so a
        # caller with a longer timeout never gives up while this is still running (and billing).
        self.call_timeout = call_timeout
        self.total_timeout = total_timeout
        # The JSON reply is about 1.5k tokens. Some replies kept generating after the JSON until
        # the limit, and every one of those tokens is billed, so keep the limit close to need.
        self.max_tokens = max_tokens
        self.name = f"gateway:{model}" + (f":{reasoning_effort}" if reasoning_effort else "")
        # prompt / completion / reasoning / cached tokens, calls, retries
        self.usage: Counter = Counter()

    def generate(self, system: str, prompt: str, schema: type[T]) -> T:
        self._client_class()  # fail fast when not configured
        # The shape is written into the instructions and validated here instead of using
        # response_format: JSON mode made models behind the gateway run to the output limit.
        instructions = (
            f"{system}\n\n결과는 아래 모양의 JSON 객체 하나로만, 공백·줄바꿈 없이 한 줄로 답한다. "
            f"모든 키를 쓰고 모르는 값은 null이다.\n{compact_schema(schema)}"
        )
        messages = [{"role": "system", "content": instructions}, {"role": "user", "content": prompt}]
        error, unavailable = "", False
        deadline = time.monotonic() + self.total_timeout
        for _ in range(self.attempts):
            remaining = deadline - time.monotonic()
            if remaining < MIN_CALL_SECONDS:
                break
            try:
                text = self._complete(messages, min(self.call_timeout, remaining))
            except TransientLLMError as exc:
                error, unavailable = str(exc), True
                self.usage["retries"] += 1
                continue
            unavailable = False
            if text is None:
                # The gateway now and then ends a reply with no content; the same request again works.
                error = "빈 응답"
                self.usage["retries"] += 1
                continue
            try:
                return schema.model_validate_json(FENCE.sub("", text.strip()))
            except ValidationError as exc:
                error = short_errors(exc)
                logger.warning("LLM reply did not match %s: %s", schema.__name__, error)
                self.usage["retries"] += 1
                messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"모양과 맞지 않습니다. 오류를 고쳐 JSON만 다시 답하세요.\n{error}"},
                ]
        if unavailable:
            raise AppError(status_code=502, code="LLM_UNAVAILABLE",
                           message=f"LLM 게이트웨이 호출에 실패했습니다: {error[:200]}")
        raise AppError(status_code=502, code="LLM_BAD_RESPONSE",
                       message=f"LLM 응답이 형식에 맞지 않습니다: {error[:200]}")

    def _client_class(self):
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise AppError(status_code=503, code="LLM_NOT_CONFIGURED",
                           message="openai 패키지가 설치되지 않았습니다.") from exc
        if not self.api_key:
            raise AppError(status_code=503, code="LLM_NOT_CONFIGURED",
                           message="LLM_API_KEY가 설정되지 않았습니다.")
        return AsyncOpenAI

    def _get_client(self):
        # Retries are done in generate() so they stay within total_timeout. A new client per call:
        # each call runs in its own event loop (see _complete), and an async client is tied to one.
        return self._client_class()(base_url=self.base_url, api_key=self.api_key, max_retries=0)

    def _complete(self, messages: list[dict], timeout: float) -> str | None:
        from openai import APIConnectionError, APIError, InternalServerError, RateLimitError

        extra = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}

        async def call():
            async with self._get_client() as client:
                # httpx's timeout limits each step (connect, each read), not the whole request,
                # so a slow reply could run past the total. wait_for cancels the request itself
                # at the limit, which closes the connection, instead of only no longer waiting.
                return await asyncio.wait_for(client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    timeout=timeout,
                    **extra,
                ), timeout)

        try:
            # generate() is called from worker threads (asyncio.to_thread) and scripts, never
            # from inside a running event loop.
            response = asyncio.run(call())
        except (TimeoutError, APIConnectionError, RateLimitError, InternalServerError) as exc:
            # APIConnectionError includes timeouts.
            logger.warning("LLM gateway error, may retry: %s %s", type(exc).__name__, exc)
            raise TransientLLMError(type(exc).__name__) from exc
        except APIError as exc:
            logger.error("LLM gateway error: %s", exc)
            raise AppError(status_code=502, code="LLM_UNAVAILABLE",
                           message="LLM 게이트웨이 호출에 실패했습니다.") from exc
        self._count(response.usage)
        choice = response.choices[0]
        if not choice.message.content:
            logger.warning("LLM reply was empty (finish_reason=%s, %s tokens)", choice.finish_reason,
                           response.usage and response.usage.completion_tokens)
            return None
        if choice.finish_reason == "length":
            # Output limit hit; the JSON may still be complete, so let validation decide.
            logger.warning("LLM reply hit max_tokens (%s tokens)", response.usage and response.usage.completion_tokens)
        return choice.message.content

    def _count(self, usage) -> None:
        self.usage["calls"] += 1
        if usage is None:
            return
        self.usage["prompt"] += usage.prompt_tokens or 0
        self.usage["completion"] += usage.completion_tokens or 0
        details = getattr(usage, "completion_tokens_details", None)
        self.usage["reasoning"] += getattr(details, "reasoning_tokens", 0) or 0
        cached = getattr(usage, "prompt_tokens_details", None)
        self.usage["cached"] += getattr(cached, "cached_tokens", 0) or 0
