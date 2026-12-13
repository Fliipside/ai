# [테스트] 질문 답변 API 테스트
# 가짜 LLM으로 프롬프트에 들어가는 기록(바뀐 정보, 약속 상태·기한, 원문 발췌, 권한 밖 대화 제외)과
# 짧은 id 되돌리기, 근거 없는 답 처리, 두 번째 호출(빠진 정보 덧붙이기), 잘못된 요청·LLM 오류를 확인합니다.

import pytest
from fastapi.testclient import TestClient

from app.api.v1.memory import get_ask_service
from app.core.errors import AppError
from app.features.memory import answering
from app.features.memory import service as memory_service
from app.features.memory.service import AskService
from app.main import create_app
from app.schemas.memory import AskDraft, AskMissing, AskPoint
from tests.test_memory_extract_api import FIRST, JOB1, JOB2, SECOND
from tests.test_memory_relations_api import stored


class AnsweringLLM:
    """Answers the draft call with `reply`; the second call with `second` (missing facts), or with
    nothing added when `second` is None."""

    name = "fake:llm"

    def __init__(self, reply: dict | Exception, second: dict | Exception | None = None) -> None:
        self.reply = reply
        self.second = second
        self.prompts: list[str] = []
        self.schemas: list[type] = []

    def generate(self, system, prompt, schema):
        self.prompts.append(prompt)
        self.schemas.append(schema)
        reply = self.reply if schema is AskDraft else self.second
        if isinstance(reply, Exception):
            raise reply
        if reply is None:
            reply = {"missing": []}
        return schema.model_validate(reply)


def point(text: str = "처음 3개 라인에서 9월 14일 대화에서 5개 라인으로 늘었습니다.", **fields) -> dict:
    return {"text": text, "fact_ids": [], "passage_ids": [], **fields}


def answer(*points: dict, answerable: bool = True) -> dict:
    return {"answerable": answerable, "points": list(points) or [point()]}


def ask(llm: AnsweringLLM, memory: dict, question: str = "라인 수가 바뀌었어?", **body):
    app = create_app()
    app.dependency_overrides[get_ask_service] = lambda: AskService(llm)
    payload = {"company": "누리정밀", "question": question, "memory": memory, "as_of": "2026-11-01"} | body
    return TestClient(app).post("/api/v1/memory/ask", json=payload)


def test_answer_points_back_to_the_facts_it_used() -> None:
    llm = AnsweringLLM(answer(point(fact_ids=["F3", "F2"]), point("이전 값입니다.", fact_ids=["F3"])))
    response = ask(llm, stored(FIRST, SECOND))

    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert (data["model"], data["answerable"]) == ("fake:llm", True)
    # Short ids go back to real ones, without repeats.
    assert data["fact_ids"] == [f"{JOB2}-F01", f"{JOB1}-F02"]


def test_prompt_shows_changes_promise_state_and_the_question() -> None:
    llm = AnsweringLLM(answer())
    ask(llm, stored(FIRST, SECOND))

    prompt = llm.prompts[0]
    assert "오늘: 2026-11-01 (Sun)" in prompt
    assert "- 박지훈 대리, 내부 지지자, 2026-09-07 (Mon), 2026-09-14 (Mon)" in prompt
    assert '2026-09-07 (Mon) 미팅 "미팅 7일"' in prompt
    assert "- F1 [약속] 나: 자료를 보낸다. (할 사람 나, 기한 2026-09-10, 완료)" in prompt
    assert "- F2 [요구사항] 박지훈 대리: 3개 라인에 적용한다. (바뀜 → F3)" in prompt
    assert "- 이 대화에서 지켜진 약속: F1" in prompt
    assert prompt.endswith("질문: 라인 수가 바뀌었어?")


def test_passages_are_shown_and_cited_by_their_own_ids() -> None:
    llm = AnsweringLLM(answer(point(passage_ids=["C2"])))
    passages = [{"id": "chunk-17", "text": "누리정밀 | 2026-09-07 미팅 | 미팅 7일\n[고객] 3개 라인에 쓰려고요."},
                {"id": "chunk-42", "text": "누리정밀 | 2026-09-14 미팅 | 미팅 14일\n[고객] 라인은 5개로 늘리기로 했어요."}]
    data = ask(llm, stored(FIRST, SECOND), passages=passages).json()["data"]

    assert "[C2] 누리정밀 | 2026-09-14 미팅 | 미팅 14일\n[고객] 라인은 5개로 늘리기로 했어요." in llm.prompts[0]
    assert (data["passage_ids"], data["answerable"]) == (["chunk-42"], True)


def test_instructions_name_the_short_ids_the_records_use() -> None:
    # The id format is set once in answering.py and filled into the instruction files.
    for instructions in (answering.ASK_PROMPT, answering.ASK_MORE_PROMPT):
        assert f"{answering.FACT_ID}1, {answering.PASSAGE_ID}1 같은 id" in instructions
        assert "$" not in instructions


def test_answer_without_valid_evidence_is_not_answerable() -> None:
    # A made-up id points at nothing, so the answer cannot be checked against the records.
    llm = AnsweringLLM(answer(point(fact_ids=["F99"], passage_ids=["C1"])))
    data = ask(llm, stored(FIRST, SECOND)).json()["data"]

    assert (data["fact_ids"], data["passage_ids"], data["answerable"]) == ([], [], False)


def test_conversations_left_out_are_not_shown() -> None:
    # Backend leaves out conversations the viewer may not see; their facts must not leak into the answer.
    memory = stored(FIRST, SECOND)
    memory["conversations"] = memory["conversations"][:1]
    llm = AnsweringLLM(answer())
    ask(llm, memory)

    prompt = llm.prompts[0]
    assert "미팅 14일" not in prompt and "5개 라인" not in prompt
    # The promise was kept in the hidden conversation, so here it still looks open (and late).
    assert "(할 사람 나, 기한 2026-09-10, 남음, 오늘 기준 기한 지남)" in prompt


def test_customer_without_conversations_still_gets_an_answer() -> None:
    llm = AnsweringLLM(answer(point("기록에서 찾을 수 없습니다."), answerable=False))
    data = ask(llm, {"conversations": [], "people": [], "facts": []}).json()["data"]

    assert (data["answer"], data["answerable"]) == ("기록에서 찾을 수 없습니다.", False)
    assert "- 없음" in llm.prompts[0]


@pytest.mark.parametrize("body", [{"question": "  "}, {"question": "가" * 1001},
                                  {"passages": [{"id": "c", "text": "t"}] * 11}])
def test_invalid_request_is_rejected(body) -> None:
    response = ask(AnsweringLLM(answer()), stored(FIRST), **body)

    assert response.status_code == 422
    assert response.json()["code"] == "INVALID_REQUEST"


def test_too_large_memory_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(memory_service, "MAX_ASK_FACTS", 1)
    llm = AnsweringLLM(answer())
    response = ask(llm, stored(FIRST, SECOND))

    assert response.status_code == 413
    assert response.json()["code"] == "MEMORY_TOO_LARGE"
    assert llm.prompts == []


def test_llm_error_is_passed_on() -> None:
    llm = AnsweringLLM(AppError(status_code=502, code="LLM_UNAVAILABLE", message="LLM 게이트웨이 호출에 실패했습니다"))
    response = ask(llm, stored(FIRST))

    assert response.status_code == 502
    assert response.json()["code"] == "LLM_UNAVAILABLE"


def test_null_id_list_counts_as_none() -> None:
    # Models sometimes answer null instead of [], which would otherwise cost a retry.
    reply = AskPoint.model_validate(point(fact_ids=None, passage_ids=None))

    assert (reply.fact_ids, reply.passage_ids) == ([], [])


def test_facts_the_draft_left_out_are_added_after_it() -> None:
    # The second call sees the other facts of the conversation the draft drew on.
    llm = AnsweringLLM(answer(point("라인은 5개입니다.", fact_ids=["F3"])),
                       {"missing": [point("처음에는 3개 라인이었습니다.", fact_ids=["F2"])]})
    data = ask(llm, stored(FIRST, SECOND)).json()["data"]

    assert llm.schemas == [AskDraft, AskMissing]
    assert "초안:\n1. 라인은 5개입니다." in llm.prompts[1]
    assert data["answer"] == "라인은 5개입니다. 처음에는 3개 라인이었습니다."
    assert data["fact_ids"] == [f"{JOB2}-F01", f"{JOB1}-F02"]


def test_second_call_sees_other_facts_of_the_cited_conversation() -> None:
    llm = AnsweringLLM(answer(point("라인은 5개입니다.", fact_ids=["F3"])))
    ask(llm, stored(FIRST, SECOND))

    # F3 comes from the second conversation; its other facts are listed, the cited one is not.
    listed = llm.prompts[1].split("함께 볼 정보:\n", 1)[1]
    assert "F3 " not in listed and "F1 " not in listed


def test_failed_second_call_still_answers_with_the_draft() -> None:
    llm = AnsweringLLM(answer(point(fact_ids=["F3"])), AppError(status_code=502, code="LLM_BAD_RESPONSE", message="형식"))
    response = ask(llm, stored(FIRST, SECOND))

    assert response.status_code == 200
    assert response.json()["data"]["answer"].startswith("처음 3개 라인에서")


def test_unanswerable_draft_gets_no_second_call() -> None:
    llm = AnsweringLLM(answer(point("기록에서 찾을 수 없습니다."), answerable=False))
    ask(llm, stored(FIRST, SECOND))

    assert llm.schemas == [AskDraft]
