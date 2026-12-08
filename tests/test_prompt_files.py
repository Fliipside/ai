# [테스트] 지시문 파일 채우기
# 지시문의 $자리가 모두 코드(응답 형식·기록에 쓰는 말)에서 채워지는지, 코드에 없는 이름이 남으면 바로 오류가
# 나는지 확인합니다.

import pytest

from app.features.memory import answering, extraction
from app.features.memory.prompt_files import fill, schema_words
from app.schemas.memory import ConversationExtraction, PersonLinks


@pytest.mark.parametrize("instructions", [
    extraction.SYSTEM_PROMPT, extraction.LINKING_PROMPT, extraction.NO_SELLER_NOTE,
    extraction.NO_SELLER_LINK_NOTE, answering.ASK_PROMPT, answering.ASK_MORE_PROMPT,
])
def test_every_placeholder_is_filled(instructions: str) -> None:
    assert "$" not in instructions


def test_a_word_the_code_no_longer_has_stops_loading() -> None:
    # A field renamed in the schema while the instructions still name the old one.
    with pytest.raises(KeyError):
        fill("근거는 $old_field_name에 넣는다.", schema_words(ConversationExtraction))


def test_schema_words_are_the_reply_fields_and_their_allowed_values() -> None:
    words = schema_words(ConversationExtraction)

    assert words["resolved_promise_ids"] == "resolved_promise_ids"
    # Nested models' fields and Literal values count too.
    assert {"source_utterance_ids", "known_person_id", "promise", "decision_maker", "customer"} <= set(words)
    assert "evidence_utterance_ids" in schema_words(PersonLinks)


def test_instructions_use_the_words_the_records_are_written_with() -> None:
    assert f'영업 담당자("{extraction.SELLER}")' in extraction.SYSTEM_PROMPT
    assert f'"{extraction.OPEN_PROMISES}" 중 끝난 것은' in extraction.SYSTEM_PROMPT
    assert f'"{answering.NEAR}"는 초안의 근거' in answering.ASK_MORE_PROMPT
    assert f'"{answering.CHANGED}"으로 표시된' in answering.ASK_PROMPT
