# [기능 처리] 지시문 파일 읽기
# 지시문에는 코드가 정하는 말(응답 칸 이름, 고르는 값, 짧은 id 모양, 기록에 붙는 제목·표시)을 직접
# 적지 않고 $이름 자리만 둡니다. 값은 그 말을 정하는 코드에서 채웁니다. 채울 값이 없는 자리가 있으면
# 서버가 시작할 때 오류가 나므로, 코드에서 이름을 바꿨는데 지시문만 옛 이름으로 남는 일이 없습니다.

from pathlib import Path
from string import Template

from pydantic import BaseModel

PROMPTS = Path(__file__).parent / "prompts"


def schema_words(*schemas: type[BaseModel]) -> dict[str, str]:
    """Field names and allowed values of the reply schemas, nested models included; each fills the
    placeholder of the same name ($fact_ids -> fact_ids, $promise -> promise)."""
    words: dict[str, str] = {}

    def walk(node: object) -> None:
        if isinstance(node, dict):
            words.update({name: name for name in node.get("properties", {})})
            words.update({value: value for value in node.get("enum", []) if isinstance(value, str)})
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for schema in schemas:
        walk(schema.model_json_schema())
    return words


def fill(text: str, words: dict[str, str]) -> str:
    """`text` with every $placeholder filled from `words`; one with no value raises KeyError."""
    return Template(text).substitute(words)


def load_prompt(name: str, words: dict[str, str]) -> str:
    return fill((PROMPTS / name).read_text(encoding="utf-8").strip(), words)
