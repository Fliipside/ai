"""Answer the gold questions of fixtures/sales the way /ask does, then grade each answer with the LLM.

Uses the memory memory_eval.py built (data/memory/<model>/S00x.json), so run that first. For each
question (paraphrases skipped), only the conversations the asking user may see are kept, and the
top 3 passages come from the same search as backend (vector top 10 -> rerank). The LLM then grades
the answer against the gold answer:

    correct     all key points of the gold answer, nothing against it
    partial     some key points missing or partly off
    wrong       key point wrong (an old value given as the current one, the wrong person, ...)
    not_found   said the records do not have it, though the gold answer does
    evidence    cited facts or passages include a gold utterance (semantic questions)
    advice      the answer gave advice, which /ask must not do

LLM replies are cached under data/memory/ask/, so reruns cost nothing.

Usage:
    python scripts/memory_eval.py                       # build the memory first (needs LLM_API_KEY)
    python scripts/ask_eval.py                          # every scenario
    python scripts/ask_eval.py fixtures/sales/s005_*.json
"""

import argparse
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.features.memory.answering import answer_question  # noqa: E402
from app.features.memory.relations import visible_part  # noqa: E402
from app.features.memory.service import MemoryService  # noqa: E402
from app.providers.llm.gateway import GatewayLLM  # noqa: E402
from app.providers.rerank import create_reranker  # noqa: E402
from app.providers.text_embedding import create_text_embedder  # noqa: E402
from app.schemas.memory import AskPassage, ChunkRequest, CompanyMemory  # noqa: E402
from scripts.memory_eval import FIXTURES, ROOT, CachedLLM, usage_report, visible_conversations  # noqa: E402

JUDGE_PROMPT = """너는 영업 기록 질문 답변을 채점한다. 질문, 정답(사람이 원문을 보고 쓴 것), 시스템 답이 주어진다.
- correct: 정답의 핵심 내용을 모두 담고, 정답과 어긋나는 내용이 없다. 정답에 없는 추가 내용은 원문에 있을 법하면 괜찮다.
- partial: 핵심 일부만 담았거나 일부가 부정확하다.
- wrong: 핵심이 틀렸거나 정답과 어긋난다(바뀌기 전 값을 지금 값으로 말함, 다른 사람 말로 바꿈 등).
- not_found: 기록에 없다고 답했다(정답은 있음).
reason을 먼저 한 문장으로 쓰고 verdict를 정한다. 추천·조언이 섞였으면 advice를 true로 한다."""
PASSAGES = 3


class Verdict(BaseModel):
    reason: str
    verdict: Literal["correct", "partial", "wrong", "not_found"]
    advice: bool


def scenario_chunks(search: MemoryService, scenario: dict) -> list[tuple[str, str, object]]:
    """(passage id, conversation id, chunk) for every conversation, as backend would have stored them."""
    chunks = []
    for i in scenario["interactions"]:
        result = search.chunk(ChunkRequest.model_validate({"utterances": i["utterances"], "context": {
            "company": scenario["company"]["name"], "kind": i["kind"], "occurred_at": i["occurred_at"],
            "title": i["title"]}}))
        chunks += [(f"{i['id']}#{n}", i["id"], c) for n, c in enumerate(result.chunks)]
    return chunks


def top_passages(search: MemoryService, question: str, chunks: list) -> list:
    query = search.embed_query(question).vector
    pool = sorted(chunks, key=lambda c: -sum(a * b for a, b in zip(query, c[2].vector)))[:10]
    scores = search.reranker.score(question, [c[2].embed_text for c in pool])
    return [c for c, _ in sorted(zip(pool, scores), key=lambda pair: -pair[1])[:PASSAGES]]


def evaluate(llm, search: MemoryService, scenario: dict, memory: CompanyMemory) -> list[dict]:
    chunks = scenario_chunks(search, scenario)
    results = []
    for q in scenario["gold_queries"]:
        if q.get("paraphrase_of"):
            continue
        shown = visible_conversations(scenario, q["viewer_user_id"])
        visible = visible_part(memory.model_copy(update={
            "conversations": [c for c in memory.conversations if c.id in shown]}))
        found = top_passages(search, q["question"], [c for c in chunks if c[1] in shown])
        passages = [AskPassage(id=pid, text=c.embed_text) for pid, _, c in found]
        reply = answer_question(llm, visible, q["question"], passages, date.fromisoformat(q["as_of"]))
        verdict = llm.generate(JUDGE_PROMPT, f"질문: {q['question']}\n정답: {q['answer']}\n시스템 답: {reply.answer}",
                               Verdict)

        cited = {u for f in visible.facts if f.id in reply.fact_ids for u in f.source_utterance_ids}
        cited |= {u for pid, _, c in found if pid in reply.passage_ids for u in c.utterance_ids}
        gold = set(q.get("relevant_utterance_ids", []))
        results.append({
            "id": q["id"], "kind": q["kind"], "question": q["question"], "gold": q["answer"],
            "answer": reply.answer, "answerable": reply.answerable, "verdict": verdict.verdict,
            "advice": verdict.advice, "reason": verdict.reason, "evidence": bool(gold & cited) if gold else None,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fixtures", nargs="*", type=Path, help="scenario JSON files (default: all)")
    parser.add_argument("--memory", type=Path, default=ROOT / "data" / "memory" / "claude-sonnet-5-5-low",
                        help="folder of the memory JSONs memory_eval.py wrote")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "memory" / "ask")
    args = parser.parse_args()

    settings = get_settings()
    gateway = GatewayLLM(settings.llm_api_key.get_secret_value(), settings.llm_model, settings.llm_base_url,
                         settings.llm_reasoning_effort)
    llm = CachedLLM(gateway, args.out / "cache")
    search = MemoryService(create_text_embedder(settings), create_reranker(settings))

    results = []
    for path in args.fixtures or sorted(FIXTURES.glob("*.json")):
        scenario = json.loads(path.read_text(encoding="utf-8"))
        memory_file = args.memory / f"{scenario['scenario_id']}.json"
        if not memory_file.exists():
            print(f"{scenario['scenario_id']}: 기억 없음 ({memory_file}), memory_eval.py를 먼저 실행하세요")
            continue
        memory = CompanyMemory.model_validate_json(memory_file.read_text(encoding="utf-8"))
        found = evaluate(llm, search, scenario, memory)
        counts = Counter(r["verdict"] for r in found)
        print(f"{scenario['scenario_id']}: 질문 {len(found)}개, 맞음 {counts['correct']}, 일부 {counts['partial']}")
        results += found

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    if not results:
        return
    counts, n = Counter(r["verdict"] for r in results), len(results)
    evidence = [r["evidence"] for r in results if r["evidence"] is not None]
    print(f"\n질문 {n}개: 맞음 {counts['correct']} ({counts['correct'] / n:.1%}), 일부 {counts['partial']}, "
          f"틀림 {counts['wrong']}, 기록 없다고 함 {counts['not_found']}")
    print(f"근거에 정답 발화 포함 {sum(evidence)}/{len(evidence)}, 조언 섞임 {sum(r['advice'] for r in results)}")
    for r in results:
        if r["verdict"] != "correct":
            print(f"  {r['verdict']:9} {r['id']} {r['question']} → {r['reason']}")
    print(f"\n새로 호출 {llm.calls}건  {usage_report(settings.llm_model, llm.llm.usage)}")
    print(f"결과: {args.out / 'results.json'}")


if __name__ == "__main__":
    main()
