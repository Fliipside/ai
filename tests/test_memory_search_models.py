# [테스트] 검색 모델(임베딩·재정렬) 불러오기
# 실제 모델 없이 가짜로 바꿔서 입력 길이 제한, 동시에 와도 한 번만 불러오기, 서버 시작 때 미리 불러오기를 확인합니다.

import sys
import threading
import time
import types

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.providers.rerank import cross_encoder
from app.providers.text_embedding import sentence_transformers as st


@pytest.fixture
def fake_models(monkeypatch):
    """sentence_transformers replaced by slow fakes that count how often each model is built."""
    built: list[tuple[str, dict]] = []

    class FakeEmbedder:
        def __init__(self, model):
            time.sleep(0.1)  # loading takes a while, so requests can overlap it
            built.append((model, {}))
            self.max_seq_length = 8192

    class FakeCrossEncoder:
        def __init__(self, model, **options):
            time.sleep(0.1)
            built.append((model, options))

    module = types.SimpleNamespace(SentenceTransformer=FakeEmbedder, CrossEncoder=FakeCrossEncoder)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    st._load_model.cache_clear()
    cross_encoder._load_model.cache_clear()
    yield built
    st._load_model.cache_clear()
    cross_encoder._load_model.cache_clear()


def test_long_inputs_are_cut_to_the_token_cap(fake_models) -> None:
    # One very long utterance took minutes to embed, and 50 long rerank candidates asked for 47 GiB.
    assert st.load_model("e").max_seq_length == st.MAX_TOKENS
    cross_encoder.load_model("r")
    assert fake_models[-1] == ("r", {"max_length": cross_encoder.MAX_TOKENS})


@pytest.mark.parametrize("load", [st.load_model, cross_encoder.load_model])
def test_requests_arriving_together_load_the_model_once(fake_models, load) -> None:
    threads = [threading.Thread(target=load, args=("m",)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(fake_models) == 1


def test_search_models_load_at_startup_when_asked(fake_models) -> None:
    settings = Settings(memory_preload_models=True, text_embedding_model="e", rerank_model="r")

    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 200
        for _ in range(50):
            if len(fake_models) == 2:
                break
            time.sleep(0.05)

    assert [m for m, _ in fake_models] == ["e", "r"]


def test_search_models_are_not_loaded_at_startup_by_default(fake_models) -> None:
    with TestClient(create_app(Settings())):
        pass

    assert fake_models == []
