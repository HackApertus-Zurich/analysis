import pytest

from common import llm
from common.data import as_str, docket_from_filename
from common.paths import CACHE_DIR, DATASET, JUDGEMENTS, OUTPUTS, ROOT


def test_paths_point_into_the_repo():
    assert DATASET.exists() and JUDGEMENTS.is_dir() and OUTPUTS.parent == ROOT and CACHE_DIR == ROOT / ".cache" / "llm"


def test_cache_key_is_stable():
    # changing this key re-spends the gateway budget for every cached call
    assert llm.cache_key("m", [{"role": "user", "content": "x"}], 800) == "cecea2d732e03084e6137e6c2d92252391cc151ce63815fd6b38438714e63ab1"


def test_helpers():
    assert as_str(None) == "" and as_str(float("nan")) == "" and as_str("a") == "a"
    assert docket_from_filename("Export_8C_176_2025 3.html") == "8C_176/2025"


def test_make_client_env_overrides(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_NAME", "other-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1/")
    c = llm.make_client()
    assert (c.api_key, c.model, c.base_url) == ("k", "other-model", "https://example.test/v1")
    monkeypatch.delenv("LLM_API_KEY")
    monkeypatch.setattr(llm, "load_api_key", lambda: None)
    with pytest.raises(SystemExit):
        llm.make_client()


def test_cache_only_client_hits_the_cache_without_a_key_and_fails_fast_on_a_miss(tmp_path):
    msgs = [{"role": "user", "content": "x"}]
    seeded = llm.LLMClient(api_key="k", cache_dir=tmp_path, transport=lambda p: (200, {}, {"choices": [{"message": {"content": "cached"}}]}))
    assert seeded.complete(msgs, 10) == "cached"
    c = llm.make_client(cache_only=True, cache_dir=tmp_path)
    assert c.complete(msgs, 10) == "cached" and c.stats["calls"] == 0
    with pytest.raises(RuntimeError, match="cache miss"):
        c.complete([{"role": "user", "content": "other"}], 10)
