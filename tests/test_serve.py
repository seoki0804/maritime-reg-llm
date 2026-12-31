import pytest

pytest.importorskip("fastapi")


def test_corpus_for_picks_the_latest_on_or_before():
    from mrl.serve.api import corpus_for

    dates = ["2025-03-01", "2025-12-31", "2026-12-23"]
    assert corpus_for(None, dates) == "2026-12-23"
    assert corpus_for("2026-06-30", dates) == "2025-12-31"
    assert corpus_for("2025-12-31", dates) == "2025-12-31"
    with pytest.raises(ValueError):
        corpus_for("2024-12-31", dates)


def test_ask_validates_the_date():
    from pydantic import ValidationError

    from mrl.serve.api import Ask

    assert Ask(question="선원의 송환 비용은?", date="2026-01-01").date == "2026-01-01"
    with pytest.raises(ValidationError):
        Ask(question="선원의 송환 비용은?", date="2026/01/01")


def test_bench_percentile():
    from mrl.serve.bench import pct

    assert pct([5.0, 1.0, 3.0, 2.0, 4.0], 0.5) == 3.0
    assert pct([1.0, 2.0], 0.95) == 2.0
