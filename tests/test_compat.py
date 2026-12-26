import pytest


def test_gqa_kept_off_without_flash(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.integrations import sdpa_attention

    from mrl.compat import avoid_math_sdpa_for_gqa

    original = sdpa_attention.use_gqa_in_sdpa
    monkeypatch.setattr(sdpa_attention, "use_gqa_in_sdpa", original)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: False)
    assert avoid_math_sdpa_for_gqa()
    key = torch.zeros(1, 2, 4, 8)
    assert original(None, key, key)
    assert not sdpa_attention.use_gqa_in_sdpa(None, key, key)
    mask = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    assert sdpa_attention.use_gqa_in_sdpa(mask, key, key) == original(mask, key, key)
    assert avoid_math_sdpa_for_gqa()  # applying twice keeps one wrapper
    assert sdpa_attention.use_gqa_in_sdpa.__closure__[0].cell_contents is original


def test_no_change_with_flash(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.integrations import sdpa_attention

    from mrl.compat import avoid_math_sdpa_for_gqa

    monkeypatch.setattr(sdpa_attention, "use_gqa_in_sdpa", sdpa_attention.use_gqa_in_sdpa)
    before = sdpa_attention.use_gqa_in_sdpa
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: True)
    assert not avoid_math_sdpa_for_gqa()
    assert sdpa_attention.use_gqa_in_sdpa is before
