import pytest

from mrl.exams.parse import WRAP, SpacingStats, _join, parse_answer_text, resolve_wraps, split_marks

ANSWERS = """<1급항해사(상선) 답안>
◎ 2025년 제1회 정기시험
1 2 3 4
법규 나 나 아 가
◎ 2025년 제2회 정기시험
1 2 3 4
법규 사 아 나 사
<5급항해사(국내한정 상선) 답안>
◎ 2025년 제1회 정기시험
1 2
법규 가 아
"""


def test_parse_answer_text():
    out = parse_answer_text(ANSWERS)
    assert out[("1급항해사(상선)", 1, "법규")] == [1, 1, 3, 0]
    assert out[("1급항해사(상선)", 2, "법규")] == [2, 3, 1, 2]
    assert out[("5급항해사(국내한정상선)", 1, "법규")] == [0, 3]


def test_split_marks_two_choices_on_one_line():
    assert split_marks("㉮ 첫째 보기 ㉯ 둘째 보기") == [
        (0, "첫째 보기"),
        (1, "둘째 보기"),
    ]
    assert split_marks("이어지는 본문") == [(None, "이어지는 본문")]
    assert split_marks("본문 끝 ㉴ 셋째") == [(None, "본문 끝"), (2, "셋째")]


def test_join_marks_hangul_wraps_only():
    assert _join("형상", "물") == "형상" + WRAP + "물"
    assert _join("500", "톤") == "500 톤"
    assert _join("", "첫 줄") == "첫 줄"


def test_resolve_wraps_uses_corpus_then_kiwi():
    kiwi = pytest.importorskip("kiwipiepy").Kiwi()  # ml group only; CI skips this test
    stats = SpacingStats(["예인선이 예인선을 끌고 예인선은", "옳지 않은 것 옳지 않은 것 옳지 않은"])
    assert resolve_wraps("예인" + WRAP + "선이", kiwi, stats) == "예인선이"
    assert resolve_wraps("옳지" + WRAP + "않은", kiwi, stats) == "옳지 않은"
    # no corpus counts: Kiwi decides
    assert resolve_wraps("지급하" + WRAP + "여야 한다", kiwi, None) == "지급하여야 한다"


def _row(qid, session, stem, figure=False, subject="법규"):
    return {
        "id": qid,
        "date": "2025-03-01",
        "session": session,
        "subject": subject,
        "stem": stem,
        "choices": ["가", "나", "사", "아"],
        "answer_index": 1,
        "has_figure": figure,
        "seen_in": [{"session": session, "grade": "1급항해사(상선)", "number": 1}],
    }


def test_make_sets_splits_by_session_and_drops_figures():
    from mrl.exams.sets import category, make_sets

    rows = [
        _row("a", 1, "국제 해상 충돌 방지 규칙상 등화는?"),
        _row("b", 3, "선원법상 근로시간은?"),
        _row("c", 2, "다음 그림의 형상물은?", figure=True),
        _row("d", 4, "기관의 출력은?", subject="기관1"),
    ]
    sets = make_sets(rows)
    assert [it["id"] for it in sets["dev"]] == ["a"]
    assert [it["id"] for it in sets["test"]] == ["b"]
    assert sets["dev"][0]["category"] == "colreg"
    assert category("선원법상 근로시간은?") == "korean_law"


def test_prompt_puts_articles_before_the_question():
    from mrl.exams.evaluate import prompt

    item = {
        "question": "선원법상 1일 근로시간은?",
        "choices": ["6시간", "8시간", "9시간", "10시간"],
    }
    text = prompt(item, ["「선원법」 제60조(근로시간)\n1일 8시간"])
    assert text.index("[참고 조문]") < text.index("[문제]")
    assert "B. 8시간" in text
    assert "[참고 조문]" not in prompt(item, [])


def test_calibration_removes_a_letter_preference():
    from mrl.exams.evaluate import accuracy, calibrate

    # the model always prefers A by a margin, but the second choice tracks the answer
    logprobs = [[-0.1, -2.0, -3.0, -3.0], [-0.1, -3.0, -2.0, -3.0], [-0.1, -3.0, -3.0, -2.0]]
    items = [{"answer_index": i, "category": "korean_law", "session": 1} for i in (1, 2, 3)]
    raw = [max(range(4), key=lp.__getitem__) for lp in logprobs]
    assert accuracy(items, raw)["all"] == 0
    assert calibrate(logprobs) == [1, 2, 3]
    assert accuracy(items, calibrate(logprobs)) == {"all": 1.0, "korean_law": 1.0, "session_1": 1.0}


def test_mcnemar_exact():
    from mrl.exams.compare import mcnemar

    assert mcnemar(0, 0) == 1.0
    assert mcnemar(5, 5) == 1.0
    # 10 discordant questions all one way: 2 * 0.5**10
    assert abs(mcnemar(10, 0) - 2 / 1024) < 1e-12


def test_chunked_prefill_matches_full():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from mrl.exams.evaluate import last_logits

    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
    )  # fmt: skip
    model = transformers.LlamaForCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (1, 50))
    with torch.no_grad():
        full = last_logits(model, ids)
        chunked = last_logits(model, ids, chunk=16)
    assert torch.allclose(full, chunked, atol=1e-4)
