from mrl.train.data import raft_context
from mrl.train.format import answer_text, example, shuffle_choices, source_chunk
from mrl.train.sft import fit

MCQ = {
    "id": "law:제3조|1",
    "type": "mcq",
    "question": "옳은 것은?",
    "choices": ["가", "나", "다", "라"],
    "answer_index": 1,
    "answer": "나",
    "evidence": "",
    "gold": ["「법」 제3조"],
}
SHORT = {**MCQ, "id": "law:제3조|0", "type": "short", "choices": None, "answer_index": None,
         "answer": "30일", "evidence": "30일 이내에 신고하여야 한다."}  # fmt: skip


def test_shuffle_keeps_the_answer():
    out = shuffle_choices(MCQ, seed=0)
    assert sorted(out["choices"]) == sorted(MCQ["choices"])
    assert out["choices"][out["answer_index"]] == "나"
    assert shuffle_choices(MCQ, seed=0) == out
    assert shuffle_choices(SHORT) is SHORT


def test_answers():
    assert answer_text(MCQ) == "B"
    text = answer_text(SHORT)
    assert text.startswith("30일") and "근거: 「법」 제3조" in text and '"30일 이내에' in text
    ex = example(SHORT, ["조문 하나"])
    assert "[참고 조문]\n조문 하나" in ex["prompt"][0]["content"]
    assert "[참고 조문]" not in example(SHORT, [])["prompt"][0]["content"]
    assert source_chunk(SHORT) == "law:제3조"


def test_raft_context():
    article_of = {"law:제3조": "law:제3조", "law:제3조#1": "law:제3조"}
    article_of |= {f"x{i}": f"x{i}" for i in range(10)}
    missed = [f"x{i}" for i in range(10)]
    with_gold = ["x0", "law:제3조", "x1", "x2", "x3", "x4"]
    for seed in range(20):
        ctx, has = raft_context(SHORT, missed, article_of, k=5, p=1.0, seed=seed)
        assert has and len(ctx) == 5 and "law:제3조" in ctx
        ctx, has = raft_context(SHORT, with_gold, article_of, k=5, p=1.0, seed=seed)
        assert has and ctx == with_gold[:5]
        ctx, has = raft_context(SHORT, ["law:제3조#1", *missed], article_of, 5, 0.0, seed)
        assert not has and ctx == missed[:5]


def test_fit_drops_low_ranked_articles_but_keeps_the_source():
    def n_tokens(ex):
        return len(ex["prompt"][0]["content"])

    articles = ["a" * 100, "b" * 100, "c" * 100]
    limit = n_tokens(example(SHORT, ["a" * 100, "c" * 100]))
    ex, dropped = fit(SHORT, articles, keep=2, n_tokens=n_tokens, max_length=limit)
    content = ex["prompt"][0]["content"]
    assert dropped == 1 and "c" * 100 in content and "b" * 100 not in content
    ex, dropped = fit(SHORT, articles, keep=-1, n_tokens=n_tokens, max_length=10)
    assert dropped == 3 and "[참고 조문]" not in ex["prompt"][0]["content"]


def test_score_open():
    from mrl.train.evaluate import cited, first_part, score_open, token_f1

    out = '30 일\n\n근거: 「법」 제3조, 「법  시행령」 제12조 의 2\n"30일 이내에 신고하여야 한다."'
    assert first_part(out) == "30 일"
    assert cited(out) == {"「법」 제3조", "「법 시행령」 제12조의2"}
    article = "「법」 제3조(신고) 선장은 30일 이내에 신고하여야 한다."
    s = score_open(SHORT, out, article, tokenize=lambda x: x.split())
    assert s == {"answer_hit": 1, "answer_any": 1, "answer_f1": 0.0, "citation": 1, "quote": 1}
    wrong = score_open(SHORT, "60일\n\n근거: 「법」 제4조", article, tokenize=str.split)
    assert wrong["answer_hit"] == 0 and wrong["citation"] == 0 and wrong["quote"] == 0
    late = score_open(SHORT, "설명...\n\n답: 30일", article, tokenize=str.split)
    assert late["answer_hit"] == 0 and late["answer_any"] == 1
    assert token_f1(["a", "b"], ["a", "c"]) == 0.5


def test_score_open_old_answer():
    from mrl.train.evaluate import score_open

    item = {**SHORT, "old_answer": "60일"}
    article = "「법」 제3조(신고) 선장은 30일 이내에 신고하여야 한다."
    stale = score_open(item, "60일\n\n근거: 「법」 제3조", article, tokenize=str.split)
    assert stale["old_hit"] == 1 and stale["answer_hit"] == 0
    assert "old_hit" not in score_open(SHORT, "30일", article, tokenize=str.split)
