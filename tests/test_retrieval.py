import pytest

from mrl.retrieval.chunks import clean, header, make_chunks, split_paragraphs
from mrl.retrieval.fuse import recall_at, reciprocal_rank, rrf, score, to_articles

ROW = {
    "id": "abc:제94조",
    "ref": "「해양환경관리법 시행령」 제94조",
    "domain": "environment",
    "law": "해양환경관리법 시행령",
    "kind": "시행령",
    "number": "제94조",
    "title": "권한의 위임",
    "chapter": "제10장 보칙 <개정 2009.2.6>",
    "section": "",
}


def test_clean_drops_notes_images_and_bold():
    text = (
        "**①** 삭제 <2014.11.19>\n**②** 장관은 권한을 위임한다. <개정 2008.2.29, 2013.3.23>\n"
        '<img src="x.png">그림</img>끝'
    )
    assert clean(text) == "① 삭제\n② 장관은 권한을 위임한다.\n끝"


def test_header_cleans_chapter():
    assert header(ROW) == "「해양환경관리법 시행령」 제94조(권한의 위임)\n제10장 보칙"


def test_split_paragraphs_groups_up_to_limit():
    text = "본문 머리\n① " + "가" * 10 + "\n② " + "나" * 10 + "\n③ " + "다" * 30
    pieces = split_paragraphs(text, max_chars=30)
    assert pieces[0].startswith("본문 머리\n①")
    assert pieces[1].startswith("②")
    # a single paragraph longer than the limit stays whole
    assert pieces[-1] == "③ " + "다" * 30


def test_make_chunks_ids_and_headers():
    short = dict(ROW, id="a:제1조", text="짧은 조문")
    long = dict(ROW, text="① " + "가" * 20 + "\n② " + "나" * 20)
    chunks = make_chunks([short, long], max_chars=30)
    assert [c["id"] for c in chunks] == ["a:제1조", "abc:제94조#0", "abc:제94조#1"]
    assert all(c["text"].startswith("「해양환경관리법 시행령」") for c in chunks)
    assert {c["article_id"] for c in chunks} == {"a:제1조", "abc:제94조"}


def test_to_articles_keeps_best_chunk():
    article_of = {"a#0": "a", "a#1": "a", "b": "b"}
    hits = [("a#1", 3.0), ("b", 2.0), ("a#0", 1.0)]
    assert to_articles(hits, article_of) == [("a", 3.0), ("b", 2.0)]


def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"], ["b", "c"]], k=60)
    assert [x for x, _ in fused][:2] == ["b", "a"]
    assert rrf([["a", "b"]], top=1) == [("a", 1 / 61)]


def test_metrics():
    assert recall_at(["x", "a", "b"], {"a", "b"}, 1) == 0.0
    assert recall_at(["x", "a", "b"], {"a", "b"}, 3) == 1.0
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    out = score({"q1": ["a"], "q2": ["x", "b"]}, {"q1": {"a"}, "q2": {"b"}}, ks=(1,))
    assert out == {"recall@1": 0.5, "mrr": 0.75, "queries": 2}
    with pytest.raises(ValueError):
        recall_at(["a"], set(), 1)
