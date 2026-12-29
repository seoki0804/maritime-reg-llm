from mrl.agent.graph import verify

REF = "「선원법」 제2조"
ARTICLE = {
    REF: "「선원법」 제2조(정의) 선원이란 선박에서 근로를 제공하기 위하여 고용된 사람을 말한다."
}
REF_OF = {"c1": REF, "c2": "「선원법」 제3조"}


def answer(ref: str, quote: str) -> str:
    return f'선원\n\n근거: {ref}\n"{quote}"'


def test_verify_accepts_a_grounded_answer():
    out = answer(REF, "선원이란 선박에서 근로를 제공하기 위하여 고용된 사람을 말한다.")
    assert verify(out, ["c1"], REF_OF, ARTICLE) == "ok"


def test_verify_reasons():
    quote = "선원이란 선박에서 근로를 제공하기 위하여 고용된 사람을 말한다."
    assert verify("선원", ["c1"], REF_OF, ARTICLE) == "no_citation"
    assert verify(answer("「선원법」 제99조", quote), ["c1"], REF_OF, ARTICLE) == "unknown_article"
    assert verify(answer(REF, quote), ["c2"], REF_OF, ARTICLE) == "not_retrieved"
    assert verify(
        answer(REF, "선장은 선박의 지휘를 맡는다고 정한다."), ["c1"], REF_OF, ARTICLE
    ) == ("bad_quote")
