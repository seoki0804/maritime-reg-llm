from mrl.router.labels import exam_domain, vote


def test_exam_domain():
    assert exam_domain({"category": "colreg", "question": "무엇인가?"}) == "navigation"
    assert exam_domain({"category": "korean_law", "question": "선박안전법상 옳은 것은?"}) == (
        "ship_safety"
    )
    q = "선박의 입항 및 출항 등에 관한 법률 시행규칙에 따른 것은?"
    assert exam_domain({"category": "korean_law", "question": q}) == "navigation"
    two = "선원법과 해양환경관리법에 모두 해당하는 것은?"
    assert exam_domain({"category": "korean_law", "question": two}) is None
    assert exam_domain({"category": "korean_law", "question": "옳은 것은?"}) is None


def test_vote_breaks_ties_by_rank():
    domain_of = {"a": "navigation", "b": "seafarers", "c": "seafarers", "d": "navigation"}
    assert vote(["a", "b", "c"], domain_of) == "seafarers"
    assert vote(["a", "b", "d"], domain_of) == "navigation"
    assert vote(["b", "a", "d", "c"], domain_of, k=2) == "seafarers"


def test_mask_laws():
    from mrl.router.data import mask_laws

    assert mask_laws("「선원법 시행령」에 따른 것은?") == "관련 법령에 따른 것은?"
    assert mask_laws("선원법상 옳은 것은?") == "관련 법상 옳은 것은?"
    assert mask_laws("「해사안전법」에서 위임된 사항") == "관련 법령에서 위임된 사항"
    assert mask_laws("국제해상충돌방지규칙상 정의는?") == "관련 규칙상 정의는?"
    assert mask_laws("「계약서」를 낸다") == "「계약서」를 낸다"


def test_router_prompt_lists_every_domain():
    from mrl.router.labels import router_prompt

    text = router_prompt("질문")
    for line in ("A. 항법:", "B. 선박안전:", "C. 해양환경:", "D. 선원:", "E. 해운항만:", "F. "):
        assert line in text
    assert "국제해상충돌방지규칙" in text and text.endswith("[질문]\n질문")


def test_oos_scores():
    import pytest

    pytest.importorskip("sklearn")
    from mrl.router.compare import oos_scores

    row = oos_scores([0.9, 0.8, 0.7, 0.6], [0.1, 0.65, 0.95], keep=0.75)
    assert row["auroc"] == round(7 / 12, 4)
    assert row["oos_rejected"] == round(2 / 3, 4)
