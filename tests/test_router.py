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
