import json

from mrl.synth.assemble import assemble, split_of
from mrl.synth.filters import check, check_fresh, evidence_in, numbers_in, parse_items
from mrl.synth.prompts import changed_lines, counts, question_messages, review_messages

TEXT = (
    "「선원법」 제60조(근로시간 및 휴식시간)\n제6장 근로시간 및 승무정원\n"
    "① 선원의 근로시간은 1일 8시간, 1주 40시간으로 한다. 다만, 선박소유자와 선원 간에 "
    "합의하여 1주간 16시간을 한도로 근로시간을 연장할 수 있다."
)
GOOD = {
    "type": "short",
    "question": "선원법상 선원의 1일 근로시간은 몇 시간인가?",
    "choices": None,
    "answer_index": None,
    "answer": "1일 8시간이다. 「선원법」 제60조",
    "evidence": "선원의 근로시간은 1일 8시간, 1주 40시간으로 한다.",
}


def test_parse_items_tolerates_fences():
    raw = "```json\n" + json.dumps({"items": [GOOD]}, ensure_ascii=False) + "\n```"
    assert parse_items(raw) == [GOOD]
    assert parse_items("no json here") is None
    assert parse_items('{"other": 1}') is None


def test_check_accepts_good_item():
    assert check(GOOD, TEXT) is None


def test_check_rejects():
    assert check(dict(GOOD, question="이 조문에 따른 근로시간은?"), TEXT) == "deictic_question"
    assert check(dict(GOOD, question="위 조에서 정한 근로시간은?"), TEXT) == "deictic_question"
    assert check(dict(GOOD, question="선원법상 근로 조건으로 맞는 것은?"), TEXT) is None
    assert check(dict(GOOD, evidence="선원의 근로시간은 1일 10시간이다."), TEXT) == (
        "evidence_not_in_article"
    )
    assert check(dict(GOOD, answer="1일 9시간이다."), TEXT) == "number_not_in_article"
    mcq = dict(GOOD, type="mcq", choices=["8시간", "9시간", "10시간", "12시간"], answer_index=0)
    assert check(mcq, TEXT) is None
    assert check(dict(mcq, answer_index=4), TEXT) == "bad_answer_index"
    assert check(dict(mcq, choices=["8시간", "8시간", "10시간", "12시간"]), TEXT) == "bad_choices"
    assert check(dict(GOOD, type="essay"), TEXT) == "bad_type"
    assert check(dict(mcq, choices=["A", "B", "C", "D"]), TEXT) == "bad_choices"
    asks_number = dict(GOOD, question="선원법 제60조 제1항의 근로시간은?")
    assert check(asks_number, TEXT) == "article_number_in_question"


def test_mcq_numbers_checked_on_the_correct_choice_only():
    mcq = dict(GOOD, type="mcq", answer="정답은 1번이다.", answer_index=1)
    mcq["choices"] = ["7시간", "8시간", "9시간", "10시간"]
    assert check(mcq, TEXT) is None
    assert check(dict(mcq, answer_index=2), TEXT) == "number_not_in_article"


def test_evidence_and_numbers():
    assert evidence_in("선원의 근로시간은  1일 8시간,\n1주 40시간으로 한다", TEXT)
    assert not evidence_in("", TEXT)
    # pieces of the article joined by an ellipsis, each verbatim
    assert evidence_in("① 선원의 근로시간은 1일 8시간 ... 1주간 16시간을 한도로", TEXT)
    assert not evidence_in("① 선원의 근로시간은 1일 8시간 ... 1주간 20시간을 한도로", TEXT)
    assert numbers_in("1주 16시간", TEXT)
    assert not numbers_in("1주 52시간", TEXT)


def test_prompt_counts_scale_with_length():
    assert sum(counts(100).values()) == 2
    assert sum(counts(2000).values()) == 5
    msgs = question_messages({"text": TEXT, "ref": "「선원법」 제60조"})
    assert msgs[0]["role"] == "system" and "「선원법」 제60조" in msgs[1]["content"]


def test_assemble_dedupes_and_splits_by_article():
    chunks = {
        "a:제60조": {
            "text": TEXT,
            "ref": "「선원법」 제60조",
            "article_id": "a:제60조",
            "domain": "seafarers",
        }
    }
    reply = json.dumps({"items": [GOOD, GOOD, dict(GOOD, answer="9시간")]}, ensure_ascii=False)
    splits, drops = assemble(chunks, [{"key": "a:제60조", "reply": reply}], None)
    kept = [it for v in splits.values() for it in v]
    assert len(kept) == 1 and kept[0]["gold"] == ["「선원법」 제60조"]
    assert drops == {"duplicate": 1, "number_not_in_article": 1}
    assert split_of("「선원법」 제60조") in {"train", "dev", "test_unseen"}
    # the review verdict can drop an item that passed the rules
    splits, drops = assemble(chunks, [{"key": "a:제60조", "reply": reply}], {})
    # both copies are reviewed (and fail) before duplicates are removed
    assert drops["teacher_review"] == 2


def test_check_fresh_needs_changed_evidence():
    old = TEXT.replace("1주 40시간", "1주 44시간")
    # evidence that reads the same before and after the amendment
    same = dict(
        GOOD,
        evidence="합의하여 1주간 16시간을 한도로 근로시간을 연장할 수 있다",
        answer="1주간 16시간까지 연장할 수 있다.",
    )
    assert check_fresh(same, TEXT, old) == "evidence_unchanged"
    assert check_fresh(GOOD, TEXT, old) is None
    assert check_fresh(same, TEXT, None) is None
    hint = dict(GOOD, question="개정된 선원법상 선원의 1일 근로시간은 몇 시간인가?")
    assert check_fresh(hint, TEXT, None) == "change_hint_in_question"


def test_changed_lines():
    old = "1. 갑 분야의 자격\n2. 실무수습  3개월 이상"
    new = "1. 갑 분야 또는 을 분야의 자격\n2. 실무수습 3개월 이상\n3. 새 요건"
    assert changed_lines(new, old) == ["1. 갑 분야 또는 을 분야의 자격", "3. 새 요건"]
    assert changed_lines(old, old) == []
    assert changed_lines(new, None) == new.splitlines()


def test_review_shows_choices_for_mcq_only():
    chunk = {"text": TEXT}
    short = review_messages(chunk, GOOD)[1]["content"]
    assert '"type": "short"' in short
    assert "choices" not in short.split("[문제]")[1]
    mcq = dict(GOOD, type="mcq", choices=["8시간", "9시간", "10시간", "12시간"], answer_index=0)
    assert '"answer_index": 0' in review_messages(chunk, mcq)[1]["content"]


def test_decontam_nearest():
    import numpy as np

    from mrl.synth.decontam import item_text, nearest

    assert item_text(" 질문? ", ["가", "나"]) == "질문?\n가\n나"
    assert item_text("질문?", None) == "질문?"
    a = np.array([[1.0, 0.0], [0.6, 0.8]], dtype=np.float32)
    b = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    assert np.allclose(nearest(a, b, block=1), [1.0, 0.8])


def test_judge_messages_and_verdicts():
    from mrl.judge import kappa, messages, parse_verdict

    item = {"question": "기간은?", "answer": "30일", "evidence": "30일 이내에 신고한다."}
    m = messages(item, "  30일입니다.\n")
    assert m[0]["role"] == "system" and m[1]["content"].endswith("[응시자 답]\n30일입니다.")
    assert parse_verdict('{"correct": true, "reason": "같다"}') is True
    assert parse_verdict('앞말 {"correct": false, "reason": "다르다"') is False
    assert parse_verdict('{"correct": "yes"}') is None
    assert kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0


def test_human_marks(tmp_path):
    import csv

    from mrl.judge import REVIEW_COLUMNS, human_marks

    sheet = tmp_path / "review.csv"
    keys = ["fresh|run|a:제1조|1", "test_seen|agent|b", "test_unseen|run|c"]
    sheet.with_suffix(".keys.json").write_text(json.dumps(keys), encoding="utf-8")
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(REVIEW_COLUMNS)
        for no, mark in enumerate(["o", " X ", ""], 1):
            w.writerow([no, "", "", "", "", "", mark, ""])
    assert human_marks(sheet) == {keys[0]: True, keys[1]: False}
