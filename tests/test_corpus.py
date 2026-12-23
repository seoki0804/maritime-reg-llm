from mrl.corpus.fetch import folder_name
from mrl.corpus.parse import parse_articles, read_front_matter, split_supplement
from mrl.corpus.versions import has_partial_start, in_force, overlaps

DOC = """---
제목: 해상교통안전법
법령MST: 291463
공포일자: 2026-10-27
시행일자: 2027-04-28
---

# 해상교통안전법

## 제1장 총칙

##### 제1조 (목적)

이 법은 선박의 안전운항을 위한 사항을 규정한다.

##### 제2조 (정의)

이 법에서 사용하는 용어의 뜻은 다음과 같다.

  1\\. "선박"이란 「해사안전기본법」 제3조제2호에 따른 선박을 말한다.

## 제5장 선박의 항법 등

### 제1절 모든 시계상태에서의 항법

##### 제70조 (경계)

선박은 항상 적절한 경계를 하여야 한다.

##### 제70조의2 삭제 <2026.10.27>

## 부칙

부칙 <제19573호,2023.7.25>

제1조(시행일) 이 법은 공포 후 6개월이 경과한 날부터 시행한다. 다만, 제101조제3항은 1년 후 시행한다.

부칙 <제22134호,2026.10.27>

제1조(시행일) 이 법은 공포 후 6개월이 경과한 날부터 시행한다.
"""


def test_front_matter_dates_are_strings():
    m = read_front_matter(DOC)
    assert m["제목"] == "해상교통안전법"
    assert m["공포일자"] == "2026-10-27" and m["시행일자"] == "2027-04-28"


def test_articles_carry_chapter_section_and_clean_text():
    arts = {a.number: a for a in parse_articles(DOC)}
    assert list(arts) == ["제1조", "제2조", "제70조", "제70조의2"]
    a = arts["제70조"]
    assert a.title == "경계"
    assert a.chapter == "제5장 선박의 항법 등"
    assert a.section == "제1절 모든 시계상태에서의 항법"
    assert a.ref == "「해상교통안전법」 제70조"
    assert arts["제1조"].section == ""
    assert '1. "선박"이란' in arts["제2조"].text  # markdown escape removed
    assert arts["제70조의2"].deleted and not a.deleted


def test_supplement_is_kept_apart():
    main, supp = split_supplement(DOC)
    assert "부칙" not in main and supp.startswith("\n부칙 <제19573호")
    assert "공포 후 6개월" not in " ".join(a.text for a in parse_articles(DOC))


def test_partial_start_reads_only_the_newest_supplement():
    _, supp = split_supplement(DOC)
    assert not has_partial_start(supp)  # the 다만 clause is in the older 부칙
    assert has_partial_start(supp.split("부칙 <제22134호")[0])


V = [
    {"promulgated": "2023-07-25", "effective": "2024-01-26"},
    {"promulgated": "2023-09-14", "effective": "2024-09-15"},
    {"promulgated": "2026-10-27", "effective": "2027-04-28"},
]


def test_in_force_picks_latest_promulgated_already_effective():
    assert in_force(V, "2023-12-31") is None
    assert in_force(V, "2024-01-26") is V[0]
    assert in_force(V, "2025-12-31") is V[1]
    assert in_force(V, "2026-12-23") is V[1]  # newest amendment not in force yet
    assert in_force(V, "2027-04-28") is V[2]


def test_overlaps_flag_out_of_order_entry_into_force():
    assert overlaps(V) == []
    w = V + [{"promulgated": "2024-03-01", "effective": "2024-06-01"}]
    assert overlaps(w) == [(V[1], w[3])]


def test_folder_name_drops_spaces():
    assert folder_name("선박의 입항 및 출항 등에 관한 법률") == "선박의입항및출항등에관한법률"
