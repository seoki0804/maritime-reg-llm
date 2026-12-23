"""Prompts for the teacher model: question writing per chunk, then a second-pass review."""

SYSTEM = (
    "너는 한국 해기사 시험과 해사 법규 교육의 출제위원이다. "
    "주어진 조문 하나만 근거로 문제를 만들고, 조문에 없는 내용은 쓰지 않는다. "
    "출력은 JSON 하나뿐이다."
)

QUESTION_RULES = """\
이 조문만 근거로 문제 {n}개를 만들어라. 유형별 개수: 단답형(short) {short}개, 상황형(scenario) {scenario}개, 4지선다형(mcq) {mcq}개.

규칙
- 질문은 조문을 보지 않은 사람이 읽어도 뜻이 통해야 한다. "이 조문", "위 규정", "본 조" 같은 말을 쓰지 말고 법령 이름이나 상황을 직접 적는다.
- 질문에 조, 항, 호 번호를 쓰지 않는다. 조 번호만 묻는 문제도 내지 않는다. 사용자는 조 번호를 모른다.
- 상황형은 선박 운항, 선원 관리, 항만과 해운 업무에서 실제로 생길 법한 상황으로 시작한다.
- 4지선다형은 보기 4개 가운데 정답이 1개다. 보기마다 내용을 문장이나 구로 쓴다. 오답은 조문의 숫자, 기간, 주체, 조건을 바꿔 그럴듯하게 만든다.
- answer는 조문 내용으로만 쓰고 끝에 근거를 {ref} 꼴로 붙인다.
- evidence에는 답의 근거가 되는 조문 문장을 고치지 말고 그대로 옮긴다.
- 조문이 목적, 다른 법과의 관계처럼 물을 것이 적으면 개수를 줄여도 된다.

출력 형식
{{"items": [{{"type": "short|scenario|mcq", "question": "...", "choices": ["...", "...", "...", "..."] 또는 null, "answer_index": 0~3 또는 null, "answer": "...", "evidence": "..."}}]}}"""

REVIEW_RULES = """\
아래 문제를 조문과 대조해 검토하라.
- 조문만 보고 정답을 하나로 정할 수 있는가
- 답과 보기의 숫자, 기간, 주체가 조문과 맞는가
- 질문이 조문을 보지 않고도 뜻이 통하는가

출력 형식: {{"ok": true 또는 false, "reason": "한 문장"}}

[문제]
{item}"""


FRESH_RULES = """\
위는 같은 조문의 개정 전과 개정 후 내용이다. 개정 후 조문으로만 맞힐 수 있고 개정 전 조문으로 답하면 틀리는 문제를 {n}개 만들어라. 바뀐 숫자, 기간, 주체, 요건, 새로 생긴 내용을 묻는다.

규칙
- 질문은 조문을 보지 않은 사람이 읽어도 뜻이 통해야 하고, "개정", "바뀐" 같은 말로 정답을 흘리지 않는다.
- answer는 개정 후 조문 내용으로 쓰고 끝에 근거를 {ref} 꼴로 붙인다. old_answer에는 개정 전 조문을 따르면 나올 답을 쓴다(새로 생긴 내용이면 null).
- evidence에는 개정 후 조문의 근거 문장을 그대로 옮긴다.
- 바뀐 것이 글자 다듬기뿐이면 items를 빈 목록으로 둔다.

출력 형식
{{"items": [{{"type": "short", "question": "...", "choices": null, "answer_index": null, "answer": "...", "old_answer": "..." 또는 null, "evidence": "..."}}]}}"""


def fresh_messages(new_chunk: dict, old_text: str, n: int = 2) -> list[dict]:
    user = (
        f"[개정 전 조문]\n{old_text}\n\n[개정 후 조문]\n{new_chunk['text']}\n\n"
        + FRESH_RULES.format(n=n, ref=new_chunk["ref"])
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def counts(chars: int) -> dict[str, int]:
    """How many questions of each type to ask for a chunk of this length."""
    if chars < 300:
        return {"short": 1, "scenario": 0, "mcq": 1}
    if chars < 800:
        return {"short": 1, "scenario": 1, "mcq": 1}
    if chars < 1500:
        return {"short": 2, "scenario": 1, "mcq": 1}
    return {"short": 2, "scenario": 2, "mcq": 1}


def question_messages(chunk: dict) -> list[dict]:
    c = counts(len(chunk["text"]))
    rules = QUESTION_RULES.format(n=sum(c.values()), ref=chunk["ref"], **c)
    user = f"[조문]\n{chunk['text']}\n\n{rules}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def review_messages(chunk: dict, item_json: str) -> list[dict]:
    user = f"[조문]\n{chunk['text']}\n\n{REVIEW_RULES.format(item=item_json)}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
