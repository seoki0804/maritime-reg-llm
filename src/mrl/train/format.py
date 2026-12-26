"""Chat messages for fine-tuning and generation. Multiple-choice items use the exam prompt of
mrl.exams.evaluate and answer with the letter alone, so the exam scoring stays the same before
and after fine-tuning. Short and scenario items answer, then cite the article and quote it."""

import random

from mrl.exams.evaluate import LABELS
from mrl.exams.evaluate import prompt as exam_prompt

QA_INSTRUCTION = "다음은 해사 법규 질문이다. 답을 먼저 쓰고 근거 조문과 그 문장을 밝혀라."
QA_INSTRUCTION_CTX = (
    "다음은 해사 법규 질문이다. [참고 조문]에서 근거를 찾아 답을 먼저 쓰고 "
    "근거 조문과 그 문장을 밝혀라."
)


def source_chunk(item: dict) -> str:
    """The chunk the teacher wrote the item from: item ids are '<chunk id>|<n>'."""
    return item["id"].rsplit("|", 1)[0]


def shuffle_choices(item: dict, seed: int = 0) -> dict:
    """Multiple-choice items with their choices in a seeded random order. The teacher put the
    answer second or third in 73% of the training items."""
    if item["type"] != "mcq":
        return item
    rng = random.Random(f"{seed}:{item['id']}")
    order = list(range(len(item["choices"])))
    rng.shuffle(order)
    return {
        **item,
        "choices": [item["choices"][i] for i in order],
        "answer_index": order.index(item["answer_index"]),
    }


def user_text(item: dict, articles: list[str]) -> str:
    if item["type"] == "mcq":
        return exam_prompt(item, articles)
    parts = [QA_INSTRUCTION_CTX if articles else QA_INSTRUCTION]
    if articles:
        parts.append("[참고 조문]\n" + "\n\n".join(articles))
    parts.append(f"[질문]\n{item['question']}")
    return "\n\n".join(parts)


def answer_text(item: dict) -> str:
    if item["type"] == "mcq":
        return LABELS[item["answer_index"]]
    return f'{item["answer"]}\n\n근거: {", ".join(item["gold"])}\n"{item["evidence"]}"'


def example(item: dict, articles: list[str]) -> dict:
    """A conversational prompt-completion example for TRL's SFTTrainer (loss on the answer)."""
    return {
        "prompt": [{"role": "user", "content": user_text(item, articles)}],
        "completion": [{"role": "assistant", "content": answer_text(item)}],
    }
