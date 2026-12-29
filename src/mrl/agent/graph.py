"""The question-answering agent: a LangGraph graph of route, retrieve, answer and verify.

1. route: the router gives a domain and an in-scope score. Below the threshold the agent
   declines (out of scope).
2. retrieve: the default retriever's top k chunks of the corpus in force on the question's
   date. The second attempt keeps to chunks of the routed domain.
3. answer: the fine-tuned model answers from those chunks, cites the article and quotes it.
4. verify: every cited article is in that date's corpus (in force then), one of them is among
   the retrieved chunks, and a quote is in a cited article. A failed answer is retried once
   with the second retrieval; a second failure ends in "no grounds found".
"""

from collections.abc import Callable
from typing import TypedDict

from mrl.synth.filters import evidence_in
from mrl.train.evaluate import QUOTE, cited

OUT_OF_SCOPE = "해사 법규 범위 밖의 질문이라 답하지 않습니다."
NO_GROUNDS = "검색한 조문에서 근거를 찾지 못해 답하지 않습니다."


class State(TypedDict, total=False):
    question: str
    domain: str | None
    in_scope: float
    attempt: int
    chunks: list[str]
    output: str
    first_output: str
    verdict: str
    status: str  # answered, no_grounds or out_of_scope
    answer: str


def verify(output: str, chunks: list[str], ref_of: dict[str, str], article: dict[str, str]) -> str:
    """ok, or why the answer is not grounded: no_citation, unknown_article (not in the corpus
    of the date: repealed, not yet in force, or made up), not_retrieved, bad_quote."""
    refs = cited(output)
    if not refs:
        return "no_citation"
    if refs - set(article):
        return "unknown_article"
    if not refs & {ref_of[c] for c in chunks}:
        return "not_retrieved"
    if not any(evidence_in(q, article[r]) for q in QUOTE.findall(output) for r in refs):
        return "bad_quote"
    return "ok"


def build(
    route: Callable[[str], tuple[str | None, float]],
    search: Callable[[str, str | None], list[str]],
    generate: Callable[[str, list[str]], str],
    ref_of: dict[str, str],
    article: dict[str, str],
    text_of: dict[str, str],
    threshold: float,
    attempts: int = 2,
):
    """``route(question)`` gives (domain, in-scope score); ``search(question, domain)`` chunk
    ids (domain None: all domains); ``generate(question, chunk texts)`` the model's output.
    ``ref_of`` maps chunk ids to their article, ``article`` article refs to their full text."""
    from langgraph.graph import END, START, StateGraph

    def route_node(s: State) -> State:
        domain, score = route(s["question"])
        return {"domain": domain, "in_scope": score, "attempt": 0}

    def retrieve_node(s: State) -> State:
        attempt = s["attempt"] + 1
        domain = s["domain"] if attempt > 1 else None
        return {"attempt": attempt, "chunks": search(s["question"], domain)}

    def answer_node(s: State) -> State:
        output = generate(s["question"], [text_of[c] for c in s["chunks"]])
        return {"output": output} | ({} if s.get("first_output") else {"first_output": output})

    def verify_node(s: State) -> State:
        verdict = verify(s["output"], s["chunks"], ref_of, article)
        if verdict == "ok":
            return {"verdict": verdict, "status": "answered", "answer": s["output"]}
        return {"verdict": verdict}

    def decline_node(s: State) -> State:
        return {"status": "out_of_scope", "answer": OUT_OF_SCOPE}

    def no_grounds_node(s: State) -> State:
        return {"status": "no_grounds", "answer": NO_GROUNDS}

    def after_route(s: State) -> str:
        return "retrieve" if s["in_scope"] >= threshold else "decline"

    def after_verify(s: State) -> str:
        if s["verdict"] == "ok":
            return END
        return "retrieve" if s["attempt"] < attempts else "no_grounds"

    g = StateGraph(State)
    g.add_node("route", route_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("answer", answer_node)
    g.add_node("verify", verify_node)
    g.add_node("decline", decline_node)
    g.add_node("no_grounds", no_grounds_node)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", after_route, ["retrieve", "decline"])
    g.add_edge("retrieve", "answer")
    g.add_edge("answer", "verify")
    g.add_conditional_edges("verify", after_verify, ["retrieve", "no_grounds", END])
    g.add_edge("decline", END)
    g.add_edge("no_grounds", END)
    return g.compile()
