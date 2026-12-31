"""FastAPI gateway (M7): the agent of mrl.agent.graph with answers from the vLLM server.

POST /ask {"question": ..., "date": "YYYY-MM-DD" (optional)} answers from the laws in force on
that date: the latest corpus index on or before it (default the latest index). The router may
decline (out of scope), the verifier may find no grounds, or the answer comes back with its
cited articles. GET /health reports the corpus dates and the vLLM models.

Every request is an MLflow trace in the local store (mlflow.db, experiment mrl-serve): the
LangGraph nodes, and in them the retrieval and the model call with their inputs and outputs.
BGE-M3 runs on the CPU here; the GPU holds vLLM.

    PYTHONPATH=src uvicorn mrl.serve.api:create_app --factory --port 8080   # vLLM on :8000

Environment: MRL_VLLM_URL (http://127.0.0.1:8000/v1), MRL_MODEL (served model name: unified on
the multi-LoRA server, merged on a server started with MERGED=<merged model>), MRL_DEVICE (cpu),
MRL_TRACKING_URI (sqlite:///mlflow.db).
"""

import os
import threading
import time
from bisect import bisect_right
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

import requests
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from mrl.router.labels import vote
from mrl.train.evaluate import cited
from mrl.train.format import user_text

VLLM_URL = os.environ.get("MRL_VLLM_URL", "http://127.0.0.1:8000/v1")
MODEL = os.environ.get("MRL_MODEL", "unified")
DEVICE = os.environ.get("MRL_DEVICE", "cpu")
MAX_TOKENS = 256


def corpus_dates(index_dir: Path) -> list[str]:
    return sorted(p.stem.removeprefix("chunks_") for p in index_dir.glob("chunks_*.jsonl"))


def corpus_for(date: str | None, dates: list[str]) -> str:
    """The latest corpus date on or before ``date`` (ISO strings sort by date)."""
    if date is None:
        return dates[-1]
    i = bisect_right(dates, date)
    if i == 0:
        raise ValueError(f"no corpus on or before {date}; the first is {dates[0]}")
    return dates[i - 1]


class Ask(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")


class Reply(BaseModel):
    status: str  # answered, no_grounds or out_of_scope
    answer: str
    citations: list[str]
    domain: str | None
    in_scope: float
    verdict: str | None
    attempts: int
    corpus_date: str
    model: str
    seconds: float
    trace_id: str | None = None


class Service:
    """Retrievers and agent graphs per corpus date, sharing one BGE-M3 model and one Qdrant
    client. Retrieval runs under a lock (local Qdrant and the encoder are shared); model calls
    run in parallel."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.dates = corpus_dates(Path(cfg["retrieval"]["index_dir"]))
        report = yaml.safe_load(Path(cfg["router"]["report"]).read_text(encoding="utf-8"))
        self.threshold = report["oos"]["vote"]["in_scope_original"]["threshold"]
        self.lock = threading.Lock()  # retrieval
        self.build_lock = threading.Lock()  # one graph per date
        self.graphs: dict[str, object] = {}
        self.dense = self.client = None

    def agent(self, date: str):
        with self.build_lock:
            if date not in self.graphs:
                self.graphs[date] = self._build(date)
            return self.graphs[date]

    def _build(self, date: str):
        import mlflow
        from mlflow.entities import SpanType

        from mrl.agent.evaluate import Retriever
        from mrl.agent.graph import build

        with self.lock:
            r = Retriever(date, self.cfg, dense=self.dense, client=self.client, device=DEVICE)
            self.dense, self.client = r.dense, r.client
        ref_of = {c["id"]: c["ref"] for c in r.chunks}
        text_of = {c["id"]: c["text"] for c in r.chunks}
        article = defaultdict(str)
        for c in r.chunks:
            article[c["ref"]] += c["text"] + "\n"

        @mlflow.trace(span_type=SpanType.RETRIEVER)
        def search(question: str, domain: str | None = None) -> list[str]:
            with self.lock:
                return r.search(question, domain)[0]

        @mlflow.trace(name="vote", span_type=SpanType.CHAIN)  # inside the route node
        def route(question: str) -> tuple[str | None, float]:
            with self.lock:
                chunks, score = r.search(question)
            return vote(chunks, r.domain_of), score

        @mlflow.trace(span_type=SpanType.LLM)
        def generate(question: str, articles: list[str]) -> str:
            content = user_text({"type": "short", "question": question}, articles)
            body = {
                "model": MODEL,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.0,
                "max_tokens": MAX_TOKENS,
            }
            resp = requests.post(f"{VLLM_URL}/chat/completions", json=body, timeout=120)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

        return build(route, search, generate, ref_of, dict(article), text_of, self.threshold)

    def ask(self, question: str, date: str | None) -> Reply:
        import mlflow
        from mlflow.entities import SpanType

        corpus = corpus_for(date, self.dates)
        graph = self.agent(corpus)
        start = time.perf_counter()
        with mlflow.start_span(name="ask", span_type=SpanType.AGENT) as span:
            span.set_inputs({"question": question, "date": date, "corpus_date": corpus})
            s = graph.invoke({"question": question})
            reply = Reply(
                status=s["status"],
                answer=s["answer"],
                citations=sorted(cited(s["answer"])) if s["status"] == "answered" else [],
                domain=s.get("domain"),
                in_scope=round(float(s["in_scope"]), 4),
                verdict=s.get("verdict"),
                attempts=s.get("attempt", 0),
                corpus_date=corpus,
                model=MODEL,
                seconds=round(time.perf_counter() - start, 2),
                trace_id=span.trace_id,
            )
            span.set_outputs(reply.model_dump(exclude={"trace_id"}))
            span.set_attributes({"status": reply.status, "corpus_date": corpus})
        return reply


def create_app(cfg_path: Path = Path("conf/config.yaml")) -> FastAPI:
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MRL_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("mrl-serve")
    mlflow.langchain.autolog()  # LangGraph node spans
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    service = Service(cfg)
    service.agent(service.dates[-1])  # load the latest corpus before the first request

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        # spans leave in batches (5 spans or 5 s): write what is left before the process ends
        mlflow.flush_trace_async_logging()

    app = FastAPI(title="maritime-reg-llm", version="0.7", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        try:
            models = [m["id"] for m in requests.get(f"{VLLM_URL}/models", timeout=5).json()["data"]]
        except (requests.RequestException, KeyError, ValueError):
            models = []
        return {"corpus_dates": service.dates, "model": MODEL, "vllm_models": models}

    @app.post("/ask", response_model=Reply)
    def ask(req: Ask) -> Reply:
        try:
            return service.ask(req.question, req.date)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        except requests.RequestException as e:
            raise HTTPException(status_code=502, detail=f"model server: {e}") from e

    return app
