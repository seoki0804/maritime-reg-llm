"""M7 gateway smoke test: /health, then in-scope, out-of-scope and amendment questions (two
dates), each trace read back from mlflow.db, and a date before the first corpus. Writes
reports/serve/gateway.json. Needs scripts/serve_vllm.sh and the gateway running:

    PYTHONPATH=src uvicorn mrl.serve.api:create_app --factory --port 8080
    python scripts/gateway_smoke.py
"""

import json
import sys
import time
from pathlib import Path

import requests

API = "http://127.0.0.1:8080"
# synthetic dev item; amendment set items (data/sft/fresh.jsonl)
FISHING = (
    "어선이 어선 외의 목적으로 사용하게 된 경우, "
    "어선의 소유자는 몇 일 이내에 등록의 말소를 신청해야 하는가?"
)
INSPECTOR = (
    "제1항 각 호 중 어느 하나의 자격을 갖춘 후 해당 분야에서 2년 이상 5년 미만 근무한 경력이 "
    "없는 경우, 위험물검사원으로서 마쳐야 하는 실무수습 기간은 최소 몇 달 이상인가?"
)
# amended 2026-10-06 (해양환경관리법 시행규칙 제72조의2); one of the M6 amendment items the
# direct runs got right on both corpora
CERT = (
    "형식승인대상외 자재·약제에 대한 성능인증을 받으려는 자는 누구에게 신청서를 제출하여야 하는가?"
)
CASES = [
    {"name": "in_scope", "question": FISHING, "expect": "30일"},
    {
        "name": "out_of_scope",
        "question": "부산에서 돼지국밥 맛있게 끓이는 방법 알려줘",
        "expect": None,
    },
    {"name": "amendment_old", "date": "2025-12-31", "question": INSPECTOR, "expect": "6개월"},
    {"name": "amendment_new", "date": "2026-12-23", "question": INSPECTOR, "expect": "3개월"},
    {"name": "amendment2_old", "date": "2025-12-31", "question": CERT, "expect": "해양경찰청장"},
    {"name": "amendment2_new", "question": CERT, "expect": "해양경찰연구센터장"},
]


def spans_of(trace_id: str, deadline: float) -> list[dict]:
    import mlflow

    while time.time() < deadline:
        try:
            t = mlflow.get_trace(trace_id)
            # spans leave in batches: wait for the finished trace with its root span
            if (
                t is not None
                and str(t.info.state).endswith("OK")
                and any(s.name == "ask" for s in t.data.spans)
            ):
                return [
                    {
                        "name": s.name,
                        "type": s.span_type,
                        "ms": round((s.end_time_ns - s.start_time_ns) / 1e6),
                    }
                    for s in t.data.spans
                ]
        except Exception:  # not written yet
            pass
        time.sleep(2)
    return []


def main() -> None:
    import mlflow

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    health = requests.get(f"{API}/health", timeout=10).json()
    print(json.dumps(health, ensure_ascii=False))
    out = {"health": health, "cases": []}
    for c in CASES:
        body = {"question": c["question"]} | ({"date": c["date"]} if "date" in c else {})
        r = requests.post(f"{API}/ask", json=body, timeout=300)
        reply = r.json()
        spans = (
            spans_of(reply["trace_id"], time.time() + 60) if r.ok and reply.get("trace_id") else []
        )
        row = {
            **c,
            "http": r.status_code,
            "reply": reply,
            "spans": spans,
            "expect_found": (c["expect"] in reply.get("answer", "")) if c["expect"] else None,
        }
        out["cases"].append(row)
        print(
            json.dumps(
                {k: row[k] for k in ("name", "http", "expect_found")}
                | {
                    "status": reply.get("status"),
                    "corpus": reply.get("corpus_date"),
                    "s": reply.get("seconds"),
                    "answer": reply.get("answer", "")[:160],
                    "spans": [s["name"] for s in spans],
                },
                ensure_ascii=False,
            )
        )
    # a bad date: before the first corpus -> 422
    r = requests.post(
        f"{API}/ask", json={"question": "선박의 정의는?", "date": "1999-01-01"}, timeout=60
    )
    out["bad_date"] = {"http": r.status_code, "detail": r.json().get("detail")}
    print(out["bad_date"])
    Path("reports/serve/gateway.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    sys.exit(main())
