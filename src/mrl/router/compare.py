"""Compare domain routers and out-of-scope detection on the development sets (mrl.router.data).

Routers:
- vote: the most common domain among the top 3 chunks of the default retriever (BM25 + BGE-M3,
  RRF, training-snapshot corpus). Its in-scope score is the top BGE-M3 cosine similarity.
- tfidf: character 2-4-gram TF-IDF and logistic regression.
- embed: the BGE-M3 query embedding and logistic regression.
- tfidf+mask, embed+mask: the same, trained on the train questions plus their masked copies.
- llm: the base model picks one of five domains or "not maritime law" (F) zero-shot, from the
  next-token probabilities of the six letters. Its in-scope score is 1 - P(F).
The regression models are trained on synthetic train questions only; their in-scope score is
the top class probability. C is chosen by 5-fold cross-validation (log loss) on train, and the
fitted models are saved to models/router/.

Out-of-scope detection: AUROC between in-scope dev questions (synthetic and exam) and oos_dev,
and the share of oos_dev rejected at the threshold that keeps 95% of in-scope questions.

Retrieval results, embeddings and letter probabilities are cached in data/router/. The report
(reports/router/compare.json) holds scores only; per-question routes stay in data/router/.

    python -m mrl.router.compare
"""

import json
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from mrl.router.data import load_sets
from mrl.router.labels import DOMAINS, LETTERS, router_prompt, vote

EVAL_SETS = ("synth_dev", "synth_dev_masked", "exam_dev", "exam_dev_masked")


def key(q: dict) -> str:
    return f"{q['set']}:{q['id']}"


def retrieve(cfg: DictConfig, root: Path, questions: list[dict], train: list[dict], out: Path):
    """Top chunks and scores for every question, and BGE-M3 embeddings of every question."""
    import torch
    from qdrant_client import QdrantClient

    from mrl.retrieval.fuse import rrf
    from mrl.retrieval.search import BM25, Dense, collection_name, read_chunks

    rc = cfg.retrieval
    date = cfg.corpus.train_snapshot
    chunks = read_chunks(root / rc.index_dir, date)
    texts = [q["text"] for q in questions]
    bm25 = BM25(chunks, **rc.bm25).search(texts, k=cfg.router.depth)
    spec = {"batch_size": rc.batch_size, **OmegaConf.to_container(rc.dense["bge-m3"])}
    enc = Dense("bge-m3", **spec, max_seq_length=rc.max_seq_length)
    vectors = enc.encode(texts, query=True)
    client = QdrantClient(path=str(root / rc.index_dir / "qdrant"))
    collection = collection_name("bge-m3", date)
    rows = {}
    for q, b, v in zip(questions, bm25, vectors, strict=True):
        hits = client.query_points(
            collection, query=v.tolist(), limit=cfg.router.depth, with_payload=["id"]
        ).points
        dense = [(h.payload["id"], float(h.score)) for h in hits]
        fused = rrf([[c for c, _ in b], [c for c, _ in dense]], k=rc.rrf_k, top=10)
        rows[key(q)] = {
            "top": [c for c, _ in fused],
            "bm25_top": b[0][1] if b else 0.0,
            "dense_top": dense[0][1],
        }
    client.close()
    np.save(out / "emb_eval.npy", vectors)
    np.save(out / "emb_train.npy", enc.encode([q["text"] for q in train], query=True))
    np.save(out / "emb_train_masked.npy", enc.encode([q["masked"] for q in train], query=True))
    (out / "retrieval.json").write_text(json.dumps(rows), encoding="utf-8")
    del enc
    torch.cuda.empty_cache()


def zero_shot(cfg: DictConfig, questions: list[dict], out: Path) -> None:
    import torch

    from mrl.exams.evaluate import last_logits, load_model

    lc = cfg.router.llm
    model, tok = load_model(lc.model, lc.four_bit, double_quant=lc.double_quant)
    label_ids = [tok.encode(x, add_special_tokens=False)[0] for x in LETTERS]
    rows = {}
    for q in questions:
        messages = [{"role": "user", "content": router_prompt(q["text"])}]
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        with torch.no_grad():
            logits = last_logits(model, ids).float()
        rows[key(q)] = torch.log_softmax(logits[label_ids], dim=-1).tolist()
    (out / "llm.json").write_text(json.dumps(rows), encoding="utf-8")


def fit_lr(x, y, groups, cs, seed: int):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import GroupKFold

    cv = list(GroupKFold(n_splits=5).split(x, y, groups))
    return LogisticRegressionCV(
        alphas=[1 / c for c in cs],
        cv=cv,
        scoring="neg_log_loss",
        max_iter=5000,
        class_weight="balanced",
        random_state=seed,
    ).fit(x, y)


def routing_scores(pred: list[str], gold: list[str]) -> dict:
    from sklearn.metrics import f1_score

    return {
        "n": len(gold),
        "acc": round(float(np.mean([p == g for p, g in zip(pred, gold, strict=True)])), 4),
        "macro_f1": round(float(f1_score(gold, pred, labels=list(DOMAINS), average="macro")), 4),
    }


def oos_scores(inside: list[float], outside: list[float], keep: float) -> dict:
    from sklearn.metrics import roc_auc_score

    y = [1] * len(inside) + [0] * len(outside)
    threshold = float(np.quantile(inside, 1 - keep))
    return {
        "auroc": round(float(roc_auc_score(y, inside + outside)), 4),
        "threshold": round(threshold, 4),
        "oos_rejected": round(float(np.mean([s < threshold for s in outside])), 4),
    }


@hydra.main(config_path="../../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer

    from mrl.retrieval.search import read_chunks
    from mrl.router.data import mask_laws

    root = Path(hydra.utils.get_original_cwd())
    rc = cfg.router
    model_dir = root / rc.model_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    sets = load_sets(root / cfg.sft.qa_dir, root / "data/exams")
    train = [{**q, "masked": mask_laws(q["text"])} for q in sets["train"]]
    questions = [q for name in (*EVAL_SETS, "oos_dev") for q in sets[name]]
    out = root / rc.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "retrieval.json").exists():
        retrieve(cfg, root, questions, train, out)
    if not (out / "llm.json").exists():
        zero_shot(cfg, questions, out)
    ret = json.loads((out / "retrieval.json").read_text(encoding="utf-8"))
    llm = json.loads((out / "llm.json").read_text(encoding="utf-8"))
    emb = {
        "eval": np.load(out / "emb_eval.npy"),
        "train": np.load(out / "emb_train.npy"),
        "train_masked": np.load(out / "emb_train_masked.npy"),
    }
    domain_of = {
        c["id"]: c["domain"]
        for c in read_chunks(root / cfg.retrieval.index_dir, cfg.corpus.train_snapshot)
    }

    y = [q["label"] for q in train]
    groups = list(range(len(train)))
    texts = [q["text"] for q in questions]
    preds: dict[str, tuple[list[str], list[float]]] = {}

    preds["vote"] = (
        [vote(ret[key(q)]["top"], domain_of, k=rc.vote_k) for q in questions],
        [ret[key(q)]["dense_top"] for q in questions],
    )
    chosen_c = {}
    for masked in (False, True):
        suffix = "+mask" if masked else ""
        train_texts = [q["text"] for q in train] + ([q["masked"] for q in train] if masked else [])
        train_y, train_g = (y * 2, groups * 2) if masked else (y, groups)
        tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=tuple(rc.tfidf.ngram),
            min_df=rc.tfidf.min_df,
            sublinear_tf=True,
        ).fit(train_texts)
        x_train = {
            "tfidf": tfidf.transform(train_texts),
            "embed": np.vstack([emb["train"], emb["train_masked"]]) if masked else emb["train"],
        }
        x_eval = {"tfidf": tfidf.transform(texts), "embed": emb["eval"]}
        for name in ("tfidf", "embed"):
            lr = fit_lr(x_train[name], train_y, train_g, rc.cs, cfg.sft.seed)
            proba = lr.predict_proba(x_eval[name])
            chosen_c[name + suffix] = round(1 / float(lr.alpha_), 4)
            saved = {"lr": lr} | ({"vectorizer": tfidf} if name == "tfidf" else {})
            joblib.dump(saved, model_dir / f"{name}{suffix}.joblib")
            preds[name + suffix] = (
                [str(lr.classes_[i]) for i in proba.argmax(1)],
                proba.max(1).tolist(),
            )
    lp = np.array([llm[key(q)] for q in questions])
    preds["llm"] = (
        [DOMAINS[i] for i in lp[:, : len(DOMAINS)].argmax(1)],
        (1 - np.exp(lp[:, -1])).tolist(),
    )

    report = {
        "sets": {name: len(sets[name]) for name in ("train", *EVAL_SETS, "oos_dev")},
        "retrieval_date": cfg.corpus.train_snapshot,
        "config": OmegaConf.to_container(rc, resolve=True),
        "lr_c": chosen_c,
        "routing": {},
        "oos": {},
        "llm_picked_f": {},
    }
    index = {key(q): i for i, q in enumerate(questions)}
    for method, (route, conf) in preds.items():
        report["routing"][method] = {}
        for name in EVAL_SETS:
            qs = sets[name]
            idx = [index[key(q)] for q in qs]
            report["routing"][method][name] = routing_scores(
                [route[i] for i in idx], [q["label"] for q in qs]
            )
            if name.startswith("exam_dev"):
                for cat in ("colreg", "korean_law"):
                    sub = [i for i, q in zip(idx, qs, strict=True) if q["category"] == cat]
                    report["routing"][method][f"{name}.{cat}"] = routing_scores(
                        [route[i] for i in sub], [questions[i]["label"] for i in sub]
                    )
        outside = [conf[index[key(q)]] for q in sets["oos_dev"]]
        report["oos"][method] = {}
        for variant in ("", "_masked"):
            inside = [
                conf[index[key(q)]] for n in ("synth_dev", "exam_dev") for q in sets[n + variant]
            ]
            report["oos"][method]["in_scope" + (variant or "_original")] = oos_scores(
                inside, outside, rc.keep_in_scope
            )
    for name in (*EVAL_SETS, "oos_dev"):
        picked = [int(np.argmax(llm[key(q)]) == len(DOMAINS)) for q in sets[name]]
        report["llm_picked_f"][name] = round(float(np.mean(picked)), 4)

    path = root / rc.report
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with (out / "preds.jsonl").open("w", encoding="utf-8") as f:
        for i, q in enumerate(questions):
            row = {"key": key(q), "label": q["label"]}
            row |= {m: [r[i], round(c[i], 4)] for m, (r, c) in preds.items()}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"routing": report["routing"], "oos": report["oos"]}, indent=1))


if __name__ == "__main__":
    from mrl.power import keep_awake

    with keep_awake():
        main()
