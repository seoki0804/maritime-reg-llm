"""Build article-level corpora for fixed dates and list what changed between them.

For each date in ``corpus.dates`` writes ``data/corpus/articles_<date>.jsonl`` with every
article in force on that date (deleted articles dropped). Between ``corpus.train_snapshot`` and
``corpus.asof`` it writes the articles whose text changed (``changed_<a>_<b>.jsonl``): the pool
for the freshness test set. A summary goes to ``reports/corpus/summary.json``.

    python -m mrl.corpus.build
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import hydra
from omegaconf import DictConfig

from mrl.corpus.parse import parse_articles, split_supplement
from mrl.corpus.versions import has_partial_start, in_force, overlaps


def _key(row: dict) -> tuple[str, str]:
    return row["law"], row["kind"]


# a 1946 military-government ordinance kept under 선박법; not current law
SKIP_KINDS = {"군정법령"}


def articles_on(manifest: list[dict], date: str, root: Path) -> tuple[list[dict], dict]:
    by_file: dict[tuple, list[dict]] = defaultdict(list)
    for row in manifest:
        if row["kind"] not in SKIP_KINDS:
            by_file[_key(row)].append(row)
    out, stats = [], Counter()
    for (law, kind), versions in sorted(by_file.items()):
        v = in_force(versions, date)
        if v is None:
            stats["files_not_yet_in_force"] += 1
            continue
        text = (root / v["file"]).read_text(encoding="utf-8")
        stats["files"] += 1
        stats["partial_start"] += has_partial_start(split_supplement(text)[1])
        stats["overlap_pairs"] += len([p for p in overlaps(versions) if p[1]["effective"] <= date])
        for a in parse_articles(text):
            if a.deleted or not a.text:
                stats["deleted_or_empty"] += 1
                continue
            out.append(
                {
                    "id": f"{v['sha'][:10]}:{a.number}",
                    "domain": v["domain"],
                    "source_law": law,  # name in conf/laws.yaml; a.law is the file title
                    "kind": kind,
                    **a.to_dict(),
                    "promulgated": v["promulgated"],
                    "effective": v["effective"],
                    "mst": v["mst"],
                }
            )
    return out, dict(stats)


def changed(old: list[dict], new: list[dict]) -> list[dict]:
    """Articles added or reworded between two corpora, matched by (law, kind, number)."""
    before = {(a["source_law"], a["kind"], a["number"]): a for a in old}
    out = []
    for a in new:
        b = before.get((a["source_law"], a["kind"], a["number"]))
        if b is None or b["text"] != a["text"]:
            out.append({**a, "old_text": None if b is None else b["text"]})
    return out


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


@hydra.main(config_path="../../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    root = Path(hydra.utils.get_original_cwd())
    manifest = json.loads((root / cfg.paths.raw / "laws" / "manifest.json").read_text("utf-8"))
    corpus_dir = root / cfg.paths.corpus
    summary: dict = {"dates": {}}
    corpora = {}
    for date in cfg.corpus.dates:
        arts, stats = articles_on(manifest, date, root)
        corpora[date] = arts
        _write_jsonl(corpus_dir / f"articles_{date}.jsonl", arts)
        by_dom = Counter(a["domain"] for a in arts)
        chars = Counter()
        for a in arts:
            chars[a["domain"]] += len(a["text"])
        summary["dates"][date] = {
            **stats,
            "articles": len(arts),
            "articles_by_domain": dict(sorted(by_dom.items())),
            "chars_by_domain": dict(sorted(chars.items())),
            "articles_by_kind": dict(Counter(a["kind"] for a in arts)),
        }
    a, b = cfg.corpus.train_snapshot, cfg.corpus.asof
    diff = changed(corpora[a], corpora[b])
    _write_jsonl(corpus_dir / f"changed_{a}_{b}.jsonl", diff)
    summary["changed"] = {
        "from": a,
        "to": b,
        "articles": len(diff),
        "new_articles": sum(d["old_text"] is None for d in diff),
        "by_domain": dict(sorted(Counter(d["domain"] for d in diff).items())),
        "laws": dict(Counter(d["law"] for d in diff).most_common()),
    }
    out = root / cfg.paths.reports / "corpus" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
