"""Download the maritime laws and their recent versions from legalize-kr.

legalize-kr keeps each Korean law as Markdown in ``kr/<name without spaces>/<kind>.md`` and
commits every amendment on its promulgation date. For each file we keep every version
promulgated from ``corpus.history_since`` to ``corpus.asof`` plus the last one before, so the
version in force on any date in that window can be rebuilt (``mrl.corpus.versions``).

Version lists come from the GitHub REST API (a token from ``GITHUB_TOKEN`` or ``gh auth token``
raises the limit from 60 to 5,000 requests an hour); file contents come from
raw.githubusercontent.com, which the API limit does not count.

    python -m mrl.corpus.fetch
"""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import quote

import hydra
import requests
import yaml
from omegaconf import DictConfig
from tqdm import tqdm

from mrl.corpus.parse import read_front_matter

API = "https://api.github.com"
RAW = "https://raw.githubusercontent.com"


def folder_name(law: str) -> str:
    """legalize-kr folder for a law: its name without spaces."""
    return law.replace(" ", "")


def load_laws(path: str | Path) -> dict[str, str]:
    """law name -> domain, from conf/laws.yaml."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {law: dom for dom, laws in cfg["domains"].items() for law in laws}


def _token() -> str | None:
    if tok := os.environ.get("GITHUB_TOKEN"):
        return tok
    if shutil.which("gh"):
        r = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    return None


class GitHub:
    def __init__(self, repo: str):
        self.repo = repo
        self.s = requests.Session()
        self.s.headers["Accept"] = "application/vnd.github+json"
        self.s.headers["User-Agent"] = "maritime-reg-llm-corpus"
        if tok := _token():
            self.s.headers["Authorization"] = f"Bearer {tok}"

    def _get(self, url: str, **params) -> requests.Response:
        for attempt in range(5):
            r = self.s.get(url, params=params, timeout=60)
            if r.status_code in (429, 502, 503) or (
                r.status_code == 403 and r.headers.get("x-ratelimit-remaining") == "0"
            ):
                time.sleep(min(60, 5 * 2**attempt))
                continue
            r.raise_for_status()
            return r
        r.raise_for_status()
        return r

    def list_dir(self, path: str) -> list[str]:
        r = self._get(f"{API}/repos/{self.repo}/contents/{quote(path)}")
        return [e["name"] for e in r.json() if e["type"] == "file"]

    def commits(self, path: str, **params) -> list[dict]:
        out, page = [], 1
        while True:
            r = self._get(
                f"{API}/repos/{self.repo}/commits", path=path, per_page=100, page=page, **params
            )
            batch = r.json()
            out += batch
            if len(batch) < 100 or params.get("per_page") == 1:
                return out
            page += 1

    def raw(self, sha: str, path: str) -> str:
        r = self._get(f"{RAW}/{self.repo}/{sha}/{quote(path)}")
        r.encoding = "utf-8"
        return r.text


def versions_to_keep(gh: GitHub, path: str, since: str, until: str) -> list[str]:
    """SHAs of commits touching ``path`` from ``since`` to ``until`` (inclusive), plus the last
    one before ``since``. ``until`` pins the corpus: later amendments are not picked up."""
    recent = [
        c["sha"] for c in gh.commits(path, since=f"{since}T00:00:00Z", until=f"{until}T23:59:59Z")
    ]
    before = gh._get(
        f"{API}/repos/{gh.repo}/commits", path=path, until=f"{since}T00:00:00Z", per_page=1
    ).json()
    return recent + [c["sha"] for c in before]


@hydra.main(config_path="../../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    root = Path(hydra.utils.get_original_cwd())
    laws = load_laws(root / cfg.corpus.laws_file)
    out_dir = root / cfg.paths.raw / "laws"
    gh = GitHub(cfg.corpus.repo)
    manifest = []
    for law, domain in tqdm(laws.items(), desc="laws"):
        folder = folder_name(law)
        for fname in gh.list_dir(f"kr/{folder}"):
            if not fname.endswith(".md"):
                continue
            path = f"kr/{folder}/{fname}"
            for sha in versions_to_keep(gh, path, cfg.corpus.history_since, cfg.corpus.asof):
                dest_dir = out_dir / folder / fname.removesuffix(".md")
                cached = list(dest_dir.glob(f"*_{sha[:10]}.md"))
                text = cached[0].read_text(encoding="utf-8") if cached else gh.raw(sha, path)
                meta = read_front_matter(text)
                dest = dest_dir / f"{meta['공포일자']}_{sha[:10]}.md"
                if not cached:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(text, encoding="utf-8")
                manifest.append(
                    {
                        "law": law,
                        "domain": domain,
                        "kind": fname.removesuffix(".md"),
                        "title": meta.get("제목"),
                        "promulgated": str(meta.get("공포일자")),
                        "effective": str(meta.get("시행일자")),
                        "mst": str(meta.get("법령MST")),
                        "sha": sha,
                        "file": dest.relative_to(root).as_posix(),
                    }
                )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    n_files = len({(m["law"], m["kind"]) for m in manifest})
    print(f"{len(laws)} laws, {n_files} files, {len(manifest)} versions -> {out_dir}")


if __name__ == "__main__":
    main()
