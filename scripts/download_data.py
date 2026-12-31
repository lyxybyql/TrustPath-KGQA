"""Download the public MetaQA files used by the project (about 70 MB)."""

from __future__ import annotations

from pathlib import Path
import os
import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "metaqa"
BASE = os.environ.get(
    "METAQA_BASE_URL",
    "https://hf-mirror.com/datasets/camazlucas/MetaQA/resolve/main",
)
FILES = [
    "kb/kb.txt",
    *(f"{h}-hop/vanilla/qa_{split}.txt" for h in (1, 2, 3) for split in ("train", "dev", "test")),
]


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    for remote in FILES:
        local = DEST / remote.replace("/", "_")
        if local.exists() and local.stat().st_size > 0:
            print("skip", local.name)
            continue
        url = f"{BASE}/{remote}"
        print("GET", url)
        with requests.get(url, stream=True, timeout=(20, 180)) as response:
            response.raise_for_status()
            with open(local, "wb") as f:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        f.write(chunk)
        print(" ->", local.name, local.stat().st_size)


if __name__ == "__main__":
    main()
