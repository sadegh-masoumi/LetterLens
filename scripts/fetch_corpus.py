"""Download the confirmed public sources from data/sources.yaml into data/raw/.

    uv run python scripts/fetch_corpus.py           # skip files that already exist
    uv run python scripts/fetch_corpus.py --force   # download again

Only entries with `confirmed: true` are downloaded (spec 5.1). Unconfirmed
entries are listed so the owner can review them.
"""

from __future__ import annotations

import argparse
import sys
import time

import httpx

from letterlens.ingestion.sources import RAW_DIR, load_sources

USER_AGENT = "LetterLens-corpus-fetcher (research project)"
POLITE_DELAY_S = 1.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    sources = load_sources()
    pending = [s for s in sources if not s.confirmed]
    targets: dict[str, str] = {}  # raw path -> url (statutes of one law share a file)
    for s in sources:
        if s.confirmed:
            targets[str(s.raw_path)] = str(s.url)

    failed = 0
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True) as c:
        for path_str, url in targets.items():
            path = RAW_DIR / path_str.rsplit("/", 1)[-1]
            if path.exists() and not args.force:
                print(f"skip   {path.name} (exists)")
                continue
            try:
                r = c.get(url)
                r.raise_for_status()
            except httpx.HTTPError as exc:
                print(f"FAILED {url}: {exc}", file=sys.stderr)
                failed += 1
                continue
            path.write_bytes(r.content)
            print(f"saved  {path.name} ({len(r.content) // 1024} KB) <- {url}")
            time.sleep(POLITE_DELAY_S)

    if pending:
        print(f"\n{len(pending)} source(s) await owner confirmation in data/sources.yaml:")
        for s in pending:
            print(f"  - {s.id}: {s.title}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
