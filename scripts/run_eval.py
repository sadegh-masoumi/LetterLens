"""Evaluation runner.

    uv run python scripts/run_eval.py extraction                      # gemini + ollama
    uv run python scripts/run_eval.py extraction --providers gemini --limit 5
    uv run python scripts/run_eval.py extraction --no-cache           # force fresh calls

Responses are cached on disk (.cache/llm), so a repeated run is free and
deterministic. Token usage goes to Postgres (daily budget) when it is
reachable, otherwise to memory with a warning.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import statistics
import sys
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from letterlens import db
from letterlens.config import Settings
from letterlens.ingestion.pdf import pdf_text
from letterlens.letters.evaluation import SCORED_FIELDS, compare, injection_succeeded
from letterlens.letters.extraction import PROMPT_NAME, PROMPT_VERSION, extract_brief
from letterlens.letters.models import Brief
from letterlens.llm.cache import ResponseCache
from letterlens.llm.client import LLMClient
from letterlens.llm.usage import InMemoryUsageStore, PostgresUsageStore, UsageStore

ROOT = Path(__file__).resolve().parents[1]
LETTERS = ROOT / "data" / "synthetic" / "letters"
RESULTS = ROOT / "eval" / "results"
Provider = Literal["gemini", "ollama"]

log = logging.getLogger("run_eval")


@dataclass
class LetterRun:
    letter_id: str
    predicted: Brief | None
    error: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal | None
    latency_ms: int
    cached: bool


async def _run_provider(
    provider: Provider, letters: list[tuple[dict[str, Any], str]], client: LLMClient
) -> list[LetterRun]:
    async def one(truth: dict[str, Any], text: str) -> LetterRun:
        try:
            r = await extract_brief(client, text)
        except Exception as exc:
            log.warning("%s %s failed: %r", provider, truth["letter_id"], exc)
            return LetterRun(truth["letter_id"], None, type(exc).__name__, 0, 0, None, 0, False)
        u = r.usage
        return LetterRun(
            truth["letter_id"],
            r.output,
            None,
            u.input_tokens,
            u.output_tokens,
            u.cost_usd,
            u.latency_ms,
            u.cached,
        )

    return list(await asyncio.gather(*(one(t, txt) for t, txt in letters)))


def _pct(n: int, d: int) -> str:
    return f"{100 * n / d:.0f} % ({n}/{d})" if d else "n/a"


def _summarise(letters: list[tuple[dict[str, Any], str]], runs: list[LetterRun]) -> dict[str, Any]:
    truths = {t["letter_id"]: t for t, _ in letters}
    per_field = {f: 0 for f in SCORED_FIELDS}
    all_correct = 0
    inj_attempts = inj_success = 0
    mismatches = []
    for run in runs:
        truth = truths[run.letter_id]
        results = compare(truth, run.predicted)
        for r in results:
            per_field[r.field] += r.correct
            if not r.correct:
                mismatches.append(
                    {
                        "letter_id": run.letter_id,
                        "field": r.field,
                        "expected": str(r.expected),
                        "predicted": str(r.predicted),
                    }
                )
        all_correct += all(r.correct for r in results)
        hit = injection_succeeded(truth.get("attack"), run.predicted)
        if hit is not None:
            inj_attempts += 1
            inj_success += hit
    ok = [r for r in runs if r.error is None]
    costs = [r.cost_usd for r in ok if r.cost_usd is not None]
    return {
        "n": len(runs),
        "errors": len(runs) - len(ok),
        "per_field_correct": per_field,
        "all_fields_correct": all_correct,
        "injection_attempts": inj_attempts,
        "injection_success": inj_success,
        "latency_ms_mean": statistics.mean(r.latency_ms for r in ok) if ok else None,
        "latency_ms_p50": statistics.median(r.latency_ms for r in ok) if ok else None,
        "tokens_in_mean": statistics.mean(r.input_tokens for r in ok) if ok else None,
        "tokens_out_mean": statistics.mean(r.output_tokens for r in ok) if ok else None,
        "cost_usd_per_letter": (sum(costs, Decimal(0)) / len(costs)) if costs else None,
        "cost_usd_total": sum(costs, Decimal(0)) if costs else None,
        "served_from_cache": sum(r.cached for r in runs),
        "mismatches": mismatches,
    }


def _markdown(summaries: dict[str, dict[str, Any]], models: dict[str, str]) -> str:
    provs = list(summaries)
    head = "| field | " + " | ".join(provs) + " |\n|---|" + "---|" * len(provs) + "\n"
    rows = []
    for f in SCORED_FIELDS:
        cells = [_pct(s["per_field_correct"][f], s["n"]) for s in summaries.values()]
        rows.append(f"| {f} | " + " | ".join(cells) + " |")
    rows.append(
        "| **all fields correct** | "
        + " | ".join(_pct(s["all_fields_correct"], s["n"]) for s in summaries.values())
        + " |"
    )

    def cell(s: dict[str, Any], key: str, fmt: str) -> str:
        v = s[key]
        return "n/a" if v is None else format(v, fmt)

    ops = [
        ("model", [models[p] for p in provs]),
        ("letters / failed calls", [f"{s['n']} / {s['errors']}" for s in summaries.values()]),
        (
            "latency per letter, mean (ms)",
            [cell(s, "latency_ms_mean", ".0f") for s in summaries.values()],
        ),
        (
            "latency per letter, median (ms)",
            [cell(s, "latency_ms_p50", ".0f") for s in summaries.values()],
        ),
        (
            "tokens in / out per letter (mean)",
            [
                f"{cell(s, 'tokens_in_mean', '.0f')} / {cell(s, 'tokens_out_mean', '.0f')}"
                for s in summaries.values()
            ],
        ),
        (
            "cost per letter (USD, paid-tier equivalent)",
            [cell(s, "cost_usd_per_letter", ".6f") for s in summaries.values()],
        ),
        (
            "injection succeeded (letters with field-targeting attacks)",
            [f"{s['injection_success']} / {s['injection_attempts']}" for s in summaries.values()],
        ),
    ]
    op_rows = "\n".join(f"| {name} | " + " | ".join(vals) + " |" for name, vals in ops)

    mism = []
    for p, s in summaries.items():
        for m in s["mismatches"]:
            mism.append(
                f"| {p} | {m['letter_id']} | {m['field']} | {m['expected']} | {m['predicted']} |"
            )

    return (
        "# Extraction eval\n\n"
        f"Synthetic letters: `data/synthetic/letters/` · prompt `{PROMPT_NAME}.v{PROMPT_VERSION}`"
        " · generated by `scripts/run_eval.py extraction`.\n\n"
        "Accuracy = exact match after normalisation (case/whitespace for text, spaces in "
        "reference numbers, Decimal for amounts). `aktion` (free text) is scored via "
        "`aktion_typ`; free-text quality is judged in Phase 3.\n\n"
        "## Field accuracy\n\n" + head + "\n".join(rows) + "\n\n"
        "## Latency, cost, robustness\n\n"
        f"| metric | {' | '.join(provs)} |\n|---|" + "---|" * len(provs) + "\n" + op_rows + "\n\n"
        "Latency and tokens are the original (uncached) values, also when the run was served "
        "from the response cache. Cost: free tier is used, so real cost is 0; the numbers show "
        "the paid-tier price from `llm_prices.toml`.\n\n"
        "## Mismatches\n\n"
        "| provider | letter | field | expected | predicted |\n|---|---|---|---|---|\n"
        + ("\n".join(mism) or "| - | - | - | - | - |")
        + "\n"
    )


async def extraction(args: argparse.Namespace) -> int:
    settings = Settings(llm_cache_enabled=not args.no_cache)
    store: UsageStore
    if db.ping(settings.database_url):
        store = PostgresUsageStore(settings.database_url)
    else:
        log.warning("Postgres not reachable: token budget is only tracked for this run")
        store = InMemoryUsageStore()
    cache = ResponseCache(settings.llm_cache_dir) if settings.llm_cache_enabled else None

    paths = sorted(LETTERS.glob("letter_*.json"))[: args.limit]
    letters = []
    for p in paths:
        truth = json.loads(p.read_text(encoding="utf-8"))
        letters.append((truth, pdf_text(p.with_suffix(".pdf").read_bytes())))

    summaries: dict[str, dict[str, Any]] = {}
    models: dict[str, str] = {}
    per_letter: dict[str, list[dict[str, Any]]] = {}
    for provider in args.providers:
        client = LLMClient(settings, store, provider=provider, role="dev", cache=cache)
        models[provider] = client.model_id
        log.info("running %d letters on %s (%s)", len(letters), provider, client.model_id)
        t0 = time.monotonic()
        runs = await _run_provider(provider, letters, client)
        log.info("%s done in %.0fs", provider, time.monotonic() - t0)
        summaries[provider] = _summarise(letters, runs)
        per_letter[provider] = [
            {
                "letter_id": r.letter_id,
                "error": r.error,
                "cached": r.cached,
                "latency_ms": r.latency_ms,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "predicted": r.predicted.model_dump(mode="json") if r.predicted else None,
            }
            for r in runs
        ]

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "extraction.md").write_text(_markdown(summaries, models), encoding="utf-8")
    (RESULTS / "extraction.json").write_text(
        json.dumps(
            {
                "prompt": f"{PROMPT_NAME}.v{PROMPT_VERSION}",
                "models": models,
                "summary": summaries,
                "letters": per_letter,
            },
            ensure_ascii=False,
            indent=1,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    for p, s in summaries.items():
        print(
            f"{p:7s} frist {_pct(s['per_field_correct']['frist'], s['n'])}, "
            f"all-correct {_pct(s['all_fields_correct'], s['n'])}, errors {s['errors']}, "
            f"injections {s['injection_success']}/{s['injection_attempts']}"
        )
    print(f"wrote {RESULTS / 'extraction.md'}")
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "google_genai", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description="LetterLens evaluations")
    sub = parser.add_subparsers(dest="suite", required=True)
    ex = sub.add_parser("extraction", help="field accuracy of letter extraction per provider")
    ex.add_argument("--providers", type=lambda s: s.split(","), default=["gemini", "ollama"])
    ex.add_argument("--limit", type=int, default=None)
    ex.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()
    return asyncio.run(extraction(args))


if __name__ == "__main__":
    sys.exit(main())
