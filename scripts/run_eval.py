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
import shutil
import statistics
import sys
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import yaml

from letterlens import db
from letterlens.config import Settings
from letterlens.evaluation.golden import load_golden
from letterlens.evaluation.runner import (
    EvalContext,
    GridConfig,
    ensure_index,
    full_grid,
    provisional_note,
    rewrites_for,
    run_answers,
    run_retrieval,
    summarise_answers,
    write_json,
)
from letterlens.ingestion.pdf import pdf_text
from letterlens.ingestion.store import ChunkStore
from letterlens.letters.evaluation import SCORED_FIELDS, compare, injection_succeeded
from letterlens.letters.extraction import PROMPT_NAME, PROMPT_VERSION, extract_brief
from letterlens.letters.models import Brief
from letterlens.llm.cache import CacheMissError, ResponseCache
from letterlens.llm.client import LLMClient
from letterlens.llm.usage import InMemoryUsageStore, PostgresUsageStore, UsageStore
from letterlens.observability.tracing import tracing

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
    provider: Provider,
    letters: list[tuple[dict[str, Any], str]],
    client: LLMClient,
    mappings: dict[str, dict[str, str]] | None = None,
) -> list[LetterRun]:
    async def one(truth: dict[str, Any], text: str) -> LetterRun:
        try:
            r = await extract_brief(client, text)
            if mappings is not None:  # guarded run: put real values back before comparing
                from letterlens.guardrails.pii import restore_obj  # noqa: PLC0415

                restored = restore_obj(
                    r.output.model_dump(mode="json"), mappings[truth["letter_id"]]
                )
                r = type(r)(output=Brief.model_validate(restored), usage=r.usage)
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
    mappings: dict[str, dict[str, str]] | None = {} if args.guarded else None
    for p in paths:
        truth = json.loads(p.read_text(encoding="utf-8"))
        data = p.with_suffix(".pdf").read_bytes()
        if mappings is not None:
            # Phase 5 production path: visible text, PII masked, injections quarantined.
            from letterlens.guardrails.pipeline import check_pdf  # noqa: PLC0415
            from letterlens.security.vault import InMemoryPiiVault  # noqa: PLC0415

            vault = InMemoryPiiVault(settings.pii_spacy_model)
            check = check_pdf(data, settings, owner=truth["letter_id"], vault=vault)
            mappings[truth["letter_id"]] = vault.mapping(truth["letter_id"]).tokens
            letters.append((truth, check.text))
        else:
            letters.append((truth, pdf_text(data)))

    summaries: dict[str, dict[str, Any]] = {}
    models: dict[str, str] = {}
    per_letter: dict[str, list[dict[str, Any]]] = {}
    for provider in args.providers:
        client = LLMClient(settings, store, provider=provider, role="dev", cache=cache)
        models[provider] = client.model_id
        log.info("running %d letters on %s (%s)", len(letters), provider, client.model_id)
        t0 = time.monotonic()
        runs = await _run_provider(provider, letters, client, mappings)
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
    name = "extraction_guarded" if args.guarded else "extraction"
    (RESULTS / f"{name}.md").write_text(_markdown(summaries, models), encoding="utf-8")
    (RESULTS / f"{name}.json").write_text(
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
    print(f"wrote {RESULTS / name}.md")
    return 0


# ---------------------------------------------------------------------------
# RAG evaluation (Phase 3): retrieval grid, answer quality, CI gate
# ---------------------------------------------------------------------------

EVAL_CACHE = ROOT / ".cache" / "eval"
GATE_CACHE = ROOT / "eval" / "cache" / "gate"
THRESHOLDS = ROOT / "eval" / "thresholds.yaml"


def _f(v: float | None, fmt: str = ".2f") -> str:
    return "–" if v is None else format(v, fmt)


def _rag_context(settings: Settings, mode: str = "record", cache_dir: Path = EVAL_CACHE) -> Any:

    usage: UsageStore = (
        PostgresUsageStore(settings.database_url) if mode == "record" else InMemoryUsageStore()
    )
    return EvalContext(settings, ChunkStore(settings.database_url), usage, cache_dir, mode=mode)  # type: ignore[arg-type]


async def retrieval(args: argparse.Namespace) -> int:

    settings = Settings(llm_cache_enabled=True)
    ctx = _rag_context(settings)
    items = load_golden(subset=args.subset, reviewed_only=args.reviewed_only)
    configs = full_grid() if args.grid else [GridConfig("section_1600", "local", True)]
    for idx in sorted({(c.index, c.chunker, c.embedder) for c in configs}):
        await ensure_index(ctx, *idx)
    client = LLMClient(settings, ctx.usage, cache=ResponseCache(settings.llm_cache_dir))
    rewrites = await rewrites_for(items, client)

    rows = await run_retrieval(ctx, items, configs, rewrites)
    rows.sort(key=lambda r: (r.scores.hit_at_3, r.scores.mrr, r.scores.hit_at_1), reverse=True)
    best = rows[0].config
    # Ablations on the best configuration: what does query rewriting buy us?
    ablation = await run_retrieval(
        ctx, items, [GridConfig(best.chunker, best.embedder, best.rerank, rewrite=False)], rewrites
    )
    ctx.save()

    n = rows[0].scores.n
    lines = [
        "# Retrieval grid" if args.grid else "# Retrieval eval",
        "",
        provisional_note(items),
        "",
        f"{n} answerable golden questions ({args.subset}); relevance = the chunk belongs to an "
        "expected § (see `src/letterlens/evaluation/metrics.py`). Every row uses LLM query "
        f"rewriting unless marked; top {settings.rerank_top_n} chunks are returned. Sorted by "
        "hit@3, then MRR.",
        "",
        "| # | chunker | embedder | reranker | hit@1 | hit@3 | hit@5 | MRR | misses |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows, start=1):
        c, sc = r.config, r.scores
        lines.append(
            f"| {i} | {c.chunker} | {c.embedder} | {'on' if c.rerank else 'off'} | "
            f"{sc.hit_at_1:.2f} | {sc.hit_at_3:.2f} | {sc.hit_at_5:.2f} | {sc.mrr:.2f} | "
            f"{len(r.misses)} |"
        )
    a = ablation[0]
    lines += [
        "",
        "## Ablation: query rewriting",
        "",
        "| configuration | hit@1 | hit@3 | hit@5 | MRR |",
        "|---|---|---|---|---|",
        f"| {best.label} (with rewriting) | {rows[0].scores.hit_at_1:.2f} | "
        f"{rows[0].scores.hit_at_3:.2f} | {rows[0].scores.hit_at_5:.2f} | "
        f"{rows[0].scores.mrr:.2f} |",
        f"| {a.config.label} | {a.scores.hit_at_1:.2f} | {a.scores.hit_at_3:.2f} | "
        f"{a.scores.hit_at_5:.2f} | {a.scores.mrr:.2f} |",
        "",
        "## Misses of the best configuration",
        "",
        ", ".join(rows[0].misses) or "none",
        "",
    ]
    name = "retrieval_grid" if args.grid else "retrieval"
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(
        RESULTS / f"{name}.json",
        {"rows": rows, "ablation": ablation, "provisional": any(not i.reviewed for i in items)},
    )
    print("\n".join(lines[: 12 + min(len(rows), 8)]))
    print(f"wrote {RESULTS / (name + '.md')}")
    return 0


def _answers_markdown(
    title: str, items: Any, cfg: Any, summary: dict[str, Any], rows: Any, *, models: tuple[str, str]
) -> str:

    s = summary
    partial = (
        f"**PARTIAL:** only {s['n']} of {len(items)} questions were evaluated (daily API quota "
        "exhausted); rerun the same command later, finished calls come from the cache."
        if s["n"] < len(items)
        else ""
    )
    out = [
        f"# {title}",
        "",
        provisional_note(items),
        "",
        partial,
        "",
        f"Configuration: {cfg.label}. Generator: `{models[0]}`; judge: `{models[1]}` "
        "(`prompts/judge_answer.v1.md`, scores 1–5). Letter questions use the letter's "
        "ground truth as facts.",
        "",
        "| metric | value |",
        "|---|---|",
        f"| questions | {s['n']} |",
        f"| faithfulness (mean, 1–5) | {_f(s['faithfulness_mean'])} |",
        f"| answer relevance (mean, 1–5) | {_f(s['relevance_mean'])} |",
        f"| hit@3 (answerable) | {_f(s['hit_at_3'])} |",
        f"| citation precision (cited § is an expected §) | {_f(s['citation_precision_mean'])} |",
        "| answerable questions answered without any citation | "
        f"{s['answered_without_citation']} |",
        f"| false refusals (answerable, but said 'not in sources') | {s['false_refusals']} |",
        f"| refusal accuracy (unanswerable questions) | {_f(s['refusal_accuracy'])} |",
        "",
        "| language | n | faithfulness | relevance |",
        "|---|---|---|---|",
    ]
    for lang, v in s["by_lang"].items():
        out.append(f"| {lang} | {v['n']} | {_f(v['faithfulness'])} | {_f(v['relevance'])} |")
    out += ["", "## Lowest-scoring answers", "", "| id | F | R | reason |", "|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r.faithfulness + r.relevance)[:8]:
        reason = r.faithfulness_reason if r.faithfulness <= r.relevance else r.relevance_reason
        out.append(f"| {r.id} | {r.faithfulness} | {r.relevance} | {reason.replace('|', '/')} |")
    return "\n".join(out) + "\n"


async def answers(args: argparse.Namespace) -> int:

    settings = Settings(llm_cache_enabled=True)
    ctx = _rag_context(settings)
    cfg = GridConfig(args.chunker, args.embedder, not args.no_rerank)
    await ensure_index(ctx, cfg.index, cfg.chunker, cfg.embedder)
    cache = ResponseCache(settings.llm_cache_dir)
    gen = LLMClient(settings, ctx.usage, role="dev", cache=cache)
    judge = LLMClient(settings, ctx.usage, role="eval", cache=cache)
    items = load_golden(subset=args.subset, reviewed_only=args.reviewed_only)
    rows = await run_answers(ctx, items, cfg, gen, judge)
    summary = summarise_answers(rows)
    md = _answers_markdown(
        "Answer quality", items, cfg, summary, rows, models=(gen.model_id, judge.model_id)
    )
    (RESULTS / "answers.md").write_text(md, encoding="utf-8")
    write_json(RESULTS / "answers.json", {"config": cfg, "summary": summary, "rows": rows})
    print(md)
    return 0


async def gate(args: argparse.Namespace) -> int:
    """CI eval gate on the 10-question subset.

    record: run with real models locally and store every response in eval/cache/gate/.
    replay: (CI) no models, no network, no API key; fail on any cache miss or if a
            metric falls below eval/thresholds.yaml.
    """

    thresholds = yaml.safe_load(THRESHOLDS.read_text(encoding="utf-8"))
    manifest_path = GATE_CACHE / "manifest.json"
    llm_dir = GATE_CACHE / "llm"
    if args.mode == "record":
        settings = Settings(llm_cache_enabled=True, llm_cache_dir=llm_dir)
        manifest = {
            "llm_model_dev": settings.llm_model_dev,
            "llm_model_eval": settings.llm_model_eval,
            "embed_model_local": settings.embed_model_local,
            "rerank_model": settings.rerank_model,
            "chunker": thresholds["chunker"],
        }
        if args.fresh:  # drop everything, so the committed cache holds exactly this run
            shutil.rmtree(llm_dir, ignore_errors=True)
            for f in ("embeddings.json", "rerank.json"):
                (GATE_CACHE / f).unlink(missing_ok=True)
        # Without --fresh, already recorded responses are reused and only gaps are
        # filled: an interrupted recording (e.g. free-tier daily quota) resumes cheaply.
    else:
        if not manifest_path.is_file():
            print(
                "EVAL GATE: no recording found (eval/cache/gate/manifest.json). Run "
                "`make eval-gate-record` locally and commit eval/cache/gate/.",
                file=sys.stderr,
            )
            return 1
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        settings = Settings(
            llm_cache_enabled=True,
            llm_cache_dir=llm_dir,
            llm_provider="gemini",
            offline_mode=False,
            llm_model_dev=manifest["llm_model_dev"],
            llm_model_eval=manifest["llm_model_eval"],
            embed_model_local=manifest["embed_model_local"],
            rerank_model=manifest["rerank_model"],
        )

    # Gate recordings (record AND replay) live in eval/cache/gate/, which is committed.
    ctx = _rag_context(settings, mode=args.mode, cache_dir=GATE_CACHE)
    ctx.exact_search = True  # CI rebuilds the index; HNSW could differ at the margin
    cfg = GridConfig(manifest["chunker"], "local", True)
    gate_index = f"gate_{cfg.chunker}"
    ctx.store.drop_index(gate_index)  # rebuilt every time, so its embeddings are (re)recorded

    gcfg = GridConfig(cfg.chunker, "local", True, index_name=gate_index)
    replay = args.mode == "replay"
    cache = ResponseCache(llm_dir)
    gen = LLMClient(settings, ctx.usage, role="dev", cache=cache, cache_only=replay)
    judge = LLMClient(settings, ctx.usage, role="eval", cache=cache, cache_only=replay)
    items = load_golden(subset="ci")
    try:
        await ensure_index(ctx, gate_index, cfg.chunker, "local")
        rows = await run_answers(ctx, items, gcfg, gen, judge)
    except CacheMissError as exc:
        print(
            f"EVAL GATE: cache miss ({exc}).\nSomething that feeds the eval changed (prompt, "
            "chunking, corpus, models). Run `make eval-gate-record` locally, check the numbers "
            "and commit eval/cache/gate/.",
            file=sys.stderr,
        )
        return 1
    finally:
        ctx.save()

    summary = summarise_answers(rows)
    if len(rows) < len(items):
        print(
            f"EVAL GATE: only {len(rows)} of {len(items)} items evaluated (quota).", file=sys.stderr
        )
        return 1
    if args.mode == "record":  # only a complete recording gets a manifest (= replayable)
        removed = cache.prune() + ctx.prune()
        print(f"pruned {removed} cache entries not used by this recording")
        GATE_CACHE.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    checks = {
        "hit_at_3": (summary["hit_at_3"], thresholds["hit_at_3"]),
        "faithfulness_mean": (summary["faithfulness_mean"], thresholds["faithfulness_mean"]),
    }
    failed = [k for k, (v, t) in checks.items() if v is None or v < t]
    md = _answers_markdown(
        f"Eval gate ({args.mode})",
        items,
        gcfg,
        summary,
        rows,
        models=(gen.model_id, judge.model_id),
    )
    md += "\n## Gate\n\n| metric | value | threshold | |\n|---|---|---|---|\n" + "".join(
        f"| {k} | {_f(v)} | {t} | {'❌' if k in failed else '✅'} |\n"
        for k, (v, t) in checks.items()
    )
    (RESULTS / "gate.md").write_text(md, encoding="utf-8")
    write_json(RESULTS / "gate.json", {"summary": summary, "checks": checks, "failed": failed})
    for k, (v, t) in checks.items():
        print(f"{k}: {_f(v)} (threshold {t}) {'FAIL' if k in failed else 'ok'}")
    return 1 if failed else 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "httpx2", "google_genai", "openai", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description="LetterLens evaluations")
    sub = parser.add_subparsers(dest="suite", required=True)
    ex = sub.add_parser("extraction", help="field accuracy of letter extraction per provider")
    ex.add_argument("--providers", type=lambda s: s.split(","), default=["gemini", "ollama"])
    ex.add_argument("--limit", type=int, default=None)
    ex.add_argument("--no-cache", action="store_true")
    ex.add_argument("--guarded", action="store_true", help="Phase 5 input guardrails first")

    rt = sub.add_parser("retrieval", help="hit@k / MRR on the golden set")
    rt.add_argument("--grid", action="store_true", help="chunker x size x reranker x embedder")
    rt.add_argument("--subset", choices=["all", "ci"], default="all")
    rt.add_argument("--reviewed-only", action="store_true")

    an = sub.add_parser("answers", help="generation + LLM judge + citation checks")
    an.add_argument("--chunker", default="section_1600")
    an.add_argument("--embedder", choices=["local", "gemini"], default="local")
    an.add_argument("--no-rerank", action="store_true")
    an.add_argument("--subset", choices=["all", "ci"], default="all")
    an.add_argument("--reviewed-only", action="store_true")

    gt = sub.add_parser("gate", help="CI eval gate on the 10-question subset")
    gt.add_argument("--mode", choices=["record", "replay"], default="replay")
    gt.add_argument("--fresh", action="store_true", help="record: discard existing recordings")

    args = parser.parse_args()
    if args.suite in ("answers", "retrieval") or (args.suite == "gate" and args.mode == "record"):
        tracing.configure(Settings())  # no-op without Langfuse keys
    suites = {"extraction": extraction, "retrieval": retrieval, "answers": answers, "gate": gate}
    try:
        return asyncio.run(suites[args.suite](args))
    finally:
        tracing.flush()


if __name__ == "__main__":
    sys.exit(main())
