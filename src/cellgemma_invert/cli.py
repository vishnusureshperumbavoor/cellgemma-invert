"""Command line entry point: plan, screen, report."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .candidates import load_candidates, write_csv
from .cost import CostModel, estimate
from .report import write_protocol
from .search import ScreenConfig, load_results, screen
from .types import Baseline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cellgemma-invert",
        description="Rank perturbations by their predicted effect on a target gene.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="estimate wall-clock before spending GPU time")
    _add_cost_args(plan)
    plan.add_argument("--candidates", required=True, type=Path)
    plan.add_argument("--json", action="store_true")

    run = subparsers.add_parser("screen", help="run the two-phase inverse screen")
    run.add_argument("--target", required=True, help="gene symbol, e.g. GPNMB")
    run.add_argument("--candidates", required=True, type=Path)
    run.add_argument("--out", required=True, type=Path, help="output directory")
    run.add_argument("--direction", choices=("up", "down"), default="up")
    run.add_argument("--scorer", choices=("cellgemma", "http", "mock"), default="cellgemma")
    run.add_argument("--dataset", default="tahoe", help="ExpressionDecoder name")
    run.add_argument("--base-url", default=None, help="OpenAI-compatible server, e.g. http://gpu:8000")
    run.add_argument("--model", default="google/cellgemma-e4b", help="served model name (http scorer)")
    run.add_argument("--api-key", default=None)
    run.add_argument("--cell-idx", type=int, default=0, help="index into controls_sample.json")
    run.add_argument("--controls", type=Path, default=None, help="local controls_sample.json")
    run.add_argument("--mock-effects", type=Path, default=None, help="JSON effects map for --scorer mock")
    run.add_argument("--no-decoder", action="store_true", help="rank mode: no ExpressionDecoder")
    run.add_argument("--device", default=None, help="device_map value, e.g. cuda:0")
    run.add_argument("--samples", type=int, default=3)
    run.add_argument("--batch-size", type=int, default=8)
    run.add_argument("--coarse-tokens", type=int, default=256)
    run.add_argument("--fine-tokens", type=int, default=8192)
    run.add_argument("--keep-fraction", type=float, default=0.15)
    run.add_argument("--min-keep", type=int, default=25)
    run.add_argument("--min-effect", type=float, default=None)
    run.add_argument("--top", type=int, default=25)

    report = subparsers.add_parser("report", help="re-render CSV and protocol from a finished run")
    report.add_argument("--scores", required=True, type=Path, help="path to scores.jsonl")
    report.add_argument("--target", required=True)
    report.add_argument("--direction", choices=("up", "down"), default="up")
    report.add_argument("--dataset", default="tahoe")
    report.add_argument("--out", required=True, type=Path)
    report.add_argument("--top", type=int, default=25)

    args = parser.parse_args(argv)
    if args.command == "plan":
        return _cmd_plan(args)
    if args.command == "screen":
        return _cmd_screen(args)
    return _cmd_report(args)


# ------------------------------------------------------------------------- plan


def _add_cost_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--keep-fraction", type=float, default=0.15)
    parser.add_argument("--min-keep", type=int, default=25)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-tokens", type=int, default=2100)
    parser.add_argument("--coarse-tokens", type=int, default=256)
    parser.add_argument("--fine-tokens", type=int, default=8192)
    parser.add_argument("--prefill-tps", type=float, default=8000.0)
    parser.add_argument("--decode-tps", type=float, default=105.0)


def _cmd_plan(args) -> int:
    candidates = load_candidates(args.candidates)
    estimate_result = estimate(
        len(candidates),
        keep_fraction=args.keep_fraction,
        min_keep=args.min_keep,
        samples=args.samples,
        prompt_tokens=args.prompt_tokens,
        coarse_tokens=args.coarse_tokens,
        fine_tokens=args.fine_tokens,
        cost=CostModel(
            batch_size=args.batch_size,
            prefill_tokens_per_sec=args.prefill_tps,
            decode_tokens_per_sec=args.decode_tps,
        ),
    )
    if args.json:
        print(json.dumps(estimate_result.as_dict(), indent=2))
    else:
        print(f"candidates:        {estimate_result.candidates}")
        print(f"survivors:         {estimate_result.survivors} x {estimate_result.samples} samples")
        print(f"prompt tokens:     {estimate_result.prompt_tokens}")
        print(f"coarse / fine:     {estimate_result.coarse_tokens} / {estimate_result.fine_tokens} tokens")
        print(f"estimated wall:    {estimate_result.summary()}")
        print("", file=sys.stderr)
        print(
            "Estimates come from --prefill-tps/--decode-tps. Time one batch on your "
            "own GPU and pass the measured numbers; decay in decode throughput after "
            "a few thousand tokens is real.",
            file=sys.stderr,
        )
    return 0


# ----------------------------------------------------------------------- screen


def _cmd_screen(args) -> int:
    candidates = load_candidates(args.candidates)
    if not candidates:
        print("no candidates", file=sys.stderr)
        return 2

    if args.scorer == "mock":
        effects = (
            json.loads(args.mock_effects.read_text(encoding="utf-8"))
            if args.mock_effects
            else {}
        )
        from .scorers import MockScorer

        scorer = MockScorer(effects)
        baseline = _mock_baseline(effects)
    elif args.scorer == "http":
        if not args.base_url:
            print("--scorer http needs --base-url", file=sys.stderr)
            return 2
        from .http_scorer import HttpScorer

        scorer = HttpScorer(
            args.base_url,
            args.model,
            api_key=args.api_key,
            dataset=None if args.no_decoder else args.dataset,
        )
        baseline = _real_baseline(args)
    else:
        from .cellgemma_scorer import CellGemmaScorer

        scorer = CellGemmaScorer(
            args.dataset, use_decoder=not args.no_decoder, device=args.device
        )
        baseline = _real_baseline(args)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = ScreenConfig(
        target=args.target,
        direction=args.direction,
        samples=args.samples,
        batch_size=args.batch_size,
        coarse_tokens=args.coarse_tokens,
        fine_tokens=args.fine_tokens,
        keep_fraction=args.keep_fraction,
        min_keep=args.min_keep,
        min_effect=args.min_effect,
        cache=out / "scores.jsonl",
    )

    errors: list[dict] = []
    started = time.time()
    results = screen(
        scorer, baseline, candidates, cfg, progress=_progress, errors=errors
    )
    elapsed = time.time() - started

    write_csv(out / "ranked.csv", results)
    write_protocol(
        out / "protocol.md",
        results,
        target=args.target,
        direction=args.direction,
        dataset=args.dataset,
        top=args.top,
    )
    if errors:
        (out / "errors.jsonl").write_text(
            "\n".join(json.dumps(e) for e in errors) + "\n", encoding="utf-8"
        )

    print(f"scored {len(results)} candidates in {elapsed:.0f}s -> {out}", file=sys.stderr)
    if not results:
        print(
            "no candidate moved the target; loosen --min-effect or check the decoder",
            file=sys.stderr,
        )
        return 0
    for rank, result in enumerate(results[: min(args.top, 10)], start=1):
        p = result.perturbation
        print(
            f"{rank:2d}. {p.id:<24} {p.name[:28]:<28} "
            f"score {result.score:+.3f}  stability {result.stability:.0%}"
        )
    return 0


def _cmd_report(args) -> int:
    results = load_results(args.scores, args.target, args.direction)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "ranked.csv", results)
    write_protocol(
        out / "protocol.md",
        results,
        target=args.target,
        direction=args.direction,
        dataset=args.dataset,
        top=args.top,
    )
    print(f"re-rendered {len(results)} results -> {out}", file=sys.stderr)
    return 0


# ---------------------------------------------------------------------- helpers


def _progress(phase: str, done: int, total: int) -> None:
    if total == 0:
        return
    if done == total or done % 100 == 0:
        print(f"[{phase}] {done}/{total}", file=sys.stderr)


def _mock_baseline(effects: dict) -> Baseline:
    genes = sorted({gene for per_gene in effects.values() for gene in per_gene}) or ["GPNMB"]
    return Baseline(dataset="mock", genes=genes, control=[1.0] * len(genes))


def _real_baseline(args) -> Baseline:
    if args.controls is not None:
        controls = json.loads(Path(args.controls).read_text(encoding="utf-8"))
    else:
        from huggingface_hub import hf_hub_download

        from .cellgemma_scorer import MODEL_ID

        path = hf_hub_download(MODEL_ID, "controls_sample.json")
        controls = json.loads(Path(path).read_text(encoding="utf-8"))
    return Baseline.from_controls(controls, args.dataset, args.cell_idx)


if __name__ == "__main__":
    raise SystemExit(main())
