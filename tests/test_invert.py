from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cellgemma_invert import (  # noqa: E402
    Baseline,
    Objective,
    Perturbation,
    ScreenConfig,
    load_results,
    screen,
)
from cellgemma_invert.candidates import load_candidates, write_csv  # noqa: E402
from cellgemma_invert.cost import estimate  # noqa: E402
from cellgemma_invert.report import write_protocol  # noqa: E402
from cellgemma_invert.scorers import MockScorer  # noqa: E402
from cellgemma_invert.types import Prediction  # noqa: E402


def drug(pid: str, concentration: float = 0.5) -> Perturbation:
    return Perturbation(
        id=pid, kind="drug", name=pid.title(), smiles="CCO", concentration_uM=concentration
    )


def baseline() -> Baseline:
    return Baseline(dataset="mock", genes=["GPNMB", "MYC", "MITF"], control=[1.0, 1.0, 1.0])


class TestPerturbationRendering(unittest.TestCase):
    def test_drug_uses_training_field_format(self):
        self.assertEqual(
            drug("panobinostat").prompt_text(),
            "Drug name: Panobinostat\nDrug SMILES: CCO\nConcentration: 0.5 uM",
        )

    def test_drug_requires_smiles(self):
        with self.assertRaises(ValueError):
            Perturbation("x", "drug", "X", concentration_uM=1.0).prompt_text()

    def test_crispr_uses_kg_sentence(self):
        p = Perturbation("myc", "crispr", "MYC", kg_sentence="MYC is a bHLH transcription factor.")
        self.assertEqual(p.prompt_text(), "Gene knockdown: MYC is a bHLH transcription factor.")

    def test_cytokine_prefixes_gene_symbol(self):
        p = Perturbation("ifng", "cytokine", "IFNG", kg_sentence="IFNG encodes interferon gamma.")
        self.assertEqual(p.prompt_text(), "IFNG IFNG encodes interferon gamma.")


class TestObjective(unittest.TestCase):
    def test_rank_mode_scores_first_gene_highest(self):
        first = Prediction(up=["GPNMB", "MYC"])
        second = Prediction(up=["MYC", "GPNMB"])
        obj = Objective("GPNMB", "up")
        self.assertGreater(obj.score(first, "rank"), obj.score(second, "rank"))

    def test_opposite_direction_is_negative_evidence(self):
        pred = Prediction(down=["GPNMB"])
        self.assertLess(Objective("GPNMB", "up").score(pred, "rank"), 0)

    def test_decoder_mode_falls_back_to_mean_shift(self):
        pred = Prediction(up=[], down=[], lfc={}, mean_shift={"GPNMB": 0.42})
        self.assertAlmostEqual(Objective("GPNMB", "up").score(pred, "decoder"), 0.42)

    def test_decoder_beats_mean_shift_when_gene_moves(self):
        pred = Prediction(lfc={"GPNMB": 1.5}, mean_shift={"GPNMB": 0.2})
        self.assertAlmostEqual(Objective("GPNMB", "up").score(pred, "decoder"), 1.5)


class TestScreen(unittest.TestCase):
    def test_ranks_upregulator_first(self):
        scorer = MockScorer(
            {"a": {"GPNMB": 2.0}, "b": {"GPNMB": 0.4}, "c": {"GPNMB": -1.0}}
        )
        cfg = ScreenConfig(target="GPNMB", direction="up", min_keep=3)
        results = screen(scorer, baseline(), [drug("a"), drug("b"), drug("c")], cfg)
        self.assertEqual([r.perturbation.id for r in results], ["a", "b", "c"])
        self.assertAlmostEqual(results[0].score, 2.0)
        self.assertEqual(results[0].stability, 1.0)

    def test_down_direction_inverts_the_ranking(self):
        scorer = MockScorer(
            {"a": {"GPNMB": 2.0}, "b": {"GPNMB": 0.4}, "c": {"GPNMB": -1.0}}
        )
        cfg = ScreenConfig(target="GPNMB", direction="down", min_keep=3)
        results = screen(scorer, baseline(), [drug("a"), drug("b"), drug("c")], cfg)
        self.assertEqual(results[0].perturbation.id, "c")
        self.assertAlmostEqual(results[0].score, 1.0)

    def test_coarse_phase_prunes_before_fine(self):
        effects = {f"p{i}": {"GPNMB": i / 100.0} for i in range(60)}
        effects["winner"] = {"GPNMB": 9.0}
        candidates = [drug(f"p{i}") for i in range(60)] + [drug("winner")]
        cfg = ScreenConfig(
            target="GPNMB", keep_fraction=0.1, min_keep=5, batch_size=8
        )
        results = screen(MockScorer(effects), baseline(), candidates, cfg)
        self.assertEqual(len(results), 7)  # ceil(10% of 61), above min_keep
        self.assertEqual(results[0].perturbation.id, "winner")

    def test_resume_reuses_cache_instead_of_rescoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "scores.jsonl"
            cfg = ScreenConfig(target="GPNMB", min_keep=1, keep_fraction=1.0, cache=cache)
            candidates = [drug("a"), drug("b")]

            first = screen(MockScorer({"a": {"GPNMB": 2.0}, "b": {"GPNMB": 0.1}}),
                           baseline(), candidates, cfg)
            flipped = screen(MockScorer({"a": {"GPNMB": -5.0}, "b": {"GPNMB": 3.0}}),
                             baseline(), candidates, cfg)

            self.assertEqual([r.perturbation.id for r in first], ["a", "b"])
            self.assertEqual([r.perturbation.id for r in flipped], ["a", "b"])
            self.assertAlmostEqual(flipped[0].score, 2.0)  # cached, not re-run

    def test_a_single_failing_candidate_does_not_kill_the_run(self):
        class Flaky(MockScorer):
            def score_batch(self, baseline, perturbations, *, max_new_tokens, samples):
                if any(p.id == "boom" for p in perturbations):
                    raise RuntimeError("CUDA out of memory")
                return super().score_batch(
                    baseline, perturbations, max_new_tokens=max_new_tokens, samples=samples
                )

        scorer = Flaky({"good": {"GPNMB": 1.0}})
        cfg = ScreenConfig(target="GPNMB", min_keep=1, batch_size=4)
        errors: list[dict] = []
        results = screen(
            scorer,
            baseline(),
            [drug("boom"), drug("good")],
            cfg,
            errors=errors,
        )
        self.assertEqual([e["id"] for e in errors], ["boom"])
        self.assertEqual([r.perturbation.id for r in results], ["good"])

    def test_min_effect_filters_non_movers(self):
        scorer = MockScorer({"a": {"GPNMB": 1.0}, "b": {}})
        cfg = ScreenConfig(target="GPNMB", min_keep=2, min_effect=0.0)
        results = screen(scorer, baseline(), [drug("a"), drug("b")], cfg)
        self.assertEqual([r.perturbation.id for r in results], ["a"])


class TestCandidatesAndReports(unittest.TestCase):
    def test_loads_example_csv(self):
        candidates = load_candidates(ROOT / "examples" / "compounds.csv")
        self.assertEqual(len(candidates), 4)
        self.assertIn("panobinostat", [c.id for c in candidates])

    def test_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.csv"
            path.write_text("id,kind,name,smiles,concentration_uM\na,drug,A,CCO,1\na,drug,A,CCO,1\n")
            with self.assertRaises(ValueError):
                load_candidates(path)

    def test_report_artifacts(self):
        scorer = MockScorer({"a": {"GPNMB": 2.0}})
        results = screen(scorer, baseline(), [drug("a")], ScreenConfig(target="GPNMB"))
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = write_csv(Path(tmp) / "ranked.csv", results)
            md_path = write_protocol(
                Path(tmp) / "protocol.md", results,
                target="GPNMB", direction="up", dataset="tahoe",
            )
            text = csv_path.read_text()
            self.assertIn("rank,id,name", text)
            self.assertIn("A", text)
            self.assertIn("Research use only", md_path.read_text())

    def test_load_results_reads_fine_phase(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "scores.jsonl"
            cfg = ScreenConfig(target="GPNMB", min_keep=2, cache=cache)
            screen(MockScorer({"a": {"GPNMB": 1.0}, "b": {"GPNMB": 0.2}}),
                   baseline(), [drug("a"), drug("b")], cfg)
            rows = load_results(cache, "GPNMB", "up")
            self.assertEqual([r.perturbation.id for r in rows], ["a", "b"])

    def test_second_objective_does_not_reuse_first_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "scores.jsonl"
            scorer = MockScorer({"a": {"GPNMB": 1.0, "MYC": -1.0}})
            candidates = [drug("a")]
            screen(scorer, baseline(), candidates,
                   ScreenConfig(target="GPNMB", min_keep=1, cache=cache))
            mine = load_results(cache, "MYC", "down")
            self.assertEqual(mine, [])


class TestImports(unittest.TestCase):
    def test_package_import_stays_torch_free(self):
        """The search layer must import on a host with no torch at all."""
        import os
        import subprocess

        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        out = subprocess.run(
            [sys.executable, "-c", "import cellgemma_invert, sys; print('torch' in sys.modules)"],
            env=env, capture_output=True, text=True, check=True,
        )
        self.assertEqual(out.stdout.strip(), "False", out.stderr)


class TestCost(unittest.TestCase):
    def test_more_candidates_cost_more(self):
        small = estimate(100)
        large = estimate(10_000)
        self.assertLess(small.total_seconds, large.total_seconds)

    def test_pruning_keeps_fine_phase_bounded(self):
        result = estimate(35_000, keep_fraction=0.05, samples=3)
        self.assertEqual(result.survivors, 1750)
        self.assertLess(result.fine_seconds, result.coarse_seconds * 10)

    def test_summary_is_readable(self):
        self.assertIn("candidates", estimate(35_000).summary())


if __name__ == "__main__":
    unittest.main()
