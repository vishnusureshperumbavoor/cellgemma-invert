from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cellgemma_invert.http_scorer import HttpScorer  # noqa: E402
from cellgemma_invert.prompting import (  # noqa: E402
    parse_gene_lists,
    prepare_baseline,
    top_genes_text,
    wrap_turn,
)
from cellgemma_invert.types import Baseline, Perturbation  # noqa: E402

INDEX = {"GPNMB": 0, "MYC": 1, "MITF": 2}


def baseline() -> Baseline:
    return Baseline(dataset="test", genes=["GPNMB", "MYC", "MITF"], control=[2.0, 3.0, 0.0])


def drug(pid: str, name: str = "A") -> Perturbation:
    return Perturbation(id=pid, kind="drug", name=name, smiles="CCO", concentration_uM=1.0)


class TestPrompting(unittest.TestCase):
    def test_source_ranks_by_expression_and_drops_zeros(self):
        prepared = prepare_baseline(baseline(), None)
        self.assertEqual(prepared["source"], "MYC GPNMB")

    def test_mean_shift_moves_the_mean_global_section(self):
        prepared = prepare_baseline(baseline(), {"GPNMB": 5.0})
        self.assertEqual(prepared["mean_expr"][0], 7.0)
        self.assertEqual(prepared["mean_shift"]["GPNMB"], 5.0)
        self.assertTrue(prepared["mean_global"].startswith("GPNMB"))

    def test_top_genes_is_stable_and_orders_descending(self):
        self.assertEqual(top_genes_text([0.5, 3.0, 0.0, 1.0], ["A", "B", "C", "D"]), "B D A")

    def test_parse_dedupes_and_filters_unknown(self):
        up, down = parse_gene_lists("+GPNMB +GPNMB -MYC -NOTAGENE", INDEX)
        self.assertEqual(up, ["GPNMB"])
        self.assertEqual(down, ["MYC"])

    def test_turn_wrapping_matches_the_model_card(self):
        self.assertEqual(wrap_turn("hi"), "<bos><|turn>user\nhi<turn|>\n<|turn>model\n")


class _Stub(BaseHTTPRequestHandler):
    received: list[tuple[str, dict]] = []

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        type(self).received.append((self.path, body))
        texts = [
            "+GPNMB -MYC" if "Drug name: A" in prompt else "-GPNMB"
            for prompt in body["prompt"]
        ]
        payload = json.dumps(
            {"choices": [{"text": text} for text in texts]}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args) -> None:
        return None


class TestHttpScorer(unittest.TestCase):
    def setUp(self) -> None:
        _Stub.received = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_posts_openai_completions_and_parses_gene_lists(self):
        scorer = HttpScorer(self.url, "test-model")
        out = scorer.score_batch(baseline(), [drug("a")], max_new_tokens=64, samples=2)

        self.assertEqual(len(out), 1)
        self.assertEqual(len(out[0].samples), 2)
        self.assertEqual(out[0].samples[0].up, ["GPNMB"])
        self.assertEqual(out[0].samples[0].down, ["MYC"])

        path, body = _Stub.received[0]
        self.assertEqual(path, "/v1/completions")
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(body["max_tokens"], 64)
        self.assertAlmostEqual(body["temperature"], 0.7)
        self.assertTrue(body["prompt"][0].startswith("<bos><|turn>user\nExamine"))

    def test_batches_prompts_and_keeps_order(self):
        scorer = HttpScorer(self.url)
        out = scorer.score_batch(
            baseline(), [drug("a", "A"), drug("b", "B")], samples=1
        )
        self.assertEqual(len(_Stub.received), 1)
        self.assertEqual(len(_Stub.received[0][1]["prompt"]), 2)
        self.assertEqual(out[0].samples[0].up, ["GPNMB"])  # A up
        self.assertEqual(out[1].samples[0].up, [])          # B down only
        self.assertEqual(out[1].samples[0].down, ["GPNMB"])

    def test_trailing_v1_is_not_doubled(self):
        scorer = HttpScorer(self.url + "/v1")
        scorer.score_batch(baseline(), [drug("a")], samples=1)
        self.assertEqual(_Stub.received[0][0], "/v1/completions")

    def test_unreachable_server_is_a_runtime_error(self):
        scorer = HttpScorer("http://127.0.0.1:1", timeout=5)
        with self.assertRaises(RuntimeError):
            scorer.score_batch(baseline(), [drug("a")], samples=1)


if __name__ == "__main__":
    unittest.main()
