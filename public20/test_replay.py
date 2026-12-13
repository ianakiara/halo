"""Offline tests. No model, dataset, installed dependencies or GPU required."""
import argparse
import json
from pathlib import Path
import random
import sys
import types
import unittest
from unittest.mock import Mock, patch

import common
import evaluate
import extract
import train


def fixture(n):
    return [{"text": f"Example {i}", "label": common.LABELS[i % 5]} for i in range(n)]


class StandIn:
    def __init__(self):
        self.batches = []

    def classify(self, texts):
        ids = [int(text.split()[-1]) for text in texts]
        self.batches.append(ids)
        return [[common.LABELS[i % 5]] for i in ids]


class PublicReplay(unittest.TestCase):
    def test_source_and_recipe(self):
        data = extract.source()
        extract.check_ids(*([r["id"] for r in data[s]] for s in ("train", "development")))
        self.assertEqual(data["filename"], "all/train-00000-of-00001.parquet")
        self.assertEqual(common.digest(common.ROOT / "recipe.yaml"),
                         "b3be273822892a57c23f9908e728b1c4b0978e7258714eea62c9e336f13e96bf")

    def test_wrong_bytes_rejected_before_parsing(self):
        with self.assertRaisesRegex(ValueError, "pinned public"):
            extract.read_source(common.ROOT / "recipe.yaml", extract.source())

    def test_split_overlap(self):
        with self.assertRaisesRegex(ValueError, "Repeated"):
            extract.check_ids(list(range(20)), list(range(19, 79)))

    def test_ambiguous_teacher(self):
        record = {"state": json.dumps({"thread": [{"role": "customer", "text": "Hi"}]}),
                  "gold": json.dumps({"category": {"probabilities": {"billing": .5, "refund": .5}}})}
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            extract.render(record)

    def test_text_transformation(self):
        record = {"state": json.dumps({"thread": [{"role": "customer", "text": " Help "},
                                                   {"role": "agent", "text": " What happened? "}]}),
                  "gold": json.dumps({"category": {"probabilities": {"billing": .6, "refund": .4}}})}
        self.assertEqual(extract.render(record), {"label": "billing", "text": "Customer: Help\nSupport: What happened?"})

    def test_fresh_input_and_any_seed(self):
        for count, seed in [(1, -1), (7, 999), (60, 17), (60, 29), (60, 43), (73, 8675309)]:
            rows = fixture(count)
            model = StandIn()
            result = evaluate.score(model, evaluate.validate(rows), seed)
            order = list(range(count))
            random.Random(seed).shuffle(order)
            self.assertEqual(model.batches, [order[i:i + 6] for i in range(0, count, 6)])
            self.assertEqual(result["predictions"], [r["label"] for r in rows])
            self.assertEqual(result["correct"], count)
            self.assertEqual(result["accuracy"], 1)

    def test_fresh_jsonl_does_not_open_the_development_set(self):
        data = extract.lines(fixture(7))
        args = argparse.Namespace(data=Mock(read_bytes=lambda: data), parquet=None)
        with patch("evaluate.build", side_effect=AssertionError("Unexpected development access")):
            rows, digest, split = evaluate.dataset(args)
        self.assertEqual((len(rows), digest, split), (7, common.sha(data), "provided"))

    def test_malformed_input(self):
        for rows in ([], [{}], [{"text": "", "label": "account"}],
                     [{"text": "msg", "label": "unknown"}],
                     [{"text": "<|im_start|>", "label": "technical"}]):
            with self.assertRaises(ValueError):
                evaluate.validate(rows)

    def test_missing_predictions(self):
        with self.assertRaisesRegex(ValueError, "count"):
            evaluate.score(Mock(classify=lambda texts: []), fixture(7), 0)

    def test_local_and_base(self):
        self.assertIsNone(common.adapter_path("base", None, False))
        self.assertEqual(common.adapter_path(str(common.ROOT), None, False), common.ROOT)
        with self.assertRaisesRegex(ValueError, "fixed"):
            common.adapter_path("base", common.REV, False)

    def test_public_adapter_is_pinned_and_anonymous(self):
        def fake(**request):
            return str(Path("snapshot") / request["filename"])
        hub = types.SimpleNamespace(hf_hub_download=Mock(side_effect=fake))
        with patch.dict(sys.modules, huggingface_hub=hub):
            with self.assertRaisesRegex(ValueError, "pinned"):
                common.adapter_path("org/model", "main", True)
            self.assertFalse(hub.hf_hub_download.called)
            for online in (True, False):
                hub.hf_hub_download.reset_mock()
                path = common.adapter_path("org/model", "a" * 40, online)
                self.assertEqual(path, Path("snapshot"))
                calls = [c.kwargs for c in hub.hf_hub_download.call_args_list]
                self.assertEqual([c["filename"] for c in calls], ["adapter_config.json", "adapter_model.safetensors"])
                self.assertTrue(all(c["token"] is False and c["revision"] == "a" * 40 and
                                    c["local_files_only"] == (not online) for c in calls))

    def test_unlabeled_and_single_thread(self):
        mock_torch = Mock()
        scorer = Mock(classify=lambda messages: [list(common.LABELS)])
        with patch.dict(sys.modules, torch=mock_torch), patch.dict("os.environ", {}), \
                patch("evaluate.model_snapshot", return_value=Path("snapshot")), \
                patch("evaluate.WordModel", return_value=scorer) as model, \
                patch("evaluate.dataset", side_effect=AssertionError("Unexpected access")), \
                patch("builtins.print") as output, patch.object(sys, "argv", [
                    "evaluate.py", "--cached", "--device", "cpu", "--model", "base", "--text", "Help"]):
            evaluate.main()
            mock_torch.set_num_threads.assert_called_once_with(1)
            mock_torch.set_num_interop_threads.assert_called_once_with(1)
            model.assert_called_once_with(None, device="cpu", source="snapshot")
            result = json.loads(output.call_args.args[0])
            self.assertEqual(result["prediction"], common.LABELS[0])
            self.assertNotIn("correct", result)

    def test_wrong_stock(self):
        with self.assertRaisesRegex(ValueError, "stock"):
            train.check_stock(common.ROOT / "not-halo")


if __name__ == "__main__":
    unittest.main()
