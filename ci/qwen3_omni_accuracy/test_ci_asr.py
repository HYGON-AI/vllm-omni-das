# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""CPU-only tests for CI failure gates and the shared sampling/scoring manifest."""

import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import run_ci_asr as ci
import run_vllm_omni_eval as evaluator
import score_asr
import yaml
from prepare_wenetspeech import select_segments


class AccuracyGateTests(unittest.TestCase):
    def test_runtime_plugins_are_loaded_before_omni_construction(self):
        events = []
        transformers = types.ModuleType("transformers")
        transformers.Qwen3OmniMoeProcessor = types.SimpleNamespace(from_pretrained=lambda _: object())
        vllm = types.ModuleType("vllm")
        vllm.SamplingParams = object
        omni_module = types.ModuleType("vllm_omni")
        plugins = types.ModuleType("vllm_omni.plugins")
        plugins.load_omni_general_plugins = lambda: events.append("plugins")

        def create_omni(**kwargs):
            self.assertEqual(events, ["plugins"], "HCU runtime must be active before Omni builds ParallelConfig")
            self.assertEqual(kwargs["init_timeout"], 7201)
            self.assertEqual(kwargs["stage_init_timeout"], 5401)
            events.append("omni")
            return types.SimpleNamespace(close=lambda: events.append("close"))

        omni_module.Omni = create_omni
        modules = {
            "transformers": transformers,
            "vllm": vllm,
            "vllm_omni": omni_module,
            "vllm_omni.plugins": plugins,
        }
        args = [
            "--manifest",
            str(self.root / "manifest.jsonl"),
            "--data-root",
            str(self.root),
            "--output",
            str(self.root / "predictions.jsonl"),
            "--error-log",
            str(self.errors),
            "--deploy-config",
            str(self.root / "deploy.yaml"),
            "--init-timeout",
            "7201",
            "--stage-init-timeout",
            "5401",
        ]
        with (
            patch.dict("sys.modules", modules),
            patch.object(evaluator, "load_manifest", return_value=[{"id": "a"}]),
            patch.object(evaluator, "run_batches"),
        ):
            self.assertEqual(evaluator.main(args), 0)
        self.assertEqual(events, ["plugins", "omni", "close"])

    def test_explicit_asr_sampling_matches_stage_defaults(self):
        stage = yaml.safe_load(Path(__file__).with_name("qwen3_omni_thinker_tp2_eval.yaml").read_text(encoding="utf-8"))
        expected = stage["stages"][0]["default_sampling_params"]
        self.assertEqual(evaluator.task_sampling("asr_zh"), expected)
        self.assertEqual(evaluator.task_sampling("asr_en"), expected)

    def test_raw_preparation_selects_same_ids_as_manifest_sampling(self):
        import random

        data = {
            "audios": [
                {
                    "path": "audio.opus",
                    "segments": [
                        {"sid": str(i), "subsets": [split]} for i in range(10) for split in ("TEST_NET", "TEST_MEETING")
                    ],
                }
            ]
        }
        selected = select_segments(data, 3, 1234)
        expected = random.Random(1234).sample([str(i) for i in range(10)], 3)
        for rows in selected.values():
            self.assertEqual([segment["sid"] for _, segment in rows], expected)
        with self.assertRaises(ValueError):
            select_segments(data, 11, 1234)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.errors = self.root / "errors.jsonl"
        self.rows = [{"id": "a", "reference": "hello"}]
        self.predictions = [{"id": "a", "status": "ok", "raw_output": "hello"}]

    def test_exact_threshold_passes(self):
        ci.validate_predictions(self.rows, self.predictions, self.errors)
        ci.check_score(score_asr.score(self.rows, self.predictions), 0)

    def test_calibration_records_high_cer_but_rejects_invalid_results(self):
        result = score_asr.score(self.rows, self.predictions)
        result["asr_zh"]["overall"]["cer"] = 2.0
        ci.check_score(result, None)
        for changes in ({"cer": float("nan")}, {"missing": 1}, {"predicted": 0}, {"reference_chars": 0}):
            broken = json.loads(json.dumps(result))
            broken["asr_zh"]["overall"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                ci.check_score(broken, None)

    def test_incomplete_or_invalid_predictions_fail(self):
        for rows, predictions in [
            ([], self.predictions),
            (self.rows, []),
            (self.rows, self.predictions * 2),
            (self.rows * 2, self.predictions),
            (self.rows, [dict(self.predictions[0], id="extra")]),
            (self.rows, [dict(self.predictions[0], status="error")]),
            (self.rows, [dict(self.predictions[0], raw_output=None)]),
        ]:
            with self.subTest(rows=rows, predictions=predictions), self.assertRaises(ValueError):
                ci.validate_predictions(rows, predictions, self.errors)

    def test_error_log_fails(self):
        self.errors.write_text("{}\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            ci.validate_predictions(self.rows, self.predictions, self.errors)

    def test_bad_metrics_fail(self):
        for cer, threshold in [(0.2, 0.1), (float("nan"), 0.1), (float("inf"), 0.1), (-1, 0.1), (0, float("nan"))]:
            result = score_asr.score(self.rows, self.predictions)
            result["asr_zh"]["overall"]["cer"] = cer
            with self.subTest(cer=cer, threshold=threshold), self.assertRaises(ValueError):
                ci.check_score(result, threshold)

    def test_sampling_and_scoring_share_manifest(self):
        manifest = self.root / "source.jsonl"
        manifest.write_text(
            "".join(json.dumps({"id": str(i), "reference": "hello"}) + "\n" for i in range(10)), encoding="utf-8"
        )
        config = self.root / "stage.yaml"
        config.write_text("stages: []\n", encoding="utf-8")
        output = self.root / "result"
        args = [
            "run_ci_asr.py",
            "--manifest",
            str(manifest),
            "--model",
            str(self.root),
            "--data-root",
            str(self.root),
            "--deploy-config",
            str(config),
            "--output-dir",
            str(output),
            "--sample-size",
            "3",
            "--max-cer",
            "0",
            "--init-timeout",
            "7000",
            "--stage-init-timeout",
            "6000",
        ]

        def inference(command, check):
            self.assertTrue(check)
            self.assertEqual(command[command.index("--init-timeout") + 1], "7000")
            self.assertEqual(command[command.index("--stage-init-timeout") + 1], "6000")
            selected = Path(command[command.index("--manifest") + 1])
            rows = score_asr.load_jsonl(selected)
            self.assertEqual(len(rows), 3)
            destination = Path(command[command.index("--output") + 1])
            destination.write_text(
                "".join(json.dumps(dict(row, status="ok", raw_output="hello")) + "\n" for row in rows), encoding="utf-8"
            )

        with patch("sys.argv", args), patch.object(ci.subprocess, "run", side_effect=inference):
            ci.main()
        result = json.loads((output / "scores.json").read_text(encoding="utf-8"))
        self.assertEqual(result["asr_zh"]["overall"]["total"], 3)
        first = (output / "selected.jsonl").read_bytes()
        with patch("sys.argv", args), self.assertRaises(FileExistsError):
            ci.main()
        args[args.index("--output-dir") + 1] = str(self.root / "second")
        with patch("sys.argv", args), patch.object(ci.subprocess, "run", side_effect=inference):
            ci.main()
        self.assertEqual(first, (self.root / "second" / "selected.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main()
