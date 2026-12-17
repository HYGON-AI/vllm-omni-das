# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""WenetSpeech CI adapter. Original evaluation scripts live beside this file."""

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import score_asr


def validate_predictions(manifest, predictions, errors):
    expected = [row["id"] for row in manifest]
    actual = [row["id"] for row in predictions]
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("Manifest must be nonempty with unique IDs")
    if len(set(actual)) != len(actual) or set(actual) != set(expected):
        raise ValueError("Prediction IDs must cover the manifest exactly once")
    if any(row.get("status") != "ok" or not isinstance(row.get("raw_output"), str) for row in predictions):
        raise ValueError("Every prediction must be successful with a text output")
    if errors.exists() and errors.read_text(encoding="utf-8").strip():
        raise ValueError("Inference error log is not empty")


def check_score(result, max_cer):
    metric = result["asr_zh"]["overall"]
    cer = metric["cer"]
    if max_cer is not None and (not math.isfinite(max_cer) or max_cer < 0):
        raise ValueError("max_cer must be finite and nonnegative")
    if not math.isfinite(cer) or cer < 0 or (max_cer is not None and cer > max_cer):
        raise ValueError(f"CER {cer!r} exceeds threshold {max_cer}")
    if metric["total"] <= 0 or metric["reference_chars"] <= 0:
        raise ValueError("Empty evaluation is not a passing test")
    if metric["missing"] != 0 or metric["predicted"] != metric["total"]:
        raise ValueError("Incomplete predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--deploy-config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--init-timeout", type=int, default=7200, help="Overall engine startup deadline in seconds")
    parser.add_argument("--stage-init-timeout", type=int, default=7200, help="Per-stage startup deadline in seconds")
    gate = parser.add_mutually_exclusive_group(required=True)
    gate.add_argument("--max-cer", type=float, help="Ratio, e.g. 0.10 means 10%%; determine from your baseline")
    gate.add_argument(
        "--calibrate",
        action="store_true",
        help="Record CER without a quality gate; still require complete valid results",
    )
    parser.add_argument("--sample-size", type=int, default=100, help="Fixed sample count; 0 uses the entire manifest")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.init_timeout <= 0 or args.stage_init_timeout <= 0:
        parser.error("Startup timeouts must be positive")
    if args.sample_size < 0 or (args.max_cer is not None and (not math.isfinite(args.max_cer) or args.max_cer < 0)):
        parser.error("Invalid sample size or CER threshold")
    for path in (args.manifest, args.deploy_config):
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    for path in (args.data_root, args.model):
        if not path.is_dir():
            parser.error(f"Missing directory: {path}")
    rows = score_asr.load_jsonl(args.manifest)
    ids = [row["id"] for row in rows]
    if not ids or len(set(ids)) != len(ids):
        parser.error("Source manifest must be nonempty with unique IDs")
    if args.sample_size > len(rows):
        parser.error("Source manifest has fewer rows than requested")
    # Sort IDs before sampling to make source row ordering irrelevant.
    rows.sort(key=lambda row: row["id"])
    if args.sample_size:
        rows = random.Random(args.seed).sample(rows, args.sample_size)
    out = args.output_dir.resolve()
    # Never resume or mix a previous run's predictions into a CI result.
    out.mkdir(parents=True, exist_ok=False)
    selected = out / "selected.jsonl"
    selected.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    score_asr.atomic_write_json(
        out / "run.json",
        {
            "source_manifest": str(args.manifest.resolve()),
            "source_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "selected_sha256": hashlib.sha256(selected.read_bytes()).hexdigest(),
            "deploy_config_sha256": hashlib.sha256(args.deploy_config.read_bytes()).hexdigest(),
            "model": str(args.model.resolve()),
            "sample_count": len(rows),
            "seed": args.seed,
            "max_cer": args.max_cer,
            "init_timeout": args.init_timeout,
            "stage_init_timeout": args.stage_init_timeout,
        },
    )
    predictions = out / "predictions.jsonl"
    errors = out / "errors.jsonl"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("run_vllm_omni_eval.py")),
            "--manifest",
            str(selected),
            "--data-root",
            str(args.data_root.resolve()),
            "--model",
            str(args.model.resolve()),
            "--deploy-config",
            str(args.deploy_config.resolve()),
            "--init-timeout",
            str(args.init_timeout),
            "--stage-init-timeout",
            str(args.stage_init_timeout),
            "--output",
            str(predictions),
            "--error-log",
            str(errors),
            "--batch-size",
            "1",
        ],
        check=True,
    )
    predicted_rows = score_asr.load_jsonl(predictions)
    validate_predictions(rows, predicted_rows, errors)
    result = score_asr.score(rows, predicted_rows)
    score_asr.atomic_write_json(out / "scores.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    check_score(result, args.max_cer)
    print(
        "CALIBRATION: complete predictions; CER recorded, no quality gate"
        if args.calibrate
        else "PASS: complete predictions and CER within threshold",
        flush=True,
    )


if __name__ == "__main__":
    main()
