#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import argparse
import json
import os
import tempfile
from pathlib import Path

try:
    from . import eval_core
except ImportError:
    import eval_core


def load_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def atomic_write_json(path, data):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False
        ) as tmp:
            temporary_path = Path(tmp.name)
            json.dump(data, tmp, ensure_ascii=False, indent=2)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def score(manifest_rows, prediction_rows):
    pred_by_id = {row.get("id"): row for row in prediction_rows if row.get("status") == "ok"}
    ref_tokens = []
    hyp_tokens = []
    missing = 0
    for row in manifest_rows:
        pred = pred_by_id.get(row["id"])
        if pred is None:
            missing += 1
            hyp = ""
        else:
            hyp = pred.get("raw_output", "")
        ref_tokens.append(eval_core.normalize_chinese_chars(row["reference"]))
        hyp_tokens.append(eval_core.normalize_chinese_chars(hyp))
    cer = eval_core.corpus_error_rate(ref_tokens, hyp_tokens)
    ref_chars = sum(len(tokens) for tokens in ref_tokens)
    edits = round(cer * ref_chars)
    return {
        "asr_zh": {
            "overall": {
                "cer": cer,
                "cer_percent": cer * 100,
                "accuracy_percent": (1 - cer) * 100,
                "edits": edits,
                "reference_chars": ref_chars,
                "total": len(manifest_rows),
                "predicted": len(pred_by_id),
                "missing": missing,
            }
        }
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Score Chinese ASR predictions with CER.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    result = score(load_jsonl(args.manifest), load_jsonl(args.predictions))
    overall = result["asr_zh"]["overall"]
    print(f"CER: {overall['cer_percent']:.2f}% ({overall['edits']}/{overall['reference_chars']})")
    print(f"Predicted: {overall['predicted']}/{overall['total']} missing={overall['missing']}")
    atomic_write_json(args.output, result)
    print(f"Scores saved to: {args.output}")


if __name__ == "__main__":
    main()
