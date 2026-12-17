# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Run three independent repetitions per split; record a baseline, never update CI gates."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path


def summarize(values):
    return {"runs": values, "mean": statistics.mean(values), "min": min(values),
            "max": max(values), "range": max(values) - min(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--sample-size", default=0, type=int, help="0 uses complete manifests (default); positive values calibrate a fixed subset")
    args = parser.parse_args()
    if args.sample_size < 0:
        parser.error("sample-size must be nonnegative")
    scripts = Path(__file__).resolve().parent
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    environment = {
        "python": sys.version,
        "packages": sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()),
        "settings": {k: v for k, v in os.environ.items() if k.startswith(("VLLM_", "HIP_", "ROCR_", "CUDA_"))},
        "script_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in scripts.iterdir() if p.suffix in (".py", ".yaml")},
    }
    (out / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    with (out / "devices.txt").open("w") as devices:
        subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__); print([(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())])"],
                       stdout=devices, check=True)
    report = {"status": "calibration_only_not_approved", "sample_size": args.sample_size, "splits": {}}
    for split in ("net", "meeting"):
        values, signatures = [], []
        for repeat in range(1, 4):
            destination = out / split / str(repeat)
            print(f"Calibration {split}: {repeat}/3", flush=True)
            with (out / f"{split}-{repeat}.log").open("w", encoding="utf-8") as log:
                subprocess.run([
                    sys.executable, str(scripts / "run_ci_asr.py"),
                    "--manifest", str(args.manifest_dir / f"wenetspeech_test_{split}.jsonl"),
                    "--data-root", str(args.data_root), "--model", str(args.model),
                    "--deploy-config", str(scripts / "qwen3_omni_thinker_tp2_eval.yaml"),
                    "--output-dir", str(destination), "--sample-size", str(args.sample_size),
                    "--seed", "1234", "--calibrate",
                ], stdout=log, stderr=subprocess.STDOUT, check=True)
            run = json.loads((destination / "run.json").read_text(encoding="utf-8"))
            signatures.append(run)
            score = json.loads((destination / "scores.json").read_text(encoding="utf-8"))
            values.append(score["asr_zh"]["overall"]["cer"])
            print(f"{split} run {repeat}: CER={values[-1]:.6%}", flush=True)
        if any(signature != signatures[0] for signature in signatures):
            raise ValueError("Calibration inputs changed between runs; do not use these results")
        report["splits"][split] = {**summarize(values), "configuration": signatures[0]}
    (out / "baseline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Baseline recorded. Review variation and document an allowed regression before setting CI thresholds.")


if __name__ == "__main__":
    main()
