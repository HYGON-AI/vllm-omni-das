# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import argparse
import json
import os
import random
import shutil
import tempfile
import time
import traceback
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import regex as re

try:
    from . import eval_core
except ImportError:  # Support direct execution from this directory.
    import eval_core


DEFAULT_MODEL = "/models/Qwen3-Omni-30B-A3B-Instruct"
SUPPORTED_TASKS = {"asr_en", "asr_zh", "mmau", "esd_emotion"}


def _parse_json_object(line, line_number, path):
    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON at line {line_number}: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"JSONL line {line_number} must be an object: {path}")
    return value


def _resolve_audio_path(audio_path, data_root, line_number):
    if (
        not isinstance(audio_path, str)
        or not audio_path
        or "\\" in audio_path
        or "\x00" in audio_path
        or re.match(r"^[A-Za-z]:", audio_path)
    ):
        raise ValueError(f"audio_path at line {line_number} must be a relative POSIX path")

    posix_path = PurePosixPath(audio_path)
    if posix_path.is_absolute() or not posix_path.parts or ".." in posix_path.parts:
        raise ValueError(f"audio_path at line {line_number} must be a relative POSIX path without '..'")

    resolved_path = (data_root / Path(*posix_path.parts)).resolve()
    try:
        resolved_path.relative_to(data_root)
    except ValueError as error:
        raise ValueError(f"audio_path at line {line_number} resolves outside data_root") from error
    if not resolved_path.is_file():
        raise ValueError(f"audio_path at line {line_number} does not exist: {resolved_path}")
    return resolved_path


def _require_nonempty_string(row, field, line_number):
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"manifest line {line_number} has an invalid {field}")
    return value


def _validate_manifest_fields(row, task, line_number):
    _require_nonempty_string(row, "dataset", line_number)
    _require_nonempty_string(row, "split", line_number)

    if task in {"asr_en", "asr_zh"}:
        _require_nonempty_string(row, "reference", line_number)
        return

    _require_nonempty_string(row, "question", line_number)
    choices = row.get("choices")
    if (
        isinstance(choices, (str, bytes))
        or not isinstance(choices, Sequence)
        or not choices
        or any(not isinstance(choice, str) or not choice.strip() for choice in choices)
    ):
        raise ValueError(f"manifest line {line_number} has invalid choices")
    answer = _require_nonempty_string(row, "answer", line_number)
    if answer not in choices:
        raise ValueError(f"manifest line {line_number} has an invalid answer")


def load_manifest(path, data_root):
    path = Path(path)
    resolved_root = Path(data_root).resolve()
    if not resolved_root.is_dir():
        raise ValueError(f"data_root is not a directory: {resolved_root}")

    rows = []
    seen_ids = set()
    manifest_task = None
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = _parse_json_object(line, line_number, path)
            row_id = _require_nonempty_string(row, "id", line_number)
            if row_id in seen_ids:
                raise ValueError(f"duplicate manifest id: {row_id}")

            task = row.get("task")
            if not isinstance(task, str) or not task.strip():
                raise ValueError(f"manifest line {line_number} has an empty task")
            if task not in SUPPORTED_TASKS:
                raise ValueError(f"manifest line {line_number} has unsupported task: {task!r}")
            if manifest_task is None:
                manifest_task = task
            elif task != manifest_task:
                raise ValueError(f"mixed task values in one manifest: {manifest_task!r} and {task!r}")

            resolved_audio_path = _resolve_audio_path(row.get("audio_path"), resolved_root, line_number)
            _validate_manifest_fields(row, task, line_number)
            loaded_row = dict(row)
            loaded_row["_audio_abs_path"] = str(resolved_audio_path)
            rows.append(loaded_row)
            seen_ids.add(row_id)

    if not rows:
        raise ValueError(f"manifest is empty: {path}")
    return rows


def load_completed_ids(output_path):
    output_path = Path(output_path)
    if not output_path.exists():
        return set()

    completed_ids = set()
    with output_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = _parse_json_object(line, line_number, output_path)
            if row.get("status") != "ok":
                continue
            row_id = row.get("id")
            if not isinstance(row_id, str) or not row_id:
                raise ValueError(f"successful output line {line_number} has an invalid id")
            if row_id in completed_ids:
                raise ValueError(f"duplicate successful id: {row_id}")
            completed_ids.add(row_id)
    return completed_ids


def select_pending(rows, completed_ids, limit=None, seed=1234):
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise ValueError("limit must be a positive integer or None")

    selected_rows = list(rows)
    if limit is not None:
        # Sample 'limit' rows, skipping already completed ones if any
        pending = [row for row in selected_rows if row["id"] not in completed_ids]
        if limit < len(pending):
            selected_indices = set(random.Random(seed).sample(range(len(pending)), limit))
            pending = [row for index, row in enumerate(pending) if index in selected_indices]
        return pending

    # No limit: run all rows, ignoring previous completions
    return selected_rows


def request_index(request_id, batch_len):
    if isinstance(batch_len, bool) or not isinstance(batch_len, int) or batch_len <= 0:
        raise ValueError("batch_len must be a positive integer")
    if not isinstance(request_id, str):
        raise ValueError("request_id must have a numeric prefix")

    match = re.fullmatch(r"([0-9]+)_(.+)", request_id)
    if match is None:
        raise ValueError(f"invalid request_id format: {request_id!r}")
    index = int(match.group(1))
    if index >= batch_len:
        raise ValueError(f"request_id index {index} is out of range for batch length {batch_len}")
    return index


def task_sampling(task):
    if task in {"asr_en", "asr_zh"}:
        # Explicit SamplingParams override the YAML defaults; keep the actual
        # ASR request aligned with qwen3_omni_tp2_nofuse_fa.yaml.
        return {
            "temperature": 0.4,
            "top_p": 0.9,
            "top_k": 1,
            "max_tokens": 2048,
            "seed": 42,
            "detokenize": True,
            "repetition_penalty": 1.05,
        }
    elif task in {"mmau", "esd_emotion"}:
        max_tokens = 128
    else:
        raise ValueError(f"unsupported task: {task}")
    return {
        "temperature": 0.01,
        "top_p": 0.1,
        "top_k": 1,
        "max_tokens": max_tokens,
        "seed": 1234,
    }


def build_prompt_text(processor, row):
    messages = eval_core.build_user_messages(
        row["audio_path"],
        row["task"],
        question=row.get("question"),
        choices=row.get("choices"),
    )
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def build_vllm_input(processor, row):
    # Keep the supplied benchmark's resampling behavior so CER remains comparable.
    import librosa  # noqa: TID251
    import numpy as np

    waveform, sample_rate = librosa.load(row["_audio_abs_path"], sr=16000, mono=True)
    if sample_rate != 16000:
        raise ValueError(f"librosa returned unexpected sample rate: {sample_rate}")
    waveform = np.asarray(waveform, dtype=np.float32)
    return {
        "prompt": build_prompt_text(processor, row),
        "multi_modal_data": {"audio": (waveform, 16000)},
        "mm_processor_kwargs": {"use_audio_in_video": False},
        "modalities": ["text"],
    }


def map_outputs(outputs, batch_rows):
    batch_rows = list(batch_rows)
    mapped_outputs = {}
    for output in outputs:
        request_output = getattr(output, "request_output", output)
        request_id = getattr(request_output, "request_id", None)
        index = request_index(request_id, len(batch_rows))
        if index in mapped_outputs:
            raise ValueError(f"duplicate output mapping for batch index {index}")

        generated_outputs = getattr(request_output, "outputs", None)
        if not generated_outputs:
            raise ValueError(f"request {request_id!r} has no generated outputs")
        generated = generated_outputs[0]
        text = getattr(generated, "text", None)
        token_ids = getattr(generated, "token_ids", None)
        if not isinstance(text, str) or token_ids is None:
            raise ValueError(f"request {request_id!r} has an invalid generated output")
        try:
            output_token_count = len(token_ids)
        except TypeError as error:
            raise ValueError(f"request {request_id!r} has invalid token_ids") from error
        mapped_outputs[index] = (request_id, text, output_token_count)

    missing_indices = [index for index in range(len(batch_rows)) if index not in mapped_outputs]
    if missing_indices:
        raise ValueError(f"missing outputs for batch indices: {missing_indices}")

    records = []
    required_fields = ("id", "task", "dataset", "split")
    optional_fields = ("benchmark_split", "reference", "answer")
    for index, row in enumerate(batch_rows):
        request_id, text, output_token_count = mapped_outputs[index]
        record = {field: row[field] for field in required_fields}
        record["status"] = "ok"
        for field in optional_fields:
            if field in row:
                record[field] = row[field]
        record.update(
            raw_output=text,
            request_id=request_id,
            output_tokens=output_token_count,
        )
        records.append(record)
    return records


def append_jsonl_rows(path, rows):
    rows = list(rows)
    if not rows:
        return

    serialized_batch = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            if destination.exists():
                with destination.open("rb") as existing_file:
                    shutil.copyfileobj(existing_file, temporary_file)
            temporary_file.write(serialized_batch)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def run_batches(
    omni,
    processor,
    rows,
    output_path,
    error_path,
    batch_size,
    sampling_factory,
):
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    rows = list(rows)
    for batch_start in range(0, len(rows), batch_size):
        batch_rows = rows[batch_start : batch_start + batch_size]
        batch_started = time.perf_counter()
        log_progress = os.environ.get("QWEN3_DIAGNOSTIC_MODE") == "1" or batch_start % (50 * batch_size) == 0
        if log_progress:
            print(
                json.dumps(
                    {"event": "batch_start", "index": batch_start + 1, "total": len(rows), "id": batch_rows[0]["id"]}
                ),
                flush=True,
            )
        try:
            task = batch_rows[0]["task"]
            if any(row["task"] != task for row in batch_rows):
                raise ValueError("a generation batch must contain exactly one task")
            batch_inputs = [build_vllm_input(processor, row) for row in batch_rows]
            sampling = sampling_factory(**task_sampling(task))
            if log_progress:
                print(json.dumps({"event": "generate_start", "index": batch_start + 1}), flush=True)
            outputs = omni.generate(
                batch_inputs,
                [sampling],
                py_generator=False,
                use_tqdm=False,
            )
            output_records = map_outputs(outputs, batch_rows)
            batch_latency = time.perf_counter() - batch_started
            average_latency = batch_latency / len(batch_rows)
            for record in output_records:
                record["batch_latency_s"] = batch_latency
                record["latency_s"] = average_latency
            append_jsonl_rows(output_path, output_records)
            if log_progress:
                print(
                    json.dumps({"event": "batch_done", "index": batch_start + 1, "elapsed_s": batch_latency}),
                    flush=True,
                )
        except Exception as error:
            batch_latency = time.perf_counter() - batch_started
            average_latency = batch_latency / len(batch_rows)
            formatted_traceback = traceback.format_exc()
            error_records = [
                {
                    "id": row.get("id"),
                    "status": "error",
                    "raw_output": None,
                    "batch_latency_s": batch_latency,
                    "latency_s": average_latency,
                    "error": str(error),
                    "traceback": formatted_traceback,
                }
                for row in batch_rows
            ]
            append_jsonl_rows(error_path, error_records)
            print(
                json.dumps(
                    {"event": "batch_error", "index": batch_start + 1, "elapsed_s": batch_latency, "error": str(error)}
                ),
                flush=True,
            )
            raise


def _argument_parser():
    parser = argparse.ArgumentParser(description="Run Qwen3-Omni accuracy evaluation with vLLM-Omni.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--error-log", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--deploy-config", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--init-timeout", type=int, default=7200)
    parser.add_argument("--stage-init-timeout", type=int, default=7200)
    return parser


def main(argv=None):
    parser = _argument_parser()
    arguments = parser.parse_args(argv)
    if arguments.init_timeout <= 0 or arguments.stage_init_timeout <= 0:
        parser.error("Startup timeouts must be positive")
    rows = load_manifest(arguments.manifest, arguments.data_root)
    completed_ids = load_completed_ids(arguments.output)
    pending_rows = select_pending(
        rows,
        completed_ids,
        limit=arguments.limit,
        seed=arguments.seed,
    )
    if not pending_rows:
        print(json.dumps({"pending": 0}), flush=True)
        return 0

    from transformers import Qwen3OmniMoeProcessor
    from vllm import SamplingParams

    from vllm_omni import Omni
    from vllm_omni.plugins import load_omni_general_plugins

    # HCU platform checks run while Omni constructs its stage ParallelConfig,
    # before the later EngineArgs hook normally initializes runtime plugins.
    load_omni_general_plugins()
    print(json.dumps({"event": "runtime_plugins_initialized"}), flush=True)
    processor = Qwen3OmniMoeProcessor.from_pretrained(arguments.model)
    init_started = time.perf_counter()
    omni = Omni(
        model=arguments.model,
        dtype=arguments.dtype,
        deploy_config=str(arguments.deploy_config),
        init_timeout=arguments.init_timeout,
        stage_init_timeout=arguments.stage_init_timeout,
    )
    engine_init_s = time.perf_counter() - init_started
    try:
        print(json.dumps({"engine_init_s": engine_init_s}), flush=True)
        run_batches(
            omni,
            processor,
            pending_rows,
            arguments.output,
            arguments.error_log,
            batch_size=arguments.batch_size,
            sampling_factory=SamplingParams,
        )
    finally:
        omni.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
