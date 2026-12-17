#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import argparse
import json
import random
from pathlib import Path

SPLITS = {
    "TEST_NET": "wenetspeech_test_net.jsonl",
    "TEST_MEETING": "wenetspeech_test_meeting.jsonl",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare WenetSpeech ASR segment manifests.")
    parser.add_argument("--json", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--segment-dir", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sample-size", type=int, default=0, help="Per split; 0 prepares all segments")
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def make_segment(source, target, begin_time, end_time, overwrite=False):
    # Keep the original benchmark's audio decoding/resampling behavior.
    import librosa  # noqa: TID251
    import soundfile as sf

    if target.exists() and not overwrite:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    begin_time = float(begin_time)
    duration = max(0.01, float(end_time) - begin_time)
    waveform, sample_rate = librosa.load(source, sr=16000, mono=True, offset=begin_time, duration=duration)
    sf.write(target, waveform, sample_rate)


def select_segments(data, sample_size, seed):
    if sample_size < 0:
        raise ValueError("sample-size must be nonnegative")
    candidates = {split: [] for split in SPLITS}
    for audio in data["audios"]:
        for segment in audio.get("segments", []):
            split = next((subset for subset in segment.get("subsets", []) if subset in SPLITS), None)
            if split is not None:
                candidates[split].append((audio["path"], segment))
    for split, segments in candidates.items():
        segments.sort(key=lambda item: item[1]["sid"])
        ids = [segment["sid"] for _, segment in segments]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"{split} must contain nonempty, unique segment IDs")
        if sample_size > len(segments):
            raise ValueError(f"{split} has fewer than {sample_size} samples")
        if sample_size:
            candidates[split] = random.Random(seed).sample(segments, sample_size)
    return candidates


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.segment_dir.mkdir(parents=True, exist_ok=True)
    import ijson

    # The handoff metadata is ~6.6 GB. Keep only test split segments in memory.
    with args.json.open("rb") as handle:
        selected = select_segments(
            {"audios": ijson.items(handle, "audios.item", use_float=True)}, args.sample_size, args.seed
        )

    output_paths = {split: args.output_dir / filename for split, filename in SPLITS.items()}
    handles = {split: path.open("w", encoding="utf-8") for split, path in output_paths.items()}
    counts = {split: 0 for split in SPLITS}
    try:
        for split, segments in selected.items():
            for audio_path, segment in segments:
                source_audio = args.data_root / audio_path
                if not source_audio.is_file():
                    raise FileNotFoundError(f"Missing selected source audio: {source_audio}")
                segment_rel = Path(split.lower()) / f"{segment['sid']}.wav"
                segment_abs = args.segment_dir / segment_rel
                make_segment(source_audio, segment_abs, segment["begin_time"], segment["end_time"], args.overwrite)
                row = {
                    "id": segment["sid"],
                    "task": "asr_zh",
                    "dataset": "WenetSpeech",
                    "split": split.lower(),
                    "benchmark_split": split,
                    "audio_path": segment_rel.as_posix(),
                    "source_audio_path": audio_path,
                    "begin_time": segment["begin_time"],
                    "end_time": segment["end_time"],
                    "reference": segment["text"],
                }
                handles[split].write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[split] += 1
    finally:
        for handle in handles.values():
            handle.close()

    for split, count in counts.items():
        print(f"{split}: {count} -> {output_paths[split]}")


if __name__ == "__main__":
    main()
