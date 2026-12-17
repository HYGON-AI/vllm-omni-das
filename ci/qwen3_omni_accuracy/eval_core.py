# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import unicodedata
from collections.abc import Sequence

import regex as re


def edit_distance(ref_tokens, hyp_tokens):
    """Return the Levenshtein distance between two token sequences."""
    previous = list(range(len(hyp_tokens) + 1))

    for ref_index, ref_token in enumerate(ref_tokens, start=1):
        current = [ref_index]
        for hyp_index, hyp_token in enumerate(hyp_tokens, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[hyp_index] + 1,
                    previous[hyp_index - 1] + (ref_token != hyp_token),
                )
            )
        previous = current

    return previous[-1]


def corpus_error_rate(ref_token_lists, hyp_token_lists):
    """Return corpus edit distance divided by corpus reference tokens."""
    if len(ref_token_lists) != len(hyp_token_lists):
        raise ValueError("reference and hypothesis inputs must have equal lengths")

    reference_tokens = sum(len(tokens) for tokens in ref_token_lists)
    if reference_tokens == 0:
        raise ValueError("reference corpus must contain at least one token")

    total_distance = sum(
        edit_distance(ref_tokens, hyp_tokens) for ref_tokens, hyp_tokens in zip(ref_token_lists, hyp_token_lists)
    )
    return total_distance / reference_tokens


def normalize_english_audit(text):
    """Apply only NFKC, lowercase, and whitespace normalization."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    return " ".join(normalized.split())


def normalize_chinese_chars(text):
    """Normalize text and return non-punctuation, non-symbol characters."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    return [
        character
        for character in normalized
        if not character.isspace() and unicodedata.category(character)[0] not in {"P", "S"}
    ]


def _word_token_set(text):
    return set(re.findall(r"\b\w+\b", text.lower()))


def mmau_official_match(prediction, answer, choices):
    """Apply MMAU's official token-set answer matching semantics."""
    prediction_tokens = _word_token_set(prediction)
    if not prediction_tokens:
        return False

    answer_tokens = _word_token_set(answer)

    if not answer_tokens.issubset(prediction_tokens):
        return False

    for choice in choices:
        if choice == answer:
            continue
        wrong_choice_only_tokens = _word_token_set(choice) - answer_tokens
        if prediction_tokens & wrong_choice_only_tokens:
            return False

    return True


def assert_complete_predictions(expected_ids, rows):
    """Require one successful prediction row for every expected ID."""
    expected_ids = list(expected_ids)
    rows = list(rows)
    expected_id_set = set(expected_ids)
    expected_duplicate_count = len(expected_ids) - len(expected_id_set)
    rows_by_id = {expected_id: [] for expected_id in expected_ids}
    unexpected_count = 0

    for row in rows:
        row_id = row.get("id")
        if row_id in expected_id_set:
            rows_by_id[row_id].append(row)
        else:
            unexpected_count += 1

    missing_count = sum(not matched_rows for matched_rows in rows_by_id.values())
    duplicate_count = sum(len(matched_rows) > 1 for matched_rows in rows_by_id.values())
    matched_rows = [row for group in rows_by_id.values() for row in group]
    ok_count = sum(row.get("status") == "ok" for row in matched_rows)
    non_ok_count = sum(row.get("status") != "ok" for row in matched_rows)

    if expected_duplicate_count or unexpected_count or missing_count or duplicate_count or non_ok_count:
        raise ValueError(
            "prediction completeness failed: "
            f"expected={len(expected_ids)}, "
            f"expected_duplicate={expected_duplicate_count}, "
            f"rows={len(rows)}, unexpected={unexpected_count}, ok={ok_count}, "
            f"missing={missing_count}, duplicate={duplicate_count}, "
            f"non_ok={non_ok_count}"
        )


def build_user_messages(audio_path, task, question=None, choices=None):
    """Build one audio-first user message for an evaluation task."""
    if not isinstance(audio_path, str) or not audio_path.strip():
        raise ValueError("audio_path must be a non-empty string")

    if task == "asr_en":
        prompt = "Transcribe the English audio into text."
    elif task == "asr_zh":
        prompt = "\u8bf7\u5c06\u8fd9\u6bb5\u4e2d\u6587\u8bed\u97f3\u8f6c\u6362\u4e3a\u7eaf\u6587\u672c\u3002"
    elif task == "esd_emotion":
        prompt = (
            "请根据这段语音的说话情绪，从以下五个选项中选择一个："
            "中立、快乐、愤怒、悲伤、惊讶。只输出一个选项，不要解释。"
        )
    elif task == "mmau":
        if not isinstance(question, str) or not question.strip():
            raise ValueError("MMAU question must be a non-empty string")
        if isinstance(choices, str) or not isinstance(choices, Sequence) or not choices:
            raise ValueError("MMAU choices must be a non-empty sequence")
        if any(not isinstance(choice, str) or not choice.strip() for choice in choices):
            raise ValueError("MMAU choices must contain non-empty strings")
        choice_text = "\n".join(f"- {choice}" for choice in choices)
        prompt = (
            f"Question: {question}\nChoices:\n{choice_text}\n\nRespond with only the full text of the selected option."
        )
    else:
        raise ValueError(f"unsupported task: {task}")

    return [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": audio_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]
