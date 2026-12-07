"""Detect sustained verbatim repetition within one model response."""

import json
import math

MIN_COPIES = 8
MIN_CHARACTERS = 4096
MAX_PERIOD = 4096
MIN_COPY = 8192
MAX_COPY_DISTANCE = 131072
CONSECUTIVE_POLICY = dict(min_copies=MIN_COPIES, min_characters=MIN_CHARACTERS, max_period=MAX_PERIOD)
GUARD_POLICY = dict(**CONSECUTIVE_POLICY, min_nonoverlapping_copy=MIN_COPY, max_copy_distance=MAX_COPY_DISTANCE)


def apply_penalty_overrides(rules, args):
    history = getattr(args, "penalty_last_n", None)
    if history is not None:
        if not 1 <= history <= 4096:
            raise ValueError("penalty history must be between 1 and 4096 tokens")
        rules["penalty_last_n"] = history
    frequency = getattr(args, "frequency_penalty", None)
    if frequency is not None:
        if not math.isfinite(frequency):
            raise ValueError("frequency penalty must be finite")
        rules["sampling_profiles"][args.mode]["frequency_penalty"] = frequency


class RepetitionGuard:
    def __init__(self, policy=GUARD_POLICY):
        if policy not in (CONSECUTIVE_POLICY, GUARD_POLICY):
            raise ValueError("unknown repetition policy")
        self.detect_long_copies = policy == GUARD_POLICY
        self.keep = MAX_COPY_DISTANCE + MIN_COPY if self.detect_long_copies else MIN_COPIES * MAX_PERIOD
        self.tail = ""

    def observe(self, chunk):
        self.tail = (self.tail + chunk)[-self.keep:]
        text = self.tail
        if len(text) < MIN_CHARACTERS:
            return None
        # Search for previous copies of the last 64 characters. A candidate
        # period qualifies only when the entire repeated passage matches.
        end = len(text)
        signature = text[-64:]
        start = max(0, end - len(signature) - MAX_PERIOD)
        match = text.rfind(signature, start, end - 1)
        while match >= 0:
            period = end - len(signature) - match
            copies = max(MIN_COPIES, (MIN_CHARACTERS + period - 1) // period)
            span = period * copies
            if span <= end and text[-span:-period] == text[-span + period:]:
                return dict(period_characters=period, consecutive_copies=copies, matched_characters=span)
            match = text.rfind(signature, start, match + len(signature) - 1)
        if self.detect_long_copies and end >= 2 * MIN_COPY:
            start = end - MIN_COPY
            previous = text.rfind(text[start:], 0, start)
            if previous >= 0:
                return dict(kind="copied_passage", matched_characters=MIN_COPY,
                            distance_characters=start - previous)
        return None


def first_stream_repetition(path, policy=GUARD_POLICY):
    """Find the first trigger in a saved stream, resetting after each model call."""
    previous = None
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            offset = row["prior_tokens"]
            if offset != previous:
                guard = RepetitionGuard(policy)
                previous = offset
            match = guard.observe(row["excerpt"])
            if match:
                return dict(**match, detected_at=row["emitted"], policy=policy)
    return None
