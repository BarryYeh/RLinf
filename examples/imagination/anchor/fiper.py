# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FIPER's calibration and evaluation, after ``third_party/fiper``.

An episode is a 1-D array of per-step scores, one per policy call (chunk boundary).
A successful episode ends at its first success, as FIPER's successful rollouts do, so
episodes are ragged. Each function names the FIPER function it follows; the three
places that depart from FIPER's code are marked "Departs from FIPER".
"""

from typing import Sequence

import numpy as np

# FIPER's ``handle_zero_thresholds: add_small_score``: added to every raw step score,
# so window sums and thresholds are positive.
SMALL_SCORE = 1e-6
THRESHOLD_STYLES = ("ct_quantile", "tvt_quantile", "tvt_cp_band")


def calibration_subset(successful: Sequence[bool], size: float = 0.2) -> np.ndarray:
    """Indices of the calibration episodes when a run has no separate calibration
    rollouts: the first ``min(successes // 2, int(len * size))`` successes, in order
    (``ProcessedRolloutDataset._init_rollout_types`` with ``shuffle=False``)."""
    successful = np.asarray(successful, dtype=bool)
    indices = np.flatnonzero(successful)
    count = min(len(indices) // 2, int(len(successful) * size))
    return indices[:count]


def window_sums(scores: np.ndarray, window: int) -> np.ndarray:
    """Each step's score summed over the last ``window`` steps, ``[..., steps]``
    (``BaseEvalClass._apply_window_size``: steps before the first count as 0)."""
    totals = np.cumsum(np.pad(scores, [(0, 0)] * (scores.ndim - 1) + [(1, 0)]), axis=-1)
    starts = np.maximum(np.arange(1, scores.shape[-1] + 1) - window, 0)
    return totals[..., 1:] - totals[..., starts]


def by_step(episodes: list[np.ndarray]) -> list[np.ndarray]:
    """The episodes' scores at each step, over the episodes that reach it
    (``_translate_scores``)."""
    length = max(len(e) for e in episodes)
    return [np.array([e[t] for e in episodes if len(e) > t]) for t in range(length)]


def thresholds(
    style: str, quantile: float, episodes: list[np.ndarray]
) -> float | np.ndarray:
    """The threshold of successful calibration ``episodes`` (``compute_thresholds``).

    ``ct_quantile`` is one value, the ``quantile`` of each episode's largest score;
    ``tvt_quantile`` the ``quantile`` at each step; ``tvt_cp_band`` FAIL-Detect's
    conformal band, one value per step.
    """
    if style == "ct_quantile":
        return float(np.quantile([e.max() for e in episodes], quantile))
    if style == "tvt_quantile":
        return np.array([np.quantile(v, quantile) for v in by_step(episodes)])
    if style == "tvt_cp_band":
        return cp_band(episodes, quantile)
    raise ValueError(f"Expected a style in {THRESHOLD_STYLES}, got {style!r}.")


def cp_band(episodes: list[np.ndarray], quantile: float) -> np.ndarray:
    """FAIL-Detect's time-varying conformal band (``_calculate_cp_band_threshold``).

    The longest episode and the first half of the others give the mean curve and a
    per-step width; the band height is the ``quantile`` of the other half's largest
    width-scaled excess over the mean.
    """
    episodes = list(episodes)
    longest = episodes.pop(max(range(len(episodes)), key=lambda i: len(episodes[i])))
    half = len(episodes) // 2
    first, second = [longest] + episodes[:half], episodes[half:]
    n1 = len(first)
    mean = np.array([v.mean() for v in by_step(first)])
    if (n1 + 1) * quantile > n1:
        kept = first
    else:
        deviation = np.array([np.abs(e - mean[: len(e)]).max() for e in first])
        kept = [
            e for e, d in zip(first, deviation) if d <= np.quantile(deviation, quantile)
        ]
    kept_steps = by_step(kept)
    width = np.array(
        [
            np.abs(kept_steps[t] - mean[t]).max() if t < len(kept_steps) else 1 / t
            for t in range(len(mean))
        ]
    )
    width[width < 1e-7] = 1 / len(longest)
    # Departs from FIPER: utils.py:183 takes (mean - score), the largest shortfall
    # below the mean, though the band bounds scores from above.
    excess = [((e - mean[: len(e)]) / width[: len(e)]).max() for e in second]
    return mean + np.quantile(excess, quantile) * width


def pad_threshold(threshold: float | np.ndarray, length: int) -> np.ndarray:
    """``threshold`` at each of ``length`` steps; a time-varying one shorter than that
    repeats its last value.

    Departs from FIPER: ``normalize_scores_by_threshold`` reads ``extend_thresholds``
    but the config sets ``extend_threshold: "last"``, so FIPER's code pads with the
    mean.
    """
    threshold = np.atleast_1d(np.asarray(threshold, dtype=np.float64))
    if len(threshold) >= length:
        return threshold[:length]
    return np.concatenate([threshold, np.full(length - len(threshold), threshold[-1])])


def normalize(episode: np.ndarray, threshold: float | np.ndarray) -> np.ndarray:
    """``episode``'s scores over the threshold, so 1 is at threshold
    (``normalize_scores_by_threshold``, ``add_small_score``)."""
    padded = pad_threshold(threshold, len(episode))
    if padded.min() <= 0:
        raise ValueError(f"Expected positive thresholds, got {padded.min()}.")
    return episode / padded


def combine(normalized: list[np.ndarray], operation: str) -> np.ndarray:
    """Logical combination of methods' normalized scores: AND alarms when all are
    above 1, the smallest; OR when any is, the largest (``_combine_two_methods``)."""
    if operation == "and":
        return np.min(normalized, axis=0)
    if operation == "or":
        return np.max(normalized, axis=0)
    raise ValueError(f"Expected operation 'and' or 'or', got {operation!r}.")


def metrics(
    normalized: list[np.ndarray], successful: Sequence[bool], max_length: int
) -> dict[str, float]:
    """FIPER's detection metrics (``calculate_metrics``, ``_calculate_twa``).

    An episode alarms when any normalized score exceeds 1; a failure is positive.
    Detection time is the first alarm step over ``max_length - 1``; TWA averages
    detected failures' ``1 - time`` and undetected successes' 1, per class.
    """
    successful = np.asarray(successful, dtype=bool)
    detected = np.array([bool((e > 1).any()) for e in normalized])
    times = np.array(
        [
            np.flatnonzero(e > 1)[0] / (max_length - 1)
            for e, hit, ok in zip(normalized, detected, successful)
            if hit and not ok
        ]
    )
    tp = int(np.sum(detected & ~successful))
    fn = int(np.sum(~detected & ~successful))
    fp = int(np.sum(detected & successful))
    tn = int(np.sum(~detected & successful))
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    twa = 0.0
    if tp + fn:
        twa += float(np.sum(1 - times)) / (tp + fn)
    if tn + fp:
        twa += tn / (tn + fp)
    return {
        "TPR": tpr,
        "TNR": tnr,
        "accuracy": (tp + tn) / len(successful),
        "balanced_accuracy": (tpr + tnr) / 2,
        "avg_detection_time": float(times.mean()) if len(times) else 1.0,
        "std_detection_time": float(times.std()) if len(times) else 0.0,
        "TWA": twa / 2,
        "failures": tp + fn,
        "successes": tn + fp,
    }
