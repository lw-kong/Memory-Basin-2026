"""Phase-independent classification of periodic attractor rollouts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClassificationResult:
    matched: bool
    attractor_i: int
    attractor_id: str
    best_shift: int
    best_nrmse: float
    all_best_nrmse: np.ndarray
    all_best_shift: np.ndarray

    def as_dict(self) -> dict:
        return {
            "matched": self.matched,
            "attractor_i": self.attractor_i,
            "attractor_id": self.attractor_id,
            "best_shift": self.best_shift,
            "best_nrmse": self.best_nrmse,
            "all_best_nrmse": self.all_best_nrmse,
            "all_best_shift": self.all_best_shift,
        }


def nrmse_against_periodic_reference(
    trajectory: np.ndarray,
    reference: np.ndarray,
    shift: int,
    eps: float = 1e-12,
) -> float:
    """Compute mean per-component NRMSE after wrapping the reference by `shift`."""
    pred = np.asarray(trajectory, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if pred.ndim != 2 or ref.ndim != 2:
        raise ValueError("trajectory and reference must both be 2D arrays")
    if pred.shape[1] != ref.shape[1]:
        raise ValueError("trajectory and reference dimensions do not match")
    indices = (np.arange(pred.shape[0], dtype=np.int64) + int(shift)) % ref.shape[0]
    target = ref[indices]
    std = np.maximum(ref.std(axis=0), eps)
    per_dim = np.sqrt(np.mean(((pred - target) / std) ** 2, axis=0))
    return float(np.mean(per_dim))


def best_periodic_match(
    trajectory: np.ndarray,
    reference: np.ndarray,
    max_shifts: int | None = None,
) -> tuple[float, int]:
    """Return the best NRMSE and phase shift for one periodic reference."""
    ref = np.asarray(reference)
    n_shifts = ref.shape[0] if max_shifts is None else min(int(max_shifts), ref.shape[0])
    if n_shifts <= 0:
        raise ValueError("reference must contain at least one point")
    best_score = float("inf")
    best_shift = -1
    for shift in range(n_shifts):
        score = nrmse_against_periodic_reference(trajectory, ref, shift)
        if score < best_score:
            best_score = score
            best_shift = shift
    return best_score, best_shift


def classify_trajectory(
    trajectory: np.ndarray,
    references: np.ndarray,
    labels: list[str] | None = None,
    threshold: float = 1.0,
    max_shifts: int | None = None,
) -> ClassificationResult:
    """Classify a 3D rollout by phase-scanning all periodic references."""
    pred = np.asarray(trajectory, dtype=np.float64)
    refs = np.asarray(references, dtype=np.float64)
    if pred.ndim != 2:
        raise ValueError("trajectory must have shape (time, dim)")
    if refs.ndim != 3:
        raise ValueError("references must have shape (attractor, time, dim)")
    if pred.shape[1] != refs.shape[2]:
        raise ValueError("trajectory dim does not match reference dim")
    if not np.isfinite(pred).all():
        n_attr = refs.shape[0]
        return ClassificationResult(
            matched=False,
            attractor_i=-1,
            attractor_id="unmatched",
            best_shift=-1,
            best_nrmse=float("inf"),
            all_best_nrmse=np.full(n_attr, np.inf, dtype=np.float64),
            all_best_shift=np.full(n_attr, -1, dtype=np.int64),
        )

    n_attr = refs.shape[0]
    fallback_labels = labels or [f"attractor_{i:02d}" for i in range(n_attr)]
    if len(fallback_labels) != n_attr:
        raise ValueError("labels length must match number of references")

    all_scores = np.empty(n_attr, dtype=np.float64)
    all_shifts = np.empty(n_attr, dtype=np.int64)
    for attractor_i in range(n_attr):
        score, shift = best_periodic_match(pred, refs[attractor_i], max_shifts=max_shifts)
        all_scores[attractor_i] = score
        all_shifts[attractor_i] = shift

    best_i = int(np.argmin(all_scores))
    best_score = float(all_scores[best_i])
    matched = best_score <= float(threshold)
    return ClassificationResult(
        matched=matched,
        attractor_i=best_i if matched else -1,
        attractor_id=fallback_labels[best_i] if matched else "unmatched",
        best_shift=int(all_shifts[best_i]) if matched else -1,
        best_nrmse=best_score,
        all_best_nrmse=all_scores,
        all_best_shift=all_shifts,
    )

