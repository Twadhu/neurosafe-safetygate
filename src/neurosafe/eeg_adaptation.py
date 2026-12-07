"""Participant-specific REST baseline calibration and bounded online drift tracking.

The adapter is intentionally label-safe: online updates require an externally confirmed REST
period and an independent signal-quality check. It never learns from its own predicted labels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


class RestBaselineAdapter:
    """Robustly centre and scale EEG features using a confirmed REST calibration block."""

    def __init__(
        self,
        minimum_rest_trials: int = 5,
        learning_rate: float = 0.05,
        maximum_step_scale: float = 0.25,
        scale_floor: float = 0.05,
        maximum_sample_drift: float = 8.0,
        maximum_baseline_shift: float = 3.0,
        maximum_scale_ratio: float = 4.0,
    ) -> None:
        if minimum_rest_trials < 3:
            raise ValueError("minimum_rest_trials must be at least 3")
        if not 0 < learning_rate <= 0.25:
            raise ValueError("learning_rate must be in (0, 0.25]")
        if not 0 < maximum_step_scale <= 1:
            raise ValueError("maximum_step_scale must be in (0, 1]")
        if not np.isfinite(scale_floor) or scale_floor <= 0:
            raise ValueError("scale_floor must be finite and positive")
        if (
            not np.isfinite(maximum_sample_drift)
            or not np.isfinite(maximum_baseline_shift)
            or maximum_sample_drift <= 0
            or maximum_baseline_shift <= 0
        ):
            raise ValueError("drift limits must be finite and positive")
        if not np.isfinite(maximum_scale_ratio) or maximum_scale_ratio <= 1:
            raise ValueError("maximum_scale_ratio must be finite and greater than 1")

        self.minimum_rest_trials = minimum_rest_trials
        self.learning_rate = learning_rate
        self.maximum_step_scale = maximum_step_scale
        self.scale_floor = scale_floor
        self.maximum_sample_drift = maximum_sample_drift
        self.maximum_baseline_shift = maximum_baseline_shift
        self.maximum_scale_ratio = maximum_scale_ratio
        self.center_: np.ndarray | None = None
        self.initial_center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.update_count = 0
        self.scale_update_count = 0
        self.rejected_update_count = 0
        self.last_scale_drift_score: float | None = None
        self.recalibration_required = False

    def fit(self, rest_features: np.ndarray) -> RestBaselineAdapter:
        """Fit robust centre and scale from explicitly labelled REST calibration trials."""

        values = np.asarray(rest_features, dtype=float)
        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError("rest_features must be a two-dimensional feature matrix")
        if len(values) < self.minimum_rest_trials:
            raise ValueError(
                f"at least {self.minimum_rest_trials} confirmed REST trials are required"
            )
        if not np.isfinite(values).all():
            raise ValueError("rest_features must contain only finite values")

        center = np.median(values, axis=0)
        mad = np.median(np.abs(values - center), axis=0)
        scale = np.maximum(1.4826 * mad, self.scale_floor)
        self.center_ = center.copy()
        self.initial_center_ = center.copy()
        self.scale_ = scale
        self.update_count = 0
        self.scale_update_count = 0
        self.rejected_update_count = 0
        self.last_scale_drift_score: float | None = None
        self.recalibration_required = False
        return self

    def _require_fitted(self) -> tuple[np.ndarray, np.ndarray]:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("RestBaselineAdapter must be fitted before use")
        return self.center_, self.scale_

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Convert one feature vector or a batch to robust REST-relative units."""

        center, scale = self._require_fitted()
        values = np.asarray(features, dtype=float)
        if values.ndim not in (1, 2) or values.shape[-1] != len(center):
            raise ValueError("features must have the fitted feature dimension")
        if not np.isfinite(values).all():
            raise ValueError("features must contain only finite values")
        return (values - center) / scale

    @property
    def baseline_shift_score(self) -> float:
        """Median baseline displacement from the initial calibration, in robust scales."""

        center, scale = self._require_fitted()
        assert self.initial_center_ is not None
        return float(np.median(np.abs(center - self.initial_center_) / scale))

    def observe_rest(
        self,
        feature: np.ndarray,
        *,
        confirmed_rest: bool,
        quality_ok: bool,
    ) -> dict[str, object]:
        """Slowly adapt only during externally confirmed, quality-checked REST periods."""

        center, scale = self._require_fitted()
        value = np.asarray(feature, dtype=float)
        if value.shape != center.shape or not np.isfinite(value).all():
            raise ValueError("feature must be a finite vector matching the fitted dimensions")

        if not confirmed_rest:
            self.rejected_update_count += 1
            return self._update_result(False, "rest_not_confirmed", 0.0)
        if not quality_ok:
            self.rejected_update_count += 1
            return self._update_result(False, "signal_quality_rejected", 0.0)
        if self.recalibration_required:
            self.rejected_update_count += 1
            return self._update_result(False, "recalibration_required", 0.0)

        drift_score = float(np.median(np.abs((value - center) / scale)))
        if drift_score > self.maximum_sample_drift:
            self.rejected_update_count += 1
            return self._update_result(False, "extreme_drift_sample", drift_score)

        maximum_step = self.maximum_step_scale * scale
        bounded_delta = np.clip(value - center, -maximum_step, maximum_step)
        self.center_ = center + self.learning_rate * bounded_delta
        self.update_count += 1

        shift_score = self.baseline_shift_score
        if shift_score > self.maximum_baseline_shift:
            self.recalibration_required = True
        return self._update_result(True, "baseline_updated", drift_score)

    def observe_rest_block(
        self,
        rest_features: np.ndarray,
        *,
        confirmed_rest: bool,
        quality_ok: bool,
    ) -> dict[str, object]:
        """Adapt centre and scale from a multi-trial, externally confirmed REST block.

        Unlike observe_rest, this method estimates dispersion with median absolute deviation.
        Scale changes are bounded in log space so a single block cannot abruptly rescale EEG
        features. Every sample in the block must already have passed the independent quality
        screen represented by quality_ok.
        """

        center, scale = self._require_fitted()
        values = np.asarray(rest_features, dtype=float)
        if values.ndim != 2 or values.shape[1] != len(center):
            raise ValueError("rest_features must be a matrix with the fitted feature dimension")
        if len(values) < self.minimum_rest_trials:
            raise ValueError(
                f"at least {self.minimum_rest_trials} confirmed REST trials are required"
            )
        if not np.isfinite(values).all():
            raise ValueError("rest_features must contain only finite values")

        if not confirmed_rest:
            self.rejected_update_count += 1
            return {
                **self._update_result(False, "rest_not_confirmed", 0.0),
                "scale_updated": False,
                "scale_drift_score": None,
            }
        if not quality_ok:
            self.rejected_update_count += 1
            return {
                **self._update_result(False, "signal_quality_rejected", 0.0),
                "scale_updated": False,
                "scale_drift_score": None,
            }
        if self.recalibration_required:
            self.rejected_update_count += 1
            return {
                **self._update_result(False, "recalibration_required", 0.0),
                "scale_updated": False,
                "scale_drift_score": None,
            }

        block_center = np.median(values, axis=0)
        block_mad = np.median(np.abs(values - block_center), axis=0)
        block_scale = np.maximum(1.4826 * block_mad, self.scale_floor)
        center_drift = float(np.median(np.abs((block_center - center) / scale)))
        scale_ratio = block_scale / scale
        scale_drift = float(np.quantile(np.abs(np.log(scale_ratio)), 0.9))
        self.last_scale_drift_score = scale_drift

        if center_drift > self.maximum_sample_drift:
            self.rejected_update_count += 1
            return {
                **self._update_result(False, "extreme_drift_block", center_drift),
                "scale_updated": False,
                "scale_drift_score": scale_drift,
            }
        if np.any(scale_ratio > self.maximum_scale_ratio) or np.any(
            scale_ratio < 1.0 / self.maximum_scale_ratio
        ):
            self.rejected_update_count += 1
            return {
                **self._update_result(False, "extreme_scale_drift", center_drift),
                "scale_updated": False,
                "scale_drift_score": scale_drift,
            }

        maximum_center_step = self.maximum_step_scale * scale
        bounded_center_delta = np.clip(
            block_center - center, -maximum_center_step, maximum_center_step
        )
        bounded_log_scale_delta = np.clip(
            np.log(scale_ratio),
            -self.maximum_step_scale,
            self.maximum_step_scale,
        )
        self.center_ = center + self.learning_rate * bounded_center_delta
        self.scale_ = np.maximum(
            scale * np.exp(self.learning_rate * bounded_log_scale_delta),
            self.scale_floor,
        )
        self.update_count += 1
        self.scale_update_count += 1

        shift_score = self.baseline_shift_score
        if shift_score > self.maximum_baseline_shift:
            self.recalibration_required = True
        return {
            **self._update_result(True, "baseline_and_scale_updated", center_drift),
            "scale_updated": True,
            "scale_drift_score": scale_drift,
            "median_scale_ratio": float(np.median(scale_ratio)),
        }

    def _update_result(
        self, updated: bool, reason: str, drift_score: float
    ) -> dict[str, object]:
        return {
            "updated": updated,
            "reason": reason,
            "drift_score": float(drift_score),
            "baseline_shift_score": self.baseline_shift_score,
            "recalibration_required": self.recalibration_required,
            "update_count": self.update_count,
            "rejected_update_count": self.rejected_update_count,
        }

    def diagnostics(self) -> dict[str, object]:
        center, _scale = self._require_fitted()
        return {
            "feature_count": len(center),
            "update_count": self.update_count,
            "scale_update_count": self.scale_update_count,
            "last_scale_drift_score": self.last_scale_drift_score,
            "rejected_update_count": self.rejected_update_count,
            "baseline_shift_score": self.baseline_shift_score,
            "recalibration_required": self.recalibration_required,
            "learning_rate": self.learning_rate,
            "maximum_step_scale": self.maximum_step_scale,
            "scale_floor": self.scale_floor,
            "maximum_sample_drift": self.maximum_sample_drift,
            "maximum_baseline_shift": self.maximum_baseline_shift,
            "maximum_scale_ratio": self.maximum_scale_ratio,
        }


def _origin_order_key(origin: object, index: int) -> tuple[str, tuple[int, float | str], int, int]:
    if isinstance(origin, Mapping):
        run = origin.get("run", 0)
        position = origin.get(
            "start_sample",
            origin.get("event_sample", origin.get("trial_index", origin.get("trial", index))),
        )
        session = str(origin.get("session", ""))
    else:
        run = 0
        position = index
        session = ""

    try:
        run_key: tuple[int, float | str] = (0, float(run))
    except (TypeError, ValueError):
        run_key = (1, str(run))
    try:
        sample = int(position)
    except (TypeError, ValueError):
        sample = index
    return session, run_key, sample, index


def quality_flags_from_origins(origins: Sequence[object]) -> np.ndarray:
    """Return per-trial quality flags; legacy origins without a flag remain usable."""

    return np.asarray(
        [
            bool(origin.get("signal_quality_ok", True))
            if isinstance(origin, Mapping)
            else True
            for origin in origins
        ],
        dtype=bool,
    )


def normalize_subjects_with_rest_baseline(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    origins: Sequence[object],
    *,
    rest_trials_per_subject: int = 5,
    minimum_rest_trials: int = 5,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """REST-calibrate each participant and exclude calibration trials from scored data.

    This is a few-shot baseline-calibration protocol, not zero-shot evaluation. The REST labels
    identify a dedicated neutral calibration block; no movement labels from the new participant
    are used to adapt the feature representation.
    """

    values = np.asarray(features, dtype=float)
    targets = np.asarray(labels, dtype=int)
    subject_ids = np.asarray(groups, dtype=int)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("features must be a two-dimensional matrix")
    if targets.shape != (len(values),) or subject_ids.shape != targets.shape:
        raise ValueError("features, labels and groups must have equal trial counts")
    if len(origins) != len(targets):
        raise ValueError("origins must align with feature trials")
    quality_flags = quality_flags_from_origins(origins)
    if not np.isfinite(values[quality_flags]).all():
        raise ValueError("quality-approved features must contain only finite values")
    if rest_trials_per_subject < minimum_rest_trials:
        raise ValueError(
            f"rest_trials_per_subject must be at least {minimum_rest_trials}"
        )

    normalized = np.zeros_like(values)
    evaluation_mask = np.ones(len(values), dtype=bool)
    participant_records = []

    for subject in sorted(int(value) for value in np.unique(subject_ids)):
        subject_indices = np.flatnonzero(subject_ids == subject)
        rest_indices = subject_indices[targets[subject_indices] == 0]
        rest_indices = np.asarray(
            [
                index
                for index in rest_indices
                if (
                    not isinstance(origins[int(index)], Mapping)
                    or bool(origins[int(index)].get("signal_quality_ok", True))
                )
            ],
            dtype=int,
        )
        rest_indices = np.asarray(
            sorted(rest_indices, key=lambda index: _origin_order_key(origins[index], int(index))),
            dtype=int,
        )
        if len(rest_indices) < rest_trials_per_subject:
            raise ValueError(
                f"participant {subject} has {len(rest_indices)} REST trials; "
                f"{rest_trials_per_subject} are required for baseline calibration"
            )

        calibration_indices = rest_indices[:rest_trials_per_subject]
        adapter = RestBaselineAdapter(minimum_rest_trials=minimum_rest_trials)
        adapter.fit(values[calibration_indices])
        quality_subject_indices = subject_indices[quality_flags[subject_indices]]
        normalized[quality_subject_indices] = adapter.transform(values[quality_subject_indices])
        evaluation_mask[calibration_indices] = False
        participant_records.append(
            {
                "participant": subject,
                "calibration_rest_trials": len(calibration_indices),
                "excluded_from_scoring": len(calibration_indices),
                **adapter.diagnostics(),
            }
        )

    metadata = {
        "method": "participant-specific robust REST median/MAD normalization",
        "rest_trials_per_subject": rest_trials_per_subject,
        "minimum_rest_trials": minimum_rest_trials,
        "participants": participant_records,
        "calibration_trials_excluded": int(np.sum(~evaluation_mask)),
        "scored_trials": int(np.sum(evaluation_mask)),
        "online_update_policy": (
            "Update only from externally confirmed REST periods with independent signal-quality "
            "approval. Freeze and request recalibration after extreme or persistent drift."
        ),
    }
    return normalized, evaluation_mask, metadata



def assess_eeg_window_quality(
    window_volts: np.ndarray,
    *,
    maximum_peak_to_peak_uv: float = 250.0,
    minimum_peak_to_peak_uv: float = 0.5,
    maximum_bad_channel_fraction: float = 0.25,
) -> dict[str, object]:
    """Apply a transparent amplitude/flatline screen to one EEG window in SI volts.

    This lightweight screen catches gross clipping and flat channels. It is not a substitute
    for eye-movement, muscle, line-noise or expert artifact review.
    """

    values = np.asarray(window_volts, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] < 10:
        raise ValueError("window_volts must have shape (channels, at least 10 samples)")
    if (
        not np.isfinite(maximum_peak_to_peak_uv)
        or not np.isfinite(minimum_peak_to_peak_uv)
        or not 0 <= minimum_peak_to_peak_uv < maximum_peak_to_peak_uv
    ):
        raise ValueError("peak-to-peak limits must be finite, non-negative and ordered")
    if (
        not np.isfinite(maximum_bad_channel_fraction)
        or not 0 <= maximum_bad_channel_fraction <= 1
    ):
        raise ValueError("maximum_bad_channel_fraction must be in [0, 1]")

    if not np.isfinite(values).all():
        return {
            "signal_quality_ok": False,
            "signal_quality_reason": "non_finite_samples",
            "bad_channel_count": int(values.shape[0]),
            "bad_channel_fraction": 1.0,
            "median_peak_to_peak_uv": None,
            "maximum_peak_to_peak_uv": None,
        }

    peak_to_peak_uv = np.ptp(values, axis=-1) * 1e6
    bad_channels = (peak_to_peak_uv < minimum_peak_to_peak_uv) | (
        peak_to_peak_uv > maximum_peak_to_peak_uv
    )
    bad_fraction = float(np.mean(bad_channels))
    quality_ok = bad_fraction <= maximum_bad_channel_fraction
    return {
        "signal_quality_ok": bool(quality_ok),
        "signal_quality_reason": (
            "amplitude_and_flatline_screen_passed"
            if quality_ok
            else "too_many_flat_or_high_amplitude_channels"
        ),
        "bad_channel_count": int(np.sum(bad_channels)),
        "bad_channel_fraction": bad_fraction,
        "median_peak_to_peak_uv": float(np.median(peak_to_peak_uv)),
        "maximum_peak_to_peak_uv": float(np.max(peak_to_peak_uv)),
    }
