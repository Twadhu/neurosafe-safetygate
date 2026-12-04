"""Train and audit a five-class motor-imagery model from PhysioNet EEGMMIDB EDFs.

Point --edf-root at a directory containing S001 through S010. Only imagery
runs 04, 06, 08, 10, 12 and 14 are used. Calibration uses S008 runs 04/06 and validation uses 08/10.
The final test uses separate S008 runs 12/14.
"""

import argparse
import base64
import gzip
import json
from pathlib import Path

import mne
import numpy as np
from mne.datasets import eegbci
from scipy.signal import butter, sosfilt_zi, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

RUNS = (4, 6, 8, 10, 12, 14)
CLASSES = ("REST", "LEFT_FIST", "RIGHT_FIST", "BOTH_FISTS", "BOTH_FEET")
TEST = 8
CALIBRATION = (4, 6)
VALIDATION = (8, 10)
TEST_RUNS = (12, 14)


def features(data, filters):
    return np.concatenate(
        [np.log(np.var(sosfiltfilt(sos, data), axis=-1) + 1e-20) for sos in filters]
    )


def load(root, filters, subject_id):
    channels = None
    rows = []
    for subject in sorted(set(range(1, 11)) | {subject_id}):
        for run in RUNS:
            stem = f"S{subject:03d}"
            raw = mne.io.read_raw_edf(root / stem / f"{stem}R{run:02d}.edf", verbose="ERROR")
            eegbci.standardize(raw)
            raw.pick("eeg")
            channels = channels or raw.ch_names
            if channels != raw.ch_names or raw.info["sfreq"] != 160 or len(channels) != 64:
                raise ValueError("Unexpected EEG montage")
            names = {"T0": 0, "T1": 1 if run % 4 == 0 else 3, "T2": 2 if run % 4 == 0 else 4}
            annotations = [
                (onset, dur, names[label])
                for onset, dur, label in zip(
                    raw.annotations.onset,
                    raw.annotations.duration,
                    raw.annotations.description,
                    strict=True,
                )
                if label in names
            ]
            signal = raw.get_data()
            for k, (onset, duration, label) in enumerate(annotations):
                start = round(onset * 160) + 160
                stop = start + 400
                next_cue = (
                    round(annotations[k + 1][0] * 160) if k + 1 < len(annotations) else raw.n_times
                )
                if stop > min(round((onset + duration) * 160), next_cue, raw.n_times):
                    continue
                window = signal[:, start:stop]
                if np.max(np.abs(window)) > 0.01 or (np.ptp(window, axis=1) < 1e-12).any():
                    continue
                rows.append(
                    (
                        subject,
                        run,
                        start,
                        label,
                        features(window, filters),
                        window.copy() if subject == subject_id else None,
                    )
                )
    return channels, rows


def decisions(p, threshold, margin):
    rank = np.sort(p, axis=1)
    return np.where(
        (rank[:, -1] >= threshold) & (rank[:, -1] - rank[:, -2] >= margin), p.argmax(axis=1), 0
    )


def rates(labels, output):
    active, rest = labels != 0, labels == 0
    correct = np.mean(output[active] == labels[active])
    wrong = np.mean((output[active] != labels[active]) & (output[active] != 0))
    false_motion = np.mean(output[rest] != 0)
    return float(correct), float(wrong), float(false_motion)


def build(root, output, subject_id=TEST):
    filters = [
        butter(4, band, btype="bandpass", fs=160, output="sos") for band in ((8, 13), (13, 30))
    ]
    channels, rows = load(root, filters, subject_id)
    ids = np.array([row[0] for row in rows])
    labels = np.array([row[3] for row in rows])
    x = np.stack([row[4] for row in rows])
    runs = np.array([row[1] for row in rows])
    val = (ids == subject_id) & np.isin(runs, VALIDATION)
    held = (ids == subject_id) & np.isin(runs, TEST_RUNS)
    calibrate = (ids == subject_id) & np.isin(runs, CALIBRATION)
    best = None
    for contribution in (0, 0.1, 0.4):
        fit = calibrate if not contribution else calibrate | (ids != subject_id)
        weights = np.where(
            calibrate[fit], 1.0, contribution * calibrate.sum() / max(1, (ids != subject_id).sum())
        )
        scale = StandardScaler().fit(x[fit], sample_weight=weights)
        for c in (0.001, 0.01, 0.1, 1, 10):
            model = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=42)
            model.fit(scale.transform(x[fit]), labels[fit], sample_weight=weights)
            scores = model.predict_proba(scale.transform(x[val]))
            for threshold in np.linspace(0.25, 0.8, 23):
                for margin in (0.05, 0.1, 0.15, 0.2, 0.25):
                    prediction = decisions(scores, threshold, margin)
                    correct, wrong, false = rates(labels[val], prediction)
                    if false > 0.1:
                        continue
                    key = (correct, -wrong, -false, -contribution, -c, threshold, margin)
                    if best is None or key > best[0]:
                        best = (key, model, scale, fit, float(threshold), margin)
    if best is None:
        raise RuntimeError("No gate met the validation criterion")
    _, model, scale, fit, threshold, margin = best
    cases = []
    for row, exact in zip(
        (row for row, selected in zip(rows, held, strict=True) if selected),
        model.predict_proba(scale.transform(x[held])),
        strict=True,
    ):
        _, run, start, label, _, window = row
        indices = [channels.index(name) for name in ["C3", "C4", "Cz"]]
        case = {
            "run": run,
            "sample": start,
            "cue": CLASSES[label],
            "p": exact.round(9).tolist(),
            "traces": (window[indices, ::4] * 1e6).round(2).tolist(),
        }
        # Preserve actual EDF digital precision at a 0.1 µV storage step.
        if (
            not any(c["cue"] == case["cue"] and "raw_uv_i16le" in c for c in cases)
            and np.max(np.abs(window)) < 0.003
        ):
            case["raw_uv_i16le"] = base64.b64encode(
                np.rint(window * 1e7).astype("<i2").tobytes()
            ).decode()
        cases.append(case)
    p = np.array([case["p"] for case in cases])
    summary = {
        "top1_accuracy": float(np.mean(p.argmax(axis=1) == labels[held])),
        "motion_correct_wrong_and_rest_false": rates(labels[held], decisions(p, threshold, margin)),
        "calibration_subject": subject_id,
        "calibration_runs": list(CALIBRATION),
        "validation_runs": list(VALIDATION),
        "held_out_runs": list(TEST_RUNS),
        "windows": {"fit": int(fit.sum()), "validation": int(val.sum()), "test": int(held.sum())},
    }
    data = {
        "subject": subject_id,
        "threshold": threshold,
        "margin": margin,
        "classes": CLASSES,
        "cases": cases,
        "channels": channels,
        "fit": np.unique(ids[fit]).tolist(),
        "validation_runs": list(VALIDATION),
        "mean": scale.mean_.tolist(),
        "scale": scale.scale_.tolist(),
        "weights": model.coef_.tolist(),
        "bias": model.intercept_.tolist(),
        "raw_step_v": 1e-7,
        "trace_channels": ["C3", "C4", "Cz"],
        "filters": [{"sos": sos.tolist(), "zi": sosfilt_zi(sos).tolist()} for sos in filters],
        "evaluation": summary,
        "dataset": "https://doi.org/10.13026/C28G6P",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, separators=(",", ":")).encode("utf-8")
    output.write_bytes(gzip.compress(payload, mtime=0))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edf-root", type=Path, required=True)
    parser.add_argument("--subject", type=int, default=TEST)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/limb_lab/physionet_s008_v4.json.gz",
    )
    options = parser.parse_args()
    build(options.edf_root, options.output, options.subject)
