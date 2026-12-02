"""Load and inspect the Carnegie Mellon individual-finger EEG-BCI dataset.

The dataset files are not distributed with NeuroSafe. This module reads the
MATLAB files after the user downloads and extracts the Figshare dataset.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

FINGER_BCI_DOI = "10.1184/R1/29104040"
FINGER_BCI_VERSION = "2"
FINGER_LABELS = {
    1: "THUMB",
    2: "INDEX",
    3: "MIDDLE",
    4: "PINKY",
}
FINGER_CLASS_SUBSETS = {
    2: (1, 4),       # Thumb versus pinky, matching the published binary task.
    3: (1, 2, 4),    # Thumb, index, and pinky.
    4: (1, 2, 3, 4), # Thumb, index, middle, and pinky.
}


@dataclass(frozen=True)
class FingerBCITrial:
    """One labelled finger trial, kept at its original sampling rate."""

    subject: int
    task: str
    session: str
    source_file: str
    trial_index: int
    finger_code: int
    finger: str
    sampling_rate_hz: float
    signal: np.ndarray


@dataclass(frozen=True)
class FingerBCIWindow:
    """A fixed-length window cut from one trial."""

    subject: int
    task: str
    session: str
    source_file: str
    trial_index: int
    window_index: int
    start_sample: int
    finger_code: int
    finger: str
    sampling_rate_hz: float
    signal: np.ndarray


def _unwrap_singleton(value):
    while isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]
    return value


def _record_field(record, field: str):
    if isinstance(record, np.void) and record.dtype.names and field in record.dtype.names:
        return record[field]
    if isinstance(record, dict) and field in record:
        return record[field]
    raise ValueError(f"MATLAB record is missing the '{field}' field")


def _mat_text(value) -> str:
    value = _unwrap_singleton(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    if isinstance(value, str):
        return value.strip()
    array = np.asarray(value)
    if array.dtype.kind in {"U", "S"}:
        return "".join(str(part) for part in array.reshape(-1)).strip()
    return str(value).strip()


def _mat_number(value, field: str) -> float:
    array = np.asarray(_unwrap_singleton(value))
    if array.size != 1:
        raise ValueError(f"MATLAB field '{field}' must contain one numeric value")
    number = float(array.reshape(-1)[0])
    if not np.isfinite(number):
        raise ValueError(f"MATLAB field '{field}' is not finite")
    return number


def _loadmat(path: Path, variable_names: list[str]):
    try:
        from scipy.io import loadmat
    except ImportError as exc:
        raise RuntimeError(
            "SciPy is required for the finger dataset. Install it with: pip install -e '.[eeg]'"
        ) from exc
    return loadmat(path, variable_names=variable_names)


def _subject_id(path: Path) -> int:
    for part in path.parts:
        match = re.fullmatch(r"S(\d{1,2})", part, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    raise ValueError(f"Cannot determine participant ID from path: {path}")


def _session_id(path: Path) -> str:
    for part in path.parts:
        match = re.search(r"sess(?:ion)?[_-]?0*(\d+)", part, flags=re.IGNORECASE)
        if match:
            return f"session_{int(match.group(1)):02d}"
    return "offline"


def discover_finger_bci_files(
    data_dir: str | Path,
    task: str = "MI",
    subjects: list[int] | tuple[int, ...] | set[int] | None = None,
    session: str | int | None = "offline",
) -> list[Path]:
    """Find MAT files using the S01/.../Imagery or Movement folder layout.

    session='offline' selects the initial offline session, an integer selects
    one online SessNN folder, and None or 'all' selects every matching session.
    """
    task = task.upper()
    if task not in {"MI", "ME"}:
        raise ValueError("task must be 'MI' (motor imagery) or 'ME' (motor execution)")
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"Finger-BCI data folder was not found: {root}. "
            "Download the dataset from https://doi.org/10.1184/R1/29104040 "
            "and extract it under this folder."
        )

    selected_subjects = None if subjects is None else {int(value) for value in subjects}
    task_token = "imagery" if task == "MI" else "movement"
    selected_files: list[Path] = []

    for subject_dir in sorted(root.iterdir()):
        if not subject_dir.is_dir():
            continue
        try:
            subject = _subject_id(subject_dir)
        except ValueError:
            continue
        if selected_subjects is not None and subject not in selected_subjects:
            continue

        for path in sorted(subject_dir.rglob("*.mat")):
            parts = [part.lower() for part in path.parts]
            if not any(task_token in part for part in parts):
                continue
            session_tags = [
                int(match.group(1))
                for part in parts
                for match in re.finditer(r"sess(?:ion)?[_-]?0*(\d+)", part)
            ]
            if session == "offline" and session_tags:
                continue
            if isinstance(session, int) and session not in session_tags:
                continue
            if session not in {"offline", "all", None} and not isinstance(session, int):
                raise ValueError("session must be 'offline', 'all', None, or an integer")
            selected_files.append(path)

    if not selected_files:
        raise FileNotFoundError(
            f"No {task} MATLAB files found for the requested participants/session under {root}"
        )
    return selected_files


def _parse_events(event_array: np.ndarray) -> list[tuple[str, int, int]]:
    if event_array.dtype.names is None:
        raise ValueError("The MATLAB 'event' variable is not a structured event array")
    parsed: list[tuple[str, int, int]] = []
    for record in event_array.reshape(-1):
        event_type = _mat_text(_record_field(record, "type"))
        sample = int(_mat_number(_record_field(record, "sample"), "event.sample"))
        value = int(_mat_number(_record_field(record, "value"), "event.value"))
        parsed.append((event_type, sample, value))
    return parsed


def _extract_eeg(mat: dict, path: Path, expected_channels: int | None):
    if "eeg" not in mat:
        raise ValueError(f"Missing 'eeg' variable in {path}")
    eeg_array = np.asarray(mat["eeg"])
    if eeg_array.dtype.names is None or eeg_array.size == 0:
        raise ValueError(f"Unexpected MATLAB 'eeg' structure in {path}")
    eeg_record = eeg_array.reshape(-1)[0]
    signal = np.asarray(_unwrap_singleton(_record_field(eeg_record, "data")), dtype=np.float32)
    sampling_rate = _mat_number(_record_field(eeg_record, "fsample"), "eeg.fsample")
    signal = np.squeeze(signal)
    if signal.ndim != 2:
        raise ValueError(f"EEG data in {path} must be a 2D channels-by-samples array")
    if signal.shape[0] > signal.shape[1]:
        raise ValueError(
            f"EEG data in {path} appears transposed; expected channels on axis 0"
        )
    if expected_channels is not None and signal.shape[0] != expected_channels:
        raise ValueError(
            f"Expected {expected_channels} EEG channels in {path}, found {signal.shape[0]}"
        )
    if sampling_rate <= 0:
        raise ValueError(f"Invalid sampling rate in {path}: {sampling_rate}")
    if not np.isfinite(signal).all():
        raise ValueError(f"EEG data in {path} contains non-finite samples")
    return signal, sampling_rate


def _trials_from_file(
    path: Path,
    task: str,
    allowed_labels: set[int],
    max_trial_seconds: float,
    common_average_reference: bool,
    expected_channels: int | None,
) -> Iterator[FingerBCITrial]:
    mat = _loadmat(path, ["eeg", "event"])
    if "event" not in mat:
        raise ValueError(f"Missing 'event' variable in {path}")
    signal, sampling_rate = _extract_eeg(mat, path, expected_channels)
    events = _parse_events(np.asarray(mat["event"]))

    targets: list[tuple[int, int]] = []
    trial_ends: list[int] = []
    for event_type, sample, value in events:
        if event_type.lower() == "target":
            if value not in FINGER_LABELS:
                raise ValueError(f"Unknown finger target code {value} in {path}")
            targets.append((sample - 1, value))
        elif event_type.lower() == "trialend":
            trial_ends.append(sample - 1)

    subject = _subject_id(path)
    session = _session_id(path)
    end_index = 0
    max_samples = int(round(max_trial_seconds * sampling_rate))

    for trial_index, (start, label) in enumerate(targets):
        while end_index < len(trial_ends) and trial_ends[end_index] <= start:
            end_index += 1
        if end_index >= len(trial_ends):
            raise ValueError(f"Target event has no following TrialEnd event in {path}")
        stop = min(trial_ends[end_index], start + max_samples, signal.shape[1])
        end_index += 1
        if start < 0 or stop <= start:
            raise ValueError(f"Invalid trial boundaries in {path}: start={start}, stop={stop}")
        if label not in allowed_labels:
            continue

        trial_signal = signal[:, start:stop].copy()
        if common_average_reference:
            trial_signal -= trial_signal.mean(axis=0, keepdims=True)
        yield FingerBCITrial(
            subject=subject,
            task=task,
            session=session,
            source_file=str(path),
            trial_index=trial_index,
            finger_code=label,
            finger=FINGER_LABELS[label],
            sampling_rate_hz=sampling_rate,
            signal=trial_signal,
        )


def iter_finger_bci_trials(
    data_dir: str | Path,
    task: str = "MI",
    subjects: list[int] | tuple[int, ...] | set[int] | None = None,
    session: str | int | None = "offline",
    class_count: int = 4,
    max_trial_seconds: float = 5.0,
    common_average_reference: bool = True,
    expected_channels: int | None = 128,
) -> Iterator[FingerBCITrial]:
    """Yield trials one file at a time to avoid loading the full 502 GB dataset."""
    if class_count not in FINGER_CLASS_SUBSETS:
        raise ValueError("class_count must be 2, 3, or 4")
    if max_trial_seconds <= 0:
        raise ValueError("max_trial_seconds must be positive")
    allowed_labels = set(FINGER_CLASS_SUBSETS[class_count])
    for path in discover_finger_bci_files(data_dir, task, subjects, session):
        yield from _trials_from_file(
            path,
            task.upper(),
            allowed_labels,
            max_trial_seconds,
            common_average_reference,
            expected_channels,
        )


def iter_finger_bci_windows(
    trials: Iterator[FingerBCITrial],
    window_seconds: float = 1.0,
    step_seconds: float = 0.125,
    output_sampling_rate_hz: float | None = 100.0,
) -> Iterator[FingerBCIWindow]:
    """Yield overlapping windows; defaults match the paper's 1 s / 125 ms setup."""
    if window_seconds <= 0 or step_seconds <= 0:
        raise ValueError("window_seconds and step_seconds must be positive")
    if output_sampling_rate_hz is not None and output_sampling_rate_hz <= 0:
        raise ValueError("output_sampling_rate_hz must be positive or None")

    try:
        from scipy.signal import resample
    except ImportError as exc:
        raise RuntimeError("SciPy is required to resample finger EEG windows") from exc

    for trial in trials:
        source_window_samples = int(round(window_seconds * trial.sampling_rate_hz))
        source_step_samples = int(round(step_seconds * trial.sampling_rate_hz))
        if source_window_samples <= 0 or source_step_samples <= 0:
            raise ValueError("Window and step settings are too small for the source sampling rate")
        output_samples = (
            None
            if output_sampling_rate_hz is None
            else int(round(window_seconds * output_sampling_rate_hz))
        )
        for window_index, start in enumerate(
            range(0, trial.signal.shape[1] - source_window_samples + 1, source_step_samples)
        ):
            window = trial.signal[:, start : start + source_window_samples].copy()
            if output_samples is not None:
                window = resample(window, output_samples, axis=1).astype(np.float32)
                output_rate = float(output_sampling_rate_hz)
            else:
                output_rate = trial.sampling_rate_hz
            yield FingerBCIWindow(
                subject=trial.subject,
                task=trial.task,
                session=trial.session,
                source_file=trial.source_file,
                trial_index=trial.trial_index,
                window_index=window_index,
                start_sample=start,
                finger_code=trial.finger_code,
                finger=trial.finger,
                sampling_rate_hz=output_rate,
                signal=window,
            )


def inspect_finger_bci_dataset(
    data_dir: str | Path,
    task: str = "MI",
    subjects: list[int] | tuple[int, ...] | set[int] | None = None,
    session: str | int | None = "offline",
    class_count: int = 4,
) -> dict[str, object]:
    """Count labelled trials from event metadata without loading the large EEG arrays."""
    if class_count not in FINGER_CLASS_SUBSETS:
        raise ValueError("class_count must be 2, 3, or 4")
    allowed_labels = set(FINGER_CLASS_SUBSETS[class_count])
    files = discover_finger_bci_files(data_dir, task, subjects, session)
    counts: Counter[str] = Counter()
    participant_counts: Counter[int] = Counter()

    for path in files:
        mat = _loadmat(path, ["event"])
        if "event" not in mat:
            raise ValueError(f"Missing 'event' variable in {path}")
        subject = _subject_id(path)
        for event_type, _, label in _parse_events(np.asarray(mat["event"])):
            if event_type.lower() == "target" and label in allowed_labels:
                counts[FINGER_LABELS[label]] += 1
                participant_counts[subject] += 1

    return {
        "dataset": "EEG-BCI Dataset for Real-time Robotic Hand Control at Individual Finger Level",
        "doi": FINGER_BCI_DOI,
        "version": FINGER_BCI_VERSION,
        "task": task.upper(),
        "session": "all" if session is None or session == "all" else session,
        "class_count": class_count,
        "subjects_found": sorted(participant_counts),
        "files_found": len(files),
        "target_trials_by_finger": dict(sorted(counts.items())),
        "target_trials_total": int(sum(counts.values())),
        "participant_trial_counts": {
            str(subject): int(count) for subject, count in sorted(participant_counts.items())
        },
        "note": "Counts come from event metadata; EEG signal arrays were not loaded.",
    }
