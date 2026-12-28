"""Analysis Charts - Time Series tab: transient extraction, DSP filtering, FFT/PSD, damping identification, and audio/CSV export.

A signal window works on a time history of the last analysis (:func:`history`), or on the values
typed in its panel. With neither it says so: it never shows a signal of its own."""

from __future__ import annotations

import csv
import io
import json
import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from saengine.features import (
    FeatureContext,
    FeatureInputError,
    feature,
    number,
    result,
    select,
    story_results,
    table,
    table_results,
    text,
)
from saengine.features.fem_charts_envelopes import listed
from saengine.features.fem_common import (
    export_fem_file,
    parse_series,
    require_results,
    results_dir,
)
from saengine.structural import spectral_matching

G = 9.80665
NO_HISTORY = (
    "The last analysis has no time history. Add one (Project Settings, Analysis model, Time "
    "histories) and run the analysis."
)
#: (key of the results, factor from m and s, unit, name)
QUANTITIES = {
    "disp": ("disp", 1e3, "mm", "displacement"),
    "vel": ("vel", 1e3, "mm/s", "velocity"),
    "accel": ("accel", 1.0, "m/s²", "acceleration"),
}
AXES = "XYZ"


# ─────────────────────────────── time histories of the run ───────────────────────────────


@dataclass(frozen=True)
class History:
    """One response over time: ``values`` in ``unit`` at ``time`` [s], and what it is."""

    time: np.ndarray
    values: np.ndarray
    unit: str
    name: str  # "displacement X"
    point: str
    case: str

    @property
    def dt(self) -> float:
        return float(np.median(np.diff(self.time))) if len(self.time) > 1 else 0.0

    @property
    def source(self) -> str:
        return f"{self.case}: {self.name} of {self.point}"


def transient_entries(ctx: FeatureContext) -> list[dict[str, Any]]:
    """The time histories of the last analysis, refused in plain words without any."""
    require_results(ctx)
    try:
        return table_results.entries(ctx, "history:0")
    except FeatureInputError as error:
        raise FeatureInputError(NO_HISTORY) from error


def _loaded(ctx: FeatureContext, entry: dict[str, Any]) -> Any:
    from saengine.structural.results import load_cached

    out_dir, _ = require_results(ctx)
    manifest = json.loads((Path(out_dir) / "manifest.json").read_text(encoding="utf-8"))
    kept = next(e for e in manifest["cases"] if f"case:{e['case_id']}" == entry["key"])
    return load_cached(kept, out_dir)


def point_name(ctx: FeatureContext, node: int) -> str:
    """``B-3, Level 2 (node 57)``."""
    from saengine.fem import result_tables

    _, model_path = require_results(ctx)
    model = result_tables._model(model_path)
    if node not in model.coords:
        raise FeatureInputError(f"The model has no node {node}.")
    return f"{model.names.point(model.coords[node])} (node {node})"


def roof_node(ctx: FeatureContext, entry: dict[str, Any]) -> int:
    """The roof node that moves most in this time history."""
    found = story_results.view(*require_results(ctx)).get("histories") or []
    node = next((h["node"] for h in found if h["key"] == entry["key"]), None)
    if node is None:
        raise FeatureInputError(f"{entry['label']} has no history of a roof node. Give a node.")
    return int(node)


def ground_acceleration(ctx: FeatureContext, entry: dict[str, Any], times: np.ndarray) -> Any:
    """The ground acceleration of the case at ``times``, (steps, X Y Z) [m/s²]; None when the
    record cannot be read."""
    from saengine.structural import records
    from saengine.structural.linear_time_history import transient_cases

    _, model_path = require_results(ctx)
    project = json.loads(Path(model_path).read_text(encoding="utf-8"))
    case = next((c for c in transient_cases(project) if f"case:{c['id']}" == entry["key"]), None)
    if case is None:
        return None
    ground = np.zeros((len(times), 3))
    for direction, series in case["excitations"]:
        found = records.ground_acceleration(project, Path(model_path).parent, series)
        if found is None:
            return None
        dt, values = found
        ground[:, direction - 1] += np.interp(times, dt * np.arange(len(values)), values, right=0.0)
    return ground


def _axis_of(values: np.ndarray, axis: str) -> int:
    """The column of X, Y or Z; ``auto``: the one with the largest value."""
    return AXES.index(axis) if axis in AXES else int(np.argmax(np.abs(values).max(axis=0)))


def _case_ground(ctx: FeatureContext, entry: dict[str, Any], times: np.ndarray) -> np.ndarray:
    ground = ground_acceleration(ctx, entry, times)
    if ground is None:
        raise FeatureInputError(f"The ground motion of {entry['label']} cannot be read.")
    return ground


def history(
    ctx: FeatureContext,
    case: str = "",
    node: int = 0,
    quantity: str = "disp",
    axis: str = "auto",
) -> History:
    """A response of the run over time. ``node`` 0: the roof node that moves most. Displacements
    are from the position under the dead loads; the acceleration is the absolute one (with the
    ground's); ``ground``: the ground acceleration itself."""
    found = transient_entries(ctx)
    entry = table_results.choose(found, case) if case.strip() else found[0]
    results = _loaded(ctx, entry)
    times = np.asarray(results.time(), dtype=float)
    label = str(entry["label"])
    if quantity == "ground":
        ground = _case_ground(ctx, entry, times)
        k = _axis_of(ground, axis)
        return History(
            times, ground[:, k], "m/s²", f"ground acceleration {AXES[k]}", "the base", label
        )
    source, factor, unit, name = QUANTITIES[quantity]
    node = int(node) or roof_node(ctx, entry)
    point = point_name(ctx, node)
    try:
        values = np.asarray(getattr(results, f"node_{source}_history")(node), dtype=float)[:, :3]
    except (KeyError, ValueError) as error:
        raise FeatureInputError(f"{label} kept no {name} of node {node}.") from error
    if quantity == "disp":
        values = values - values[0]
    if quantity == "accel":
        values = values + _case_ground(ctx, entry, times)[: len(values)]
        name = "absolute acceleration"
    k = _axis_of(values, axis)
    times = times[: len(values)]
    return History(times, factor * values[:, k], unit, f"{name} {AXES[k]}", point, label)


def peaks(found: History) -> dict[str, Any]:
    """The greatest and least value with their times, and the largest magnitude."""
    i, j = int(np.argmax(found.values)), int(np.argmin(found.values))
    k = i if abs(found.values[i]) >= abs(found.values[j]) else j
    return {
        "maxVal": float(found.values[i]),
        "tMaxS": float(found.time[i]),
        "minVal": float(found.values[j]),
        "tMinS": float(found.time[j]),
        "peakAbs": float(abs(found.values[k])),
        "tPeakS": float(found.time[k]),
    }


def case_field(key: str = "caseName", label: str = "Time history") -> Any:
    return text(key, label, "", help="Name of the time history case. Blank: the first one.")


def node_field() -> Any:
    return number(
        "nodeId",
        "Node (0 = roof node that moves most)",
        0,
        min=0,
    )


def quantity_field(default: str = "disp") -> Any:
    return select(
        "quantity",
        "Response",
        [
            ("disp", "Displacement"),
            ("vel", "Velocity"),
            ("accel", "Absolute acceleration"),
            ("ground", "Ground acceleration"),
        ],
        default,
    )


def axis_field() -> Any:
    return select(
        "axis", "Direction", [("auto", "Largest"), ("X", "X"), ("Y", "Y"), ("Z", "Z")], "auto"
    )


# ─────────────────────────────── the signal of a window ───────────────────────────────


@dataclass(frozen=True)
class Signal:
    dt: float
    values: np.ndarray
    unit: str
    source: str
    start: float = 0.0  # time of the first value [s]

    @property
    def time(self) -> np.ndarray:
        return self.start + np.arange(len(self.values)) * self.dt


def series_field(key: str = "series", label: str = "Signal values") -> Any:
    return text(
        key,
        f"{label} (blank = time history of the last analysis)",
        "",
        help="Values separated by commas, or time and value pairs separated by semicolons.",
    )


def dt_field() -> Any:
    return number("dtS", "Time step Δt of typed values", 0.02, unit="s", min=0.001)


def signal_fields(default: str = "disp", label: str = "Signal values") -> list[Any]:
    return [
        series_field(label=label),
        dt_field(),
        case_field(),
        node_field(),
        quantity_field(default),
        axis_field(),
    ]


def signal(ctx: FeatureContext, values: dict[str, Any], quantity: str = "") -> Signal:
    """The typed values when there are any, else the chosen time history of the last analysis."""
    raw = values["series"].strip()
    if raw:
        dt, typed = parse_series(raw, values["dtS"], "Time series")
        return Signal(dt, typed, "", "Values entered")
    if results_dir(ctx) is None:
        raise FeatureInputError("Enter the signal values, or run an analysis with a time history.")
    found = history(
        ctx, values["caseName"], values["nodeId"], quantity or values["quantity"], values["axis"]
    )
    return _sampled(found)


def _sampled(found: History) -> Signal:
    if len(found.values) < 2:
        raise FeatureInputError(f"{found.case} has fewer than two steps.")
    return Signal(found.dt, found.values, found.unit, found.source, float(found.time[0]))


def _column(key: str, title: str, unit: str) -> tuple[str, ...]:
    return (key, title, unit) if unit else (key, title)


def _single_sided(spectrum: np.ndarray, n: int) -> np.ndarray:
    """The factor of each bin of a real transform: 2, but for zero frequency and, with an even
    number of samples, the last bin, which have no mirror."""
    factor = np.full(len(spectrum), 2.0)
    factor[0] = 1.0
    if n % 2 == 0:
        factor[-1] = 1.0
    return factor


# ─────────────────────────────── the windows ───────────────────────────────


@feature(
    "femChartsTimeSeries.selectNode",
    "Select Node",
    part="fem",
    fields=[
        number("nodeId", "Target node ID (0 = roof node that moves most)", 0, min=0),
        case_field(),
    ],
    requires_project=True,
)
def select_node(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Show the peak displacements, velocities and accelerations of a node with their times."""
    found = transient_entries(ctx)
    entry = table_results.choose(found, values["caseName"]) if values["caseName"] else found[0]
    node = int(values["nodeId"]) or roof_node(ctx, entry)
    rows = []
    for quantity in QUANTITIES:
        for axis in AXES:
            one = history(ctx, entry["key"], node, quantity, axis)
            rows.append(
                {"response": one.name[0].upper() + one.name[1:], "unit": one.unit, **peaks(one)}
            )
    moved = max(rows[:3], key=lambda r: r["peakAbs"])
    return result(
        summary={
            "case": entry["label"],
            "point": point_name(ctx, node),
            "peakDisplacementMm": moved["peakAbs"],
            "direction": moved["response"][-1].upper(),
            "atTimeS": moved["tPeakS"],
        },
        tables=[
            table(
                f"Peaks of {point_name(ctx, node)}",
                [
                    ("response", "Response"),
                    ("unit", "Unit"),
                    ("maxVal", "Max"),
                    ("tMaxS", "at", "s"),
                    ("minVal", "Min"),
                    ("tMinS", "at", "s"),
                    ("peakAbs", "Largest magnitude"),
                    ("tPeakS", "at", "s"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "Displacements are from the position under the dead loads, velocities relative to the "
                "ground, accelerations absolute (with the ground's)."
            )
        ],
    )


@feature(
    "femChartsTimeSeries.selectResult",
    "Select Result",
    part="fem",
    fields=[
        select(
            "dof",
            "Result component",
            [
                ("Ux", "X displacement"),
                ("Uy", "Y displacement"),
                ("Uz", "Z displacement"),
                ("Vx", "X velocity"),
                ("Vy", "Y velocity"),
                ("Ax", "X acceleration"),
                ("Ay", "Y acceleration"),
            ],
            "Ux",
        ),
        node_field(),
    ],
    requires_project=True,
)
def select_result(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compare one response of a node over all time histories: its peaks and their times."""
    dof = values["dof"]
    quantity = {"U": "disp", "V": "vel", "A": "accel"}[dof[0]]
    axis = dof[1].upper()
    found = [
        history(ctx, e["key"], values["nodeId"], quantity, axis) for e in transient_entries(ctx)
    ]
    rows = [{"case": h.case, "point": h.point, **peaks(h)} for h in found]
    worst = max(rows, key=lambda r: r["peakAbs"])
    unit = found[0].unit
    return result(
        summary={
            "component": found[0].name,
            "transientCases": len(rows),
            "peak": worst["peakAbs"],
            "unit": unit,
            "governingCase": worst["case"],
            "atTimeS": worst["tPeakS"],
        },
        tables=[
            table(
                f"Peak {found[0].name} per time history",
                [
                    ("case", "Case"),
                    ("point", "Point"),
                    ("maxVal", "Max", unit),
                    ("tMaxS", "at", "s"),
                    ("minVal", "Min", unit),
                    ("tMinS", "at", "s"),
                    ("peakAbs", "Largest magnitude", unit),
                ],
                rows,
            )
        ],
        notes=["Accelerations are absolute (with the ground's)."] if quantity == "accel" else [],
    )


@feature(
    "femChartsTimeSeries.sampleRate",
    "Sample Rate",
    part="fem",
    fields=[number("dtS", "Sampling interval Δt", 0.01, unit="s", min=0.0005, max=1.0)],
    requires_project=False,
)
def sample_rate(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute sampling frequency fs and Nyquist frequency f_Nyq for time-history processing."""
    dt = values["dtS"]
    fs = 1.0 / dt
    f_nyq = 0.5 * fs
    rows = [{"dtS": dt, "samplingHz": fs, "nyquistHz": f_nyq}]
    return result(
        summary={"dtS": dt, "samplingRateHz": fs, "nyquistFreqHz": f_nyq},
        tables=[
            table(
                "Sampling rate & aliasing limits",
                [("dtS", "Δt", "s"), ("samplingHz", "fs", "Hz"), ("nyquistHz", "f_Nyq", "Hz")],
                rows,
            )
        ],
        notes=["Signals above the Nyquist frequency f_Nyq = 1/(2Δt) alias into lower frequencies."],
    )


@feature(
    "femChartsTimeSeries.timeWindow",
    "Time Window",
    part="fem",
    fields=[
        *signal_fields(),
        number("tStartS", "Window start", 0.04, unit="s", min=0.0),
        number("tEndS", "Window end", 0.30, unit="s", min=0.01),
    ],
    requires_project=False,
)
def time_window(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Slice a time series to [tStart, tEnd] and report windowed peak and RMS values."""
    s = signal(ctx, values)
    if values["tEndS"] <= values["tStartS"]:
        raise FeatureInputError("The window must end after it starts.")
    mask = (s.time >= values["tStartS"] - 1e-9) & (s.time <= values["tEndS"] + 1e-9)
    if not np.any(mask):
        raise FeatureInputError(
            f"No values fall within the window; the signal runs from {s.time[0]:g} to "
            f"{s.time[-1]:g} s."
        )
    sub, times = s.values[mask], s.time[mask]
    top = int(np.argmax(np.abs(sub)))
    notes: list[str] = []
    rows = [{"tS": float(t), "value": float(v)} for t, v in zip(times, sub, strict=True)]
    return result(
        summary={
            "source": s.source,
            "unit": s.unit or None,
            "samplesKept": int(sub.size),
            "windowPeak": float(abs(sub[top])),
            "tPeakS": float(times[top]),
            "windowRms": float(np.sqrt(np.mean(sub**2))),
            "wholePeak": float(np.max(np.abs(s.values))),
        },
        tables=[
            table(
                "Windowed time series",
                [("tS", "Time", "s"), _column("value", "Value", s.unit)],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsTimeSeries.filterSignal",
    "Filter Signal",
    part="fem",
    fields=[
        *signal_fields(),
        select(
            "band", "Filter type", [("lowpass", "Low-pass"), ("highpass", "High-pass")], "lowpass"
        ),
        number("cutoffHz", "Cutoff frequency", 5.0, unit="Hz", min=0.05),
    ],
    requires_project=False,
)
def filter_signal(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Remove the frequencies above or below a cutoff from a time series, without phase shift."""
    s = signal(ctx, values)
    n = len(s.values)
    freqs = np.fft.rfftfreq(n, d=s.dt)
    fc = values["cutoffHz"]
    notes = ["A sharp cut in the frequency domain: no phase shift."]
    if fc >= freqs[-1]:
        notes.append(
            f"The cutoff is at or above the highest frequency of the signal ({freqs[-1]:g} Hz)."
        )
    keep = freqs <= fc if values["band"] == "lowpass" else freqs >= fc
    filtered = np.fft.irfft(np.where(keep, np.fft.rfft(s.values), 0.0), n=n)
    rows = [
        {"step": i, "tS": float(t), "raw": float(a), "filtered": float(b)}
        for i, (t, a, b) in enumerate(zip(s.time, s.values, filtered, strict=True))
    ]
    return result(
        summary={
            "source": s.source,
            "unit": s.unit or None,
            "cutoffHz": fc,
            "rawPeak": float(np.max(np.abs(s.values))),
            "filteredPeak": float(np.max(np.abs(filtered))),
        },
        tables=[
            table(
                "Filtered signal comparison",
                [
                    ("step", "Step"),
                    ("tS", "t", "s"),
                    _column("raw", "Raw", s.unit),
                    _column("filtered", "Filtered", s.unit),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsTimeSeries.baselineCorrect",
    "Baseline Correct",
    part="fem",
    fields=[
        *signal_fields("ground", "Acceleration values"),
        number("polyOrder", "Detrend polynomial order", 2, min=1, max=5),
    ],
    requires_project=False,
)
def baseline_correct(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Remove polynomial drift baseline from a time-history signal."""
    s = signal(ctx, values)
    corrected = spectral_matching.baseline_corrected(s.dt, s.values, order=int(values["polyOrder"]))
    notes = ["The corrected values are shown here only; the record of the project is not changed."]
    rows = [
        {"tS": float(t), "raw": float(a), "corrected": float(b)}
        for t, a, b in zip(s.time, s.values, corrected, strict=True)
    ]
    return result(
        summary={
            "source": s.source,
            "unit": s.unit or None,
            "rawMean": float(np.mean(s.values)),
            "correctedMean": float(np.mean(corrected)),
            "rawPeak": float(np.max(np.abs(s.values))),
            "correctedPeak": float(np.max(np.abs(corrected))),
        },
        tables=[
            table(
                "Baseline-corrected series",
                [
                    ("tS", "Time", "s"),
                    _column("raw", "Raw", s.unit),
                    _column("corrected", "Corrected", s.unit),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsTimeSeries.fftSpectrum",
    "FFT Spectrum",
    part="fem",
    fields=signal_fields(),
    requires_project=False,
)
def fft_spectrum(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute single-sided Fast Fourier Transform amplitude spectrum and dominant frequency."""
    s = signal(ctx, values)
    n = len(s.values)
    if n < 4:
        raise FeatureInputError("A spectrum needs at least four values.")
    freqs = np.fft.rfftfreq(n, d=s.dt)
    spectrum = np.abs(np.fft.rfft(s.values - np.mean(s.values)))
    amp = _single_sided(spectrum, n) * spectrum / n
    peak = int(np.argmax(amp[1:]) + 1)
    notes = [f"The mean is removed. The frequencies are {freqs[1]:.4g} Hz apart."]
    rows = [{"freqHz": float(f), "amplitude": float(a)} for f, a in zip(freqs, amp, strict=True)]
    return result(
        summary={
            "source": s.source,
            "unit": s.unit or None,
            "dominantFreqHz": float(freqs[peak]),
            "dominantPeriodS": float(1.0 / freqs[peak]),
            "peakAmplitude": float(amp[peak]),
        },
        tables=[
            table(
                "FFT amplitude spectrum",
                [("freqHz", "Frequency", "Hz"), _column("amplitude", "Amplitude", s.unit)],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsTimeSeries.smoothSeries",
    "Smooth Series",
    part="fem",
    fields=[
        *signal_fields(),
        number("windowSamples", "Moving-average window N", 3, min=2, max=25),
    ],
    requires_project=False,
)
def smooth_series(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Smooth high-frequency numerical noise with a centered moving-average kernel."""
    s = signal(ctx, values)
    w = int(values["windowSamples"])
    if w > len(s.values):
        raise FeatureInputError(f"The window of {w} values is longer than the signal.")
    smoothed = np.convolve(s.values, np.ones(w) / w, mode="same")
    notes = [f"The signal counts as zero beyond its ends: the first and last {w // 2} values drop."]
    rows = [
        {"tS": float(t), "raw": float(a), "smoothed": float(b)}
        for t, a, b in zip(s.time, s.values, smoothed, strict=True)
    ]
    return result(
        summary={
            "source": s.source,
            "unit": s.unit or None,
            "windowSamples": w,
            "rawPeak": float(np.max(np.abs(s.values))),
            "smoothedPeak": float(np.max(np.abs(smoothed))),
            "smoothedStd": float(np.std(smoothed)),
        },
        tables=[
            table(
                "Moving-average smoothed series",
                [
                    ("tS", "t", "s"),
                    _column("raw", "Raw", s.unit),
                    _column("smoothed", "Smoothed", s.unit),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsTimeSeries.overlaySeries",
    "Overlay Series",
    part="fem",
    fields=[node_field(), quantity_field(), axis_field()],
    requires_project=True,
)
def overlay_series(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Overlay the same response of every time history on one time axis, with their peaks."""
    found = [
        history(ctx, e["key"], values["nodeId"], values["quantity"], values["axis"])
        for e in transient_entries(ctx)
    ]
    unit = found[0].unit
    step = min(h.dt for h in found if h.dt > 0)
    times = np.arange(found[0].time[0], max(h.time[-1] for h in found) + step / 2, step)
    # Past the end of a shorter record there is no value: it is not zero.
    curves = [np.interp(times, h.time, h.values, right=np.nan) for h in found]
    rows = [
        {
            "tS": float(t),
            **{f"case{k}": None if np.isnan(c[i]) else float(c[i]) for k, c in enumerate(curves)},
        }
        for i, t in enumerate(times)
    ]
    top = [{"case": h.case, "response": h.name, "point": h.point, **peaks(h)} for h in found]
    worst = max(top, key=lambda r: r["peakAbs"])
    notes: list[str] = []
    return result(
        summary={
            "overlaidCases": len(found),
            "peak": worst["peakAbs"],
            "unit": unit,
            "governingCase": worst["case"],
            "atTimeS": worst["tPeakS"],
        },
        tables=[
            table(
                "Peaks",
                [
                    ("case", "Case"),
                    ("response", "Response"),
                    ("point", "Point"),
                    ("maxVal", "Max", unit),
                    ("tMaxS", "at", "s"),
                    ("minVal", "Min", unit),
                    ("tMinS", "at", "s"),
                ],
                top,
            ),
            table(
                "Overlaid time histories",
                [("tS", "t", "s"), *((f"case{k}", h.case, unit) for k, h in enumerate(found))],
                listed(rows, notes),
            ),
        ],
        notes=notes,
    )


@feature(
    "femChartsTimeSeries.cursorRead",
    "Cursor Read",
    part="fem",
    fields=[*signal_fields(), number("cursorTimeS", "Query time t*", 0.11, unit="s", min=0.0)],
    requires_project=False,
)
def cursor_read(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Interpolate exact time-series value and instantaneous slope at a cursor timestamp."""
    s = signal(ctx, values)
    t = s.time
    at = values["cursorTimeS"]
    if not t[0] - 1e-9 <= at <= t[-1] + 1e-9:
        raise FeatureInputError(f"The signal runs from {t[0]:g} to {t[-1]:g} s.")
    value = float(np.interp(at, t, s.values))
    slope = float(np.interp(at, t, np.gradient(s.values, s.dt))) if len(t) > 1 else 0.0
    return result(
        summary={
            "source": s.source,
            "unit": s.unit or None,
            "cursorTimeS": at,
            "interpolatedValue": value,
            "slopePerS": slope,
        },
        tables=[
            table(
                "Shared cursor readout",
                [
                    ("cursorTimeS", "t*", "s"),
                    _column("value", "y(t*)", s.unit),
                    _column("slopePerS", "dy/dt", f"{s.unit}/s" if s.unit else ""),
                ],
                [{"cursorTimeS": at, "value": value, "slopePerS": slope}],
            )
        ],
        notes=["Linearly interpolates value and central-difference derivative at t*."],
    )


def _two(ctx: FeatureContext, a: str, b: str, dt: float, names: tuple[str, str]) -> Any:
    """Two typed signals, or None when both are blank; one alone is refused."""
    if not a.strip() and not b.strip():
        return None
    if not a.strip() or not b.strip():
        raise FeatureInputError(f"Enter both {names[0]} and {names[1]}, or leave both blank.")
    step, first = parse_series(a, dt, names[0])
    other, second = parse_series(b, dt, names[1])
    if abs(step - other) > 1e-9:
        raise FeatureInputError("The two series have different time steps.")
    return Signal(step, first, "", "Values entered"), Signal(step, second, "", "Values entered")


def _same_length(a: Signal, b: Signal, notes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(a.values), len(b.values))
    if len(a.values) != len(b.values):
        notes.append(f"The series have different lengths: the first {n} values are used.")
    if n < 2:
        raise FeatureInputError("Enter at least two values in each series.")
    return a.values[:n], b.values[:n]


@feature(
    "femChartsTimeSeries.differencePlot",
    "Difference Plot",
    part="fem",
    fields=[
        series_field("seriesA", "Series A"),
        series_field("seriesB", "Series B"),
        dt_field(),
        case_field("caseA", "Time history A"),
        text("caseB", "Time history B", "", help="Blank: the second one."),
        node_field(),
        quantity_field(),
        axis_field(),
    ],
    requires_project=False,
)
def difference_plot(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute pointwise difference (A - B) and RMSE between two synchronized time series."""
    names = ("Series A", "Series B")
    two = _two(ctx, values["seriesA"], values["seriesB"], values["dtS"], names)
    if two is None:
        if results_dir(ctx) is None:
            raise FeatureInputError("Enter two series, or run an analysis with time histories.")
        found = transient_entries(ctx)
        if not values["caseB"].strip() and len(found) < 2:
            raise FeatureInputError("The last analysis has one time history. Enter two series.")
        at = (values["nodeId"], values["quantity"], values["axis"])
        a = history(ctx, values["caseA"], *at)
        # The same point and direction in both, else the difference means nothing.
        axis = a.name[-1]
        node = int(values["nodeId"])
        if values["quantity"] != "ground" and not node:
            entry = table_results.choose(found, values["caseA"]) if values["caseA"] else found[0]
            node = roof_node(ctx, entry)
        b = history(ctx, values["caseB"] or found[1]["key"], node, values["quantity"], axis)
        times = a.time[a.time <= b.time[-1] + 1e-9]
        first = Signal(a.dt, a.values[: len(times)], a.unit, a.source, float(times[0]))
        second = Signal(a.dt, np.interp(times, b.time, b.values), b.unit, b.source)
    else:
        first, second = two
    notes: list[str] = []
    va, vb = _same_length(first, second, notes)
    diff = va - vb
    top = int(np.argmax(np.abs(diff)))
    rows = [
        {"tS": float(t), "a": float(p), "b": float(q), "diff": float(d)}
        for t, p, q, d in zip(first.time, va, vb, diff, strict=False)
    ]
    return result(
        summary={
            "seriesA": first.source,
            "seriesB": second.source,
            "unit": first.unit or None,
            "samples": len(diff),
            "maxAbsDiff": float(abs(diff[top])),
            "atTimeS": float(first.time[top]),
            "rmse": float(np.sqrt(np.mean(diff**2))),
        },
        tables=[
            table(
                "Time-series difference (A - B)",
                [
                    ("tS", "t", "s"),
                    _column("a", "A", first.unit),
                    _column("b", "B", first.unit),
                    _column("diff", "A - B", first.unit),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsTimeSeries.exportSeries",
    "Export Series",
    part="fem",
    fields=[*signal_fields(), text("filename", "Output CSV filename", "time-series.csv")],
    requires_project=True,
)
def export_series(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export time-history signal samples to CSV in 08 FEM/exports/."""
    s = signal(ctx, values)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["time_s", f"value [{s.unit}]" if s.unit else "value"])
    rows = [
        {"tS": round(float(t), 6), "val": float(v)} for t, v in zip(s.time, s.values, strict=True)
    ]
    for r in rows:
        w.writerow([r["tS"], r["val"]])
    path = export_fem_file(ctx, values["filename"].strip() or "time-series.csv", buf.getvalue())
    notes: list[str] = []
    return result(
        summary={"source": s.source, "samples": len(rows), "exportPath": str(path)},
        tables=[
            table(
                "Exported time series",
                [("tS", "t", "s"), _column("val", "Value", s.unit)],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsTimeSeries.powerSpectrum",
    "Power Spectrum",
    part="fem",
    fields=signal_fields("accel"),
    requires_project=False,
)
def power_spectrum(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute one-sided Power Spectral Density (PSD) S(f) via periodogram."""
    s = signal(ctx, values)
    n = len(s.values)
    if n < 4:
        raise FeatureInputError("A spectrum needs at least four values.")
    centred = s.values - np.mean(s.values)
    freqs = np.fft.rfftfreq(n, d=s.dt)
    spectrum = np.abs(np.fft.rfft(centred)) ** 2
    psd = _single_sided(spectrum, n) * spectrum * s.dt / n
    peak = int(np.argmax(psd))
    rows = [{"freqHz": float(f), "psd": float(p)} for f, p in zip(freqs, psd, strict=True)]
    notes = ["The mean is removed. The area under the curve is the mean square of the signal."]
    return result(
        summary={
            "source": s.source,
            "peakFreqHz": float(freqs[peak]),
            "peakPsd": float(psd[peak]),
            "rms": float(np.sqrt(np.sum(psd) * freqs[1])),
            "unit": s.unit or None,
        },
        tables=[
            table(
                "Power spectral density (PSD)",
                [
                    ("freqHz", "Frequency", "Hz"),
                    ("psd", "PSD", f"({s.unit})²/Hz" if s.unit else "unit²/Hz"),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


def _ground_to_floor(ctx: FeatureContext, values: dict[str, Any]) -> tuple[Signal, Signal]:
    """The ground acceleration of a time history and a node's absolute one, in one direction."""
    if results_dir(ctx) is None:
        raise FeatureInputError("Enter two series, or run an analysis with a time history.")
    ground = history(ctx, values["caseName"], 0, "ground", values["axis"])
    floor = history(ctx, values["caseName"], values["nodeId"], "accel", ground.name[-1])
    return _sampled(ground), _sampled(floor)


@feature(
    "femChartsTimeSeries.transferFunction",
    "Transfer Function",
    part="fem",
    fields=[
        series_field("inputSeries", "Base input signal x(t)"),
        series_field("outputSeries", "Roof output signal y(t)"),
        dt_field(),
        case_field(),
        node_field(),
        axis_field(),
    ],
    requires_project=False,
)
def transfer_function(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute frequency-domain transfer function magnitude |H(f)| = |Y(f)/X(f)| and phase."""
    names = ("Input series", "Output series")
    two = _two(ctx, values["inputSeries"], values["outputSeries"], values["dtS"], names)
    x, y = two or _ground_to_floor(ctx, values)
    notes: list[str] = []
    vx, vy = _same_length(x, y, notes)
    n = len(vx)
    freqs = np.fft.rfftfreq(n, d=x.dt)
    xf = np.fft.rfft(vx - np.mean(vx))
    yf = np.fft.rfft(vy - np.mean(vy))
    size = np.abs(xf)
    # Where the input has nothing the ratio is noise over noise: no gain is given there.
    known = size > 1e-3 * size.max() if size.max() > 0 else np.zeros(len(size), dtype=bool)
    known[0] = False
    if not known.any():
        raise FeatureInputError("The input signal does not vary.")
    h = np.divide(yf, xf, out=np.zeros_like(yf), where=known)
    gain = np.abs(h)
    rows = [
        {
            "freqHz": float(f),
            "gain": float(g) if k else None,
            "phaseDeg": float(np.degrees(np.angle(c))) if k else None,
        }
        for f, g, c, k in zip(freqs, gain, h, known, strict=True)
    ]
    top = int(np.argmax(gain))
    notes.append(
        "No gain is given where the input has less than a thousandth of its largest content."
    )
    return result(
        summary={
            "input": x.source,
            "output": y.source,
            "samples": n,
            "maxGain": float(gain[top]),
            "atFreqHz": float(freqs[top]),
        },
        tables=[
            table(
                "Transfer function H(f)",
                [("freqHz", "Freq", "Hz"), ("gain", "|H(f)|"), ("phaseDeg", "Phase", "°")],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsTimeSeries.coherencePlot",
    "Coherence Plot",
    part="fem",
    fields=[
        series_field("seriesA", "Channel A"),
        series_field("seriesB", "Channel B"),
        dt_field(),
        case_field(),
        node_field(),
        axis_field(),
    ],
    requires_project=False,
)
def coherence_plot(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute Welch-segment magnitude-squared coherence γ²(f) between two output channels."""
    names = ("Channel A", "Channel B")
    two = _two(ctx, values["seriesA"], values["seriesB"], values["dtS"], names)
    first, second = two or _ground_to_floor(ctx, values)
    notes: list[str] = []
    a, b = _same_length(first, second, notes)
    n = len(a)
    if n < 8:
        raise FeatureInputError("Coherence needs at least eight values in each series.")
    seg = n // 8 if n >= 128 else n // 2
    step = max(1, seg // 2)
    freqs = np.fft.rfftfreq(seg, d=first.dt)
    sxx, syy = np.zeros(len(freqs)), np.zeros(len(freqs))
    sxy = np.zeros(len(freqs), dtype=complex)
    window = np.hanning(seg) if n >= 128 else np.ones(seg)
    starts = range(0, n - seg + 1, step)
    for start in starts:
        fa = np.fft.rfft(window * a[start : start + seg])
        fb = np.fft.rfft(window * b[start : start + seg])
        sxx += np.abs(fa) ** 2
        syy += np.abs(fb) ** 2
        sxy += fa * np.conj(fb)
    known = (sxx > 1e-9 * sxx.max()) & (syy > 1e-9 * syy.max())
    if not known.any():
        raise FeatureInputError("A channel is zero throughout.")
    coherence = np.divide(np.abs(sxy) ** 2, sxx * syy, out=np.zeros(len(freqs)), where=known)
    rows = [
        {"freqHz": float(f), "coherence": float(c) if k else None}
        for f, c, k in zip(freqs, coherence, known, strict=True)
    ]
    notes.append(
        f"Averaged over {len(starts)} half-overlapping segments of {seg} values. Close to 1: the "
        "channels are linearly related at that frequency. With few segments chance alone gives "
        "high values."
    )
    return result(
        summary={
            "channelA": first.source,
            "channelB": second.source,
            "segments": len(starts),
            "meanCoherence": float(np.mean(coherence[known])),
            "peakCoherence": float(np.max(coherence[known])),
        },
        tables=[
            table(
                "Magnitude-squared coherence γ²(f)",
                [("freqHz", "Freq", "Hz"), ("coherence", "γ²(f)")],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsTimeSeries.responseSpectrum",
    "Response Spectrum",
    part="fem",
    fields=[
        series_field("series", "Acceleration time history [g]"),
        dt_field(),
        number("damping", "Damping ratio ξ", 0.05, min=0.005, max=0.30),
        select(
            "motion",
            "Motion of the time history",
            [("ground", "Ground acceleration"), ("accel", "Absolute acceleration of a node")],
            "ground",
        ),
        case_field(),
        node_field(),
        axis_field(),
    ],
    requires_project=False,
)
def response_spectrum(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute SDOF pseudo-spectral acceleration Sa(T) and displacement Sd(T) from an accelerogram."""
    s = signal(ctx, values, values["motion"])
    acc = s.values / G if s.unit else s.values  # typed values are in g
    if s.start > 0:
        # The run keeps no step at time 0, where all is at rest: without it the shaking would
        # start with a blow.
        acc = np.concatenate([[0.0], acc])
    periods = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    periods += [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
    sa = spectral_matching.spectrum(s.dt, acc, periods, values["damping"])
    # The displacement histories, one per period: their peaks are Sd.
    sd = np.max(
        np.abs(np.asarray(spectral_matching.displacements(s.dt, acc, periods, values["damping"]))),
        axis=1,
    )
    rows = [
        {"periodS": t, "saG": float(a), "sdMm": float(d) * 1e3 * G}
        for t, a, d in zip(periods, sa, sd, strict=True)
    ]
    top = max(rows, key=lambda r: r["saG"])
    return result(
        summary={
            "source": s.source,
            "dampingRatio": values["damping"],
            "peakAccelerationG": float(np.max(np.abs(acc))),
            "peakSaG": top["saG"],
            "atPeriodS": top["periodS"],
            "maxSdMm": max(r["sdMm"] for r in rows),
        },
        tables=[
            table(
                "Computed elastic response spectrum",
                [("periodS", "Period T", "s"), ("saG", "Sa", "g"), ("sdMm", "Sd", "mm")],
                rows,
            )
        ],
        notes=["Exact response of single oscillators to the acceleration, linear between steps."],
    )


@feature(
    "femChartsTimeSeries.logDecrypt",
    "Log Decrypt",
    part="fem",
    fields=[
        number("peak1", "First cycle peak x1", 10.0, min=0.01),
        number("peakN", "Peak after N cycles xN", 4.5, min=0.001),
        number("cycles", "Number of cycles N", 3, min=1, max=100),
    ],
    requires_project=False,
)
def log_decrypt(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Calculate logarithmic decrement δ and equivalent viscous damping ratio ξ from free decay."""
    if values["peakN"] >= values["peak1"]:
        raise FeatureInputError("Decayed peak xN must be smaller than initial peak x1.")
    delta = (1.0 / values["cycles"]) * math.log(values["peak1"] / values["peakN"])
    xi = delta / math.sqrt(4.0 * math.pi**2 + delta**2)
    rows = [{"delta": delta, "dampingRatio": xi, "dampingPct": xi * 100.0}]
    return result(
        summary={"logDecrement": delta, "dampingRatio": xi, "dampingPct": xi * 100.0},
        tables=[
            table(
                "Logarithmic decrement damping fit",
                [("delta", "δ"), ("dampingRatio", "ξ"), ("dampingPct", "ξ [%]")],
                rows,
            )
        ],
        notes=["δ = (1/N) ln(x1/xN) and ξ = δ / √(4π² + δ²)."],
    )


@feature(
    "femChartsTimeSeries.halfPower",
    "Half Power",
    part="fem",
    fields=[
        number("fResonanceHz", "Resonant peak frequency fn", 2.40, unit="Hz", min=0.05),
        number("fLowHz", "Lower -3 dB frequency f1", 2.28, unit="Hz", min=0.01),
        number("fHighHz", "Upper -3 dB frequency f2", 2.52, unit="Hz", min=0.02),
    ],
    requires_project=False,
)
def half_power(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Determine modal damping ratio ξ via half-power (-3 dB) bandwidth method."""
    if values["fHighHz"] <= values["fLowHz"]:
        raise FeatureInputError("Upper half-power frequency f2 must exceed lower frequency f1.")
    bw = values["fHighHz"] - values["fLowHz"]
    xi = bw / (2.0 * values["fResonanceHz"])
    q_fac = 1.0 / (2.0 * xi)
    rows = [
        {"bandwidthHz": bw, "dampingRatio": xi, "dampingPct": xi * 100.0, "qualityFactorQ": q_fac}
    ]
    return result(
        summary={"bandwidthHz": bw, "dampingRatio": xi, "dampingPct": xi * 100.0},
        tables=[
            table(
                "Half-power bandwidth damping",
                [
                    ("bandwidthHz", "Δf", "Hz"),
                    ("dampingRatio", "ξ"),
                    ("dampingPct", "ξ [%]"),
                    ("qualityFactorQ", "Q"),
                ],
                rows,
            )
        ],
        notes=["ξ = (f2 - f1) / (2 fn) at 1/√2 of peak amplitude."],
    )


@feature(
    "femChartsTimeSeries.dampingFit",
    "Damping Fit",
    part="fem",
    fields=[
        number("freq1Hz", "Mode 1 frequency f1", 1.2, unit="Hz", min=0.05),
        number("freq2Hz", "Mode 2 frequency f2", 4.5, unit="Hz", min=0.1),
        number("damping1", "Target damping ξ1", 0.05, min=0.005, max=0.3),
        number("damping2", "Target damping ξ2", 0.05, min=0.005, max=0.3),
    ],
    requires_project=False,
)
def damping_fit(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Solve Rayleigh damping coefficients (αM, βK) matching target damping at two frequencies."""
    w1 = 2.0 * math.pi * values["freq1Hz"]
    w2 = 2.0 * math.pi * values["freq2Hz"]
    if abs(w2 - w1) < 1e-6:
        raise FeatureInputError("Frequencies f1 and f2 must be distinct.")
    z1, z2 = values["damping1"], values["damping2"]
    beta = 2.0 * (z2 * w2 - z1 * w1) / (w2**2 - w1**2)
    alpha = 2.0 * w1 * z1 - beta * w1**2
    rows = [
        {
            "freqHz": values["freq1Hz"],
            "omegaRadS": w1,
            "dampingPct": (alpha / (2 * w1) + beta * w1 / 2) * 100.0,
        },
        {
            "freqHz": 0.5 * (values["freq1Hz"] + values["freq2Hz"]),
            "omegaRadS": 0.5 * (w1 + w2),
            "dampingPct": (alpha / (w1 + w2) + beta * (w1 + w2) / 4) * 100.0,
        },
        {
            "freqHz": values["freq2Hz"],
            "omegaRadS": w2,
            "dampingPct": (alpha / (2 * w2) + beta * w2 / 2) * 100.0,
        },
    ]
    return result(
        summary={"massAlpha": alpha, "stiffnessBeta": beta},
        tables=[
            table(
                "Rayleigh damping C = αM + βK fit",
                [
                    ("freqHz", "Freq", "Hz"),
                    ("omegaRadS", "ω", "rad/s"),
                    ("dampingPct", "ξ(ω)", "%"),
                ],
                rows,
            )
        ],
        notes=[
            "Exact 2-point Rayleigh fit across [f1, f2]; intermediate modes experience slightly lower damping."
        ],
    )


@feature(
    "femChartsTimeSeries.exportAudio",
    "Export Audio",
    part="fem",
    fields=[
        *signal_fields("accel", "Vibration signal"),
        number("sampleRateHz", "Audio sample rate", 8000, unit="Hz", min=1000, max=48000),
        text("filename", "WAV filename", "vibration-sonification.wav"),
    ],
    requires_project=True,
)
def export_audio(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Sonify structural vibration time series into a 16-bit PCM WAV file in 08 FEM/exports/."""
    s = signal(ctx, values)
    rate = int(values["sampleRateHz"])
    peak = float(np.max(np.abs(s.values)))
    if peak == 0:
        raise FeatureInputError("The signal is zero throughout: there is nothing to hear.")
    # One value per audio sample; a short signal is repeated until it lasts about a second.
    repeats = max(1, rate // len(s.values))
    pcm = (np.tile(s.values / peak, repeats) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    path = export_fem_file(
        ctx, values["filename"].strip() or "vibration-sonification.wav", buf.getvalue()
    )
    faster = rate * s.dt
    return result(
        summary={"source": s.source, "samplesWritten": len(pcm), "wavPath": str(path)},
        tables=[
            table(
                "WAV audio export",
                [("item", "Property"), ("val", "Value")],
                [
                    {"item": "Sample rate [Hz]", "val": rate},
                    {"item": "Samples", "val": len(pcm)},
                    {"item": "Length [s]", "val": len(pcm) / rate},
                    {"item": "Times faster than the vibration", "val": faster},
                    {"item": "Times the signal is repeated", "val": repeats},
                ],
            )
        ],
        notes=[f"1 Hz of the structure is heard at {faster:g} Hz. The loudness is normalised."],
    )


@feature(
    "femChartsTimeSeries.timePeakSummary",
    "Time Peak Summary",
    part="fem",
    fields=signal_fields(),
    requires_project=False,
)
def time_peak_summary(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Summarize positive peak, negative peak, occurrence times, and RMS of a time history."""
    s = signal(ctx, values)
    i_max, i_min = int(np.argmax(s.values)), int(np.argmin(s.values))
    rows = [
        {"metric": "Peak positive", "value": s.values[i_max], "timeS": s.time[i_max]},
        {"metric": "Peak negative", "value": s.values[i_min], "timeS": s.time[i_min]},
        {"metric": "RMS", "value": np.sqrt(np.mean(s.values**2)), "timeS": None},
    ]
    rows = [
        {
            **r,
            "value": float(r["value"]),
            "timeS": r["timeS"] if r["timeS"] is None else float(r["timeS"]),
        }
        for r in rows
    ]
    return result(
        summary={
            "source": s.source,
            "unit": s.unit or None,
            "maxPos": rows[0]["value"],
            "tMaxPosS": rows[0]["timeS"],
            "minNeg": rows[1]["value"],
            "tMinNegS": rows[1]["timeS"],
        },
        tables=[
            table(
                "Time-history peak summary",
                [("metric", "Metric"), _column("value", "Value", s.unit), ("timeS", "Time", "s")],
                rows,
            )
        ],
    )
