"""
Layer 1: rule-based acceleration / braking / turning event flagging.

Thresholds from Bergasa et al., IV 2014 ("IV2014"); axis mapping from
the ITSC2016 UAH-DriveSet paper (see verify_sensor_data.py). See README
for validation results and the turning-detection smoothing tradeoff.

Run: python3 src/layer1_rules.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_sensor_data import DATASET_ROOT, DRIVER, find_first_trip, load_txt  # noqa: E402

GRAVITY_MPS2 = 9.80665
SPEED_GATE_KMH = 50.0  # matches RAW_ACCELEROMETERS col 1's built-in flag

DEFAULT_TURN_OMEGA_SMOOTHING_WINDOW = 3  # empirically tuned - see README
TURN_OMEGA_SMOOTHING_SWEEP = (1, 3, 5, 7)  # 1 = no smoothing

# RAW_ACCELEROMETERS column indices (0-indexed)
ACC_COL_TIME = 0
ACC_COL_ACTIVE = 1
ACC_COL_X_VERTICAL = 2
ACC_COL_Y_LATERAL = 3
ACC_COL_Z_LONGITUDINAL = 4
ACC_COL_X_VERTICAL_KF = 5
ACC_COL_Y_LATERAL_KF = 6
ACC_COL_Z_LONGITUDINAL_KF = 7

# RAW_GPS column indices (0-indexed)
GPS_COL_TIME = 0
GPS_COL_SPEED_KMH = 1
GPS_COL_COURSE_DEG = 7

# (severity, lower, upper), open intervals - boundary values fall to "none"
ACCELERATION_THRESHOLDS_G = (
    ("low", 0.1, 0.2),
    ("medium", 0.2, 0.4),
    ("high", 0.4, math.inf),
)
BRAKING_THRESHOLDS_G = (  # az negative; bounds given as (lower, upper) on az itself
    ("low", -0.2, -0.1),
    ("medium", -0.4, -0.2),
    ("high", -math.inf, -0.4),
)
TURNING_THRESHOLDS_G = (  # applied to |a'y|
    ("low", 0.1, 0.2),
    ("medium", 0.2, 0.4),
    ("high", 0.4, math.inf),
)


def _classify_open_interval(values: np.ndarray, thresholds: tuple) -> np.ndarray:
    """Bin `values` into a severity level using the given thresholds."""
    severity = np.full(values.shape, "none", dtype=object)
    for name, lower, upper in thresholds:
        mask = (values > lower) & (values < upper)
        severity[mask] = name
    return severity


def _wrap_deg(delta_deg: np.ndarray) -> np.ndarray:
    """Wrap an angular difference in degrees to (-180, 180]."""
    return (delta_deg + 180.0) % 360.0 - 180.0


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Edge-padded moving average, same length as `x`; window<=1 is a no-op."""
    if window <= 1:
        return x
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(x, (pad_left, pad_right), mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


def estimate_curvature_lateral_accel_g(
    gps_time_s: np.ndarray,
    gps_speed_kmh: np.ndarray,
    gps_course_deg: np.ndarray,
    omega_smoothing_window: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate road-curvature-only lateral acceleration (a_y^c = v * omega) from GPS speed and course change."""
    dt = np.diff(gps_time_s)
    v_mps = (gps_speed_kmh[:-1] + gps_speed_kmh[1:]) / 2.0 / 3.6
    dcourse_deg = _wrap_deg(np.diff(gps_course_deg))
    omega_rad_s = np.radians(dcourse_deg) / dt
    omega_rad_s = _moving_average(omega_rad_s, omega_smoothing_window)
    a_y_c_mps2 = v_mps * omega_rad_s
    mid_time_s = (gps_time_s[:-1] + gps_time_s[1:]) / 2.0
    return mid_time_s, a_y_c_mps2 / GRAVITY_MPS2


@dataclass
class Layer1Result:
    time_s: np.ndarray
    active: np.ndarray  # bool speed gate, RAW_ACCELEROMETERS col 1 (speed > 50km/h)
    az_g: np.ndarray  # longitudinal accel used for accel/brake classification
    ay_g: np.ndarray  # raw lateral accel
    ay_curvature_g: np.ndarray  # estimated centripetal component, interpolated onto time_s
    ay_adj_g: np.ndarray  # a'y = ay_g - ay_curvature_g, used for turning classification
    accel_severity: np.ndarray  # "none"/"low"/"medium"/"high", az_g > 0 branch
    brake_severity: np.ndarray  # "none"/"low"/"medium"/"high", az_g < 0 branch
    turn_severity: np.ndarray  # "none"/"low"/"medium"/"high", |ay_adj_g|


def run_layer1(
    trip_dir: Path,
    use_kf_filtered: bool = True,
    turn_omega_smoothing_window: int = DEFAULT_TURN_OMEGA_SMOOTHING_WINDOW,
) -> Layer1Result:
    """Compute Layer 1 severities (accel/brake/turn) for one trip."""
    acc = load_txt(trip_dir / "RAW_ACCELEROMETERS.txt")
    gps = load_txt(trip_dir / "RAW_GPS.txt")

    time_s = acc[:, ACC_COL_TIME]
    active = acc[:, ACC_COL_ACTIVE].astype(bool)

    if use_kf_filtered:
        az_g = acc[:, ACC_COL_Z_LONGITUDINAL_KF]
        ay_g = acc[:, ACC_COL_Y_LATERAL_KF]
    else:
        az_g = acc[:, ACC_COL_Z_LONGITUDINAL]
        ay_g = acc[:, ACC_COL_Y_LATERAL]

    # interpolate onto accelerometer timestamps; clamp edges instead of extrapolating
    gps_mid_t, ay_curv_g_at_mid = estimate_curvature_lateral_accel_g(
        gps[:, GPS_COL_TIME], gps[:, GPS_COL_SPEED_KMH], gps[:, GPS_COL_COURSE_DEG],
        omega_smoothing_window=turn_omega_smoothing_window,
    )
    ay_curvature_g = np.interp(
        time_s, gps_mid_t, ay_curv_g_at_mid,
        left=ay_curv_g_at_mid[0], right=ay_curv_g_at_mid[-1],
    )
    ay_adj_g = ay_g - ay_curvature_g

    accel_severity = _classify_open_interval(az_g, ACCELERATION_THRESHOLDS_G)
    brake_severity = _classify_open_interval(az_g, BRAKING_THRESHOLDS_G)
    turn_severity = _classify_open_interval(np.abs(ay_adj_g), TURNING_THRESHOLDS_G)

    accel_severity[~active] = "none"
    brake_severity[~active] = "none"
    turn_severity[~active] = "none"

    return Layer1Result(
        time_s=time_s,
        active=active,
        az_g=az_g,
        ay_g=ay_g,
        ay_curvature_g=ay_curvature_g,
        ay_adj_g=ay_adj_g,
        accel_severity=accel_severity,
        brake_severity=brake_severity,
        turn_severity=turn_severity,
    )


def count_events(severity: np.ndarray, level: str) -> int:
    """Count contiguous runs of samples at `level` (not raw sample count)."""
    is_level = severity == level
    starts = is_level & ~np.concatenate(([False], is_level[:-1]))
    return int(starts.sum())


def read_semantic_final_reference_counts(trip_dir: Path) -> dict[str, int]:
    """Read DriveSafe's own accel/brake/turn counts from SEMANTIC_FINAL.txt."""
    path = trip_dir / "SEMANTIC_FINAL.txt"
    with open(path) as f:
        values = [line.strip() for line in f]
    keys = ["Lacc", "Macc", "Hacc", "Lbra", "Mbra", "Hbra", "Ltur", "Mtur", "Htur"]
    # fields 35-43 (1-indexed) -> 0-indexed 34-42
    return {k: int(float(values[34 + i])) for i, k in enumerate(keys)}


def _event_counts(result: Layer1Result) -> dict[tuple[str, str], int]:
    return {
        ("accel", "low"): count_events(result.accel_severity, "low"),
        ("accel", "medium"): count_events(result.accel_severity, "medium"),
        ("accel", "high"): count_events(result.accel_severity, "high"),
        ("brake", "low"): count_events(result.brake_severity, "low"),
        ("brake", "medium"): count_events(result.brake_severity, "medium"),
        ("brake", "high"): count_events(result.brake_severity, "high"),
        ("turn", "low"): count_events(result.turn_severity, "low"),
        ("turn", "medium"): count_events(result.turn_severity, "medium"),
        ("turn", "high"): count_events(result.turn_severity, "high"),
    }


_MAPPING = [
    ("accel", "low", "Lacc"), ("accel", "medium", "Macc"), ("accel", "high", "Hacc"),
    ("brake", "low", "Lbra"), ("brake", "medium", "Mbra"), ("brake", "high", "Hbra"),
    ("turn", "low", "Ltur"), ("turn", "medium", "Mtur"), ("turn", "high", "Htur"),
]


def main() -> None:
    trip_dir = find_first_trip(DRIVER)
    print("=" * 78)
    print("Layer 1 rule-based event flagging (IV2014 thresholds)")
    print("=" * 78)
    print(f"Dataset root: {DATASET_ROOT}")
    print(f"Driver/trip : {DRIVER} / {trip_dir.name}")

    ref = read_semantic_final_reference_counts(trip_dir)

    print("\n" + "-" * 78)
    print(f"Omega smoothing window sweep (turning only) vs. DriveSafe "
          f"(Ltur={ref['Ltur']}, Mtur={ref['Mtur']}, Htur={ref['Htur']})")
    print("-" * 78)
    sweep_results: dict[int, Layer1Result] = {}
    for window in TURN_OMEGA_SMOOTHING_SWEEP:
        r = run_layer1(trip_dir, turn_omega_smoothing_window=window)
        sweep_results[window] = r
        c = _event_counts(r)
        print(f"  window={window:<2}: "
              f"Ltur={c[('turn','low')]:<4} Mtur={c[('turn','medium')]:<3} "
              f"Htur={c[('turn','high')]:<2}  "
              f"std(ay_curv)={r.ay_curvature_g.std():.4f}g")

    result = sweep_results[DEFAULT_TURN_OMEGA_SMOOTHING_WINDOW]
    n = len(result.time_s)
    n_active = int(result.active.sum())
    print(f"\nSamples: {n} total, {n_active} above the 50 km/h speed gate "
          f"({n - n_active} gated out)")

    counts = _event_counts(result)
    print(f"\nLayer 1 event counts (window={DEFAULT_TURN_OMEGA_SMOOTHING_WINDOW}):")
    for (kind, level), c in counts.items():
        print(f"  {kind:<6} {level:<7}: {c}")

    print("\n" + "-" * 78)
    print("vs. SEMANTIC_FINAL.txt (DriveSafe's own counts)")
    print("-" * 78)
    for kind, level, ref_key in _MAPPING:
        computed = counts[(kind, level)]
        theirs = ref[ref_key]
        flag = "" if computed == theirs else "  <-- differs"
        print(f"  {ref_key:<5} computed={computed:<3} DriveSafe={theirs:<3}{flag}")


if __name__ == "__main__":
    main()
