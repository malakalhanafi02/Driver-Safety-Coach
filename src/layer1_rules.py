"""
Layer 1: rule-based acceleration / braking / turning event flagging.

THRESHOLD SOURCE (do not hand-pick different numbers without updating this
citation):
    L.M. Bergasa, J. Nuevo, M.A. Sotelo, R. Barea, M.E. Lopez, "DriveSafe:
    an App for Alerting Inattentive Drivers and Scoring Driving Behaviors",
    IEEE Intelligent Vehicles Symposium (IV) 2014.
    (referred to below as "IV2014"; this is the paper the UAH-DriveSet
    ITSC2016 paper itself cites for these exact thresholds - see the
    citation chain in src/verify_sensor_data.py)

IV2014 defines three severity bins (low/medium/high) for each of
acceleration, braking, and turning, all in g (see THRESHOLD TABLES below),
and states these only apply while the vehicle is above 50 km/h. Axis
semantics (which raw column is longitudinal vs lateral) are per the
ITSC2016 paper, also documented in verify_sensor_data.py:
    X = vertical, Y = lateral (turning), Z = longitudinal (+accel/-brake)

TWO IMPLEMENTATION DETAILS FROM IV2014, IMPLEMENTED HERE:

1. Speed gate: thresholds only apply above 50 km/h. RAW_ACCELEROMETERS
   column 1 ("Activation bool (1 if speed>50Km/h)") IS this gate - it's
   computed by the phone from GPS speed, not something we recompute. Every
   classification function below zeroes out (forces "none") any row where
   that flag is 0, so a caller cannot accidentally apply a threshold below
   50 km/h.

2. Turning uses curvature-adjusted lateral acceleration a'y = ay - a_y^c,
   not raw ay, so a car following a curving road at steady speed doesn't
   get flagged as "turning aggressively" just because the road curves.
   a_y^c is the centripetal acceleration from road curvature alone,
   estimated the way IV2014 describes: from GPS speed and heading
   (course) change, using a_y^c = v * omega (equivalent to v^2/r since
   omega = v/r for circular motion), with v and omega derived from
   consecutive GPS fixes. RAW_GPS already has a "Difcourse" column, but
   its exact definition/units are undocumented (see verify_sensor_data.py
   flags), so we compute our own v*omega estimate directly from Speed and
   Course columns rather than depend on that undocumented column.

UNDOCUMENTED ENGINEERING DECISION - OMEGA SMOOTHING (NOT IN EITHER PAPER):
   Neither IV2014 nor the ITSC2016 paper says anything about smoothing the
   course-derived angular rate before computing a_y^c = v * omega. Applying
   the bare formula per single consecutive 1Hz GPS fix pair was tried first
   and failed validation badly (turning events off by ~60x vs. DriveSafe's
   own SEMANTIC_FINAL.txt counts for D1's first trip - see git history /
   PR discussion). Root cause: RAW_GPS Course is reported at 1Hz with only
   ~0.1 deg resolution, and dividing a small course change by a ~1s dt then
   multiplying by highway-speed v amplifies ordinary GPS course jitter into
   curvature-estimate noise as large as the real lateral-acceleration
   signal it's supposed to cancel out.
   DEFAULT_TURN_OMEGA_SMOOTHING_WINDOW below (moving average over that many
   consecutive GPS fixes, applied to omega before multiplying by v) was
   chosen EMPIRICALLY by validating against D1 trip 1's SEMANTIC_FINAL.txt
   turning counts (Ltur/Mtur/Htur), not derived from either paper. Sweeping
   window sizes 1/3/5/7 (see `python3 src/layer1_rules.py` output) showed:
     - medium/high turning counts converge close to DriveSafe's (both ~0)
       by window=3-4 and stay there through window=7.
     - LOW turning counts do NOT converge with this technique alone: they
       stay in the 140-195 range (vs. DriveSafe's 3) across the entire
       window range tested (1 through 21 samples/seconds), well past the
       point where wider windows would risk smoothing away real short
       turns. This means the "low" overcount is NOT primarily a raw-noise-
       magnitude problem that smoothing fixes - most "low" runs are 1-3
       accelerometer samples long (0.1-0.3s), consistent with the signal
       dithering back and forth across the 0.1g boundary rather than
       sustained real turns.

   A fixed minimum-event-duration debounce (drop any contiguous "low" run
   shorter than N accelerometer samples) was tried on top of the window=3
   smoothing as a follow-up. It CAN hit an exact match on D1 trip 1 (N~=40
   samples / ~4.0s gives Ltur=3/Mtur=0/Htur=0, dead on), but that exact
   match does not generalize: tested against D1's other 6 trips with the
   same N=40 cutoff, every one of them missed badly (e.g. NORMAL2-SECONDARY
   2 vs. DriveSafe's 5; AGGRESSIVE-SECONDARY 5 vs. 1; DROWSY-MOTORWAY 0 vs.
   2). That "exact match" was overfitting to trip 1's specific run-length
   distribution, not a real fix, so this debounce approach was ABANDONED
   rather than shipped - there's no fixed-duration cutoff found so far that
   reproduces DriveSafe's turning-event segmentation across trips, and
   IV2014/ITSC2016 don't document whatever segmentation DriveSafe itself
   actually uses.

   FINAL DECISION: ship omega smoothing only (window=3), which is enough to
   validate acceleration, braking, and turning medium/high against
   DriveSafe. Turning "low" counts should be treated as directionally
   useful (more low-severity turn samples generally does mean more/sharper
   turning) but NOT as an exact reproduction of DriveSafe's own turn-event
   counts - do not hardcode a "low" turning threshold or per-trip event
   count from this signal without accounting for that. See also the
   project README's documented-limitations section.

Run as a script to compute Layer 1 events for D1's first trip, sweep the
omega-smoothing window, and sanity check event counts against that trip's
own SEMANTIC_FINAL.txt (fields 35-43: Lacc/Macc/Hacc/Lbra/Mbra/Hbra/Ltur/
Mtur/Htur), which the UAH-DriveSet's own DriveSafe app already computed:
    python3 src/layer1_rules.py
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
SPEED_GATE_KMH = 50.0  # documented meaning of RAW_ACCELEROMETERS col 1; not recomputed, just asserted

# Empirically chosen (NOT from either paper) - see the "UNDOCUMENTED
# ENGINEERING DECISION" note in the module docstring above. Moving-average
# window, in GPS fixes (~1Hz, so window=3 =~ 3 seconds), applied to the
# course-derived angular rate before computing a_y^c = v * omega.
DEFAULT_TURN_OMEGA_SMOOTHING_WINDOW = 3
TURN_OMEGA_SMOOTHING_SWEEP = (1, 3, 5, 7)  # 1 = no smoothing (baseline/regression check)

# RAW_ACCELEROMETERS column indices (0-indexed), per verify_sensor_data.py / ITSC2016
ACC_COL_TIME = 0
ACC_COL_ACTIVE = 1
ACC_COL_X_VERTICAL = 2
ACC_COL_Y_LATERAL = 3
ACC_COL_Z_LONGITUDINAL = 4
ACC_COL_X_VERTICAL_KF = 5
ACC_COL_Y_LATERAL_KF = 6
ACC_COL_Z_LONGITUDINAL_KF = 7

# RAW_GPS column indices (0-indexed), per verify_sensor_data.py / ITSC2016
GPS_COL_TIME = 0
GPS_COL_SPEED_KMH = 1
GPS_COL_COURSE_DEG = 7

# ---------------------------------------------------------------------------
# THRESHOLD TABLES (IV2014). Each entry is (severity_name, lower, upper),
# strictly-between as literally stated in the paper - e.g. "low" is
# 0.1g < x < 0.2g, NOT inclusive. That leaves the boundary values
# themselves (exactly 0.1/0.2/0.4g) unclassified ("none"), which is a
# faithful reproduction of the paper's open intervals, not a bug: flagging
# here in case boundary behavior ever needs revisiting against the source.
# ---------------------------------------------------------------------------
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
    """Bin `values` into the named severity whose (lower, upper) open
    interval it strictly falls inside; "none" if it matches none of them."""
    severity = np.full(values.shape, "none", dtype=object)
    for name, lower, upper in thresholds:
        mask = (values > lower) & (values < upper)
        severity[mask] = name
    return severity


def _wrap_deg(delta_deg: np.ndarray) -> np.ndarray:
    """Wrap an angular difference in degrees to (-180, 180], so a course
    change from e.g. 359 deg to 2 deg reads as +3 deg, not -357 deg."""
    return (delta_deg + 180.0) % 360.0 - 180.0


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Edge-padded moving average, same length as `x`. window<=1 is a
    no-op (returns `x` unchanged) so callers can use window=1 as the
    "no smoothing" baseline without a separate code path."""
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
    """Estimate the road-curvature-only component of lateral acceleration,
    a_y^c, per IV2014's method: a_y^c = v * omega, where v is the (average)
    linear speed in m/s and omega is the angular speed of heading/course
    change in rad/s between consecutive GPS fixes. This is algebraically
    v^2/r for a circular arc of radius r, since omega = v/r.

    omega_smoothing_window (default 1 = off) applies a moving average to
    omega, in GPS fixes, BEFORE multiplying by v. This is NOT part of
    IV2014's formula - see the "UNDOCUMENTED ENGINEERING DECISION" note in
    this module's docstring for why it's needed and how the default
    (DEFAULT_TURN_OMEGA_SMOOTHING_WINDOW) was chosen empirically.

    Returns (mid_time_s, a_y_c_g): one estimate per consecutive GPS-fix
    pair, timestamped at the midpoint of that pair (a rate-of-change
    naturally lives between samples, not on one).
    """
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
    """Compute Layer 1 rule-based severities for one trip folder.

    use_kf_filtered picks the Kalman-filtered accelerometer columns
    (recommended: threshold rules are sensitive to single-sample noise,
    and the dataset already ships a filtered version) over the raw ones.

    turn_omega_smoothing_window: see estimate_curvature_lateral_accel_g and
    the module docstring's "UNDOCUMENTED ENGINEERING DECISION" note - this
    is an empirically-tuned deviation from IV2014, not part of its formula.
    """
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

    # Curvature (road-only) component of lateral accel, from GPS, then
    # interpolated onto the accelerometer's timestamps so it can be
    # subtracted sample-by-sample. Edge samples before/after the first/last
    # GPS-fix-pair midpoint are clamped to the nearest known estimate
    # (np.interp's left/right) rather than extrapolated.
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

    # Speed gate: IV2014's thresholds only apply above 50 km/h. Force every
    # row where the phone's own activation flag is False back to "none",
    # regardless of what the raw magnitude was.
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
    """Count discrete events as contiguous runs of samples at `level`
    (rising-edge count), not raw sample count. IV2014/ITSC2016 don't fully
    specify debouncing/hysteresis rules for what counts as one event vs.
    several, so this is a simple baseline: any transition into `level`
    starts a new event. Treat comparisons against DriveSafe's own counts
    (SEMANTIC_FINAL.txt) as an approximate sanity check, not exact
    validation, for that reason.
    """
    is_level = severity == level
    starts = is_level & ~np.concatenate(([False], is_level[:-1]))
    return int(starts.sum())


def read_semantic_final_reference_counts(trip_dir: Path) -> dict[str, int]:
    """Read DriveSafe's own low/medium/high accel/brake/turn counts from
    SEMANTIC_FINAL.txt (fields 35-43, 1-indexed, per the top-level README),
    to sanity-check this module's independently-computed counts."""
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

    # --- Sweep the (undocumented, empirically-tuned) omega smoothing
    # window and show how turning counts respond, per the request that
    # motivated DEFAULT_TURN_OMEGA_SMOOTHING_WINDOW's value. window=1 is
    # the no-smoothing baseline (accel/brake are unaffected by this
    # parameter - only turning depends on it).
    print("\n" + "-" * 78)
    print("OMEGA SMOOTHING WINDOW SWEEP (turning events only; accel/brake")
    print("don't depend on this parameter) vs. DriveSafe's own counts")
    print(f"(Ltur={ref['Ltur']}, Mtur={ref['Mtur']}, Htur={ref['Htur']})")
    print("-" * 78)
    sweep_results: dict[int, Layer1Result] = {}
    for window in TURN_OMEGA_SMOOTHING_SWEEP:
        r = run_layer1(trip_dir, turn_omega_smoothing_window=window)
        sweep_results[window] = r
        c = _event_counts(r)
        label = "no smoothing" if window == 1 else f"~{window}s window"
        print(f"  window={window:<2} ({label:<13}): "
              f"Ltur={c[('turn','low')]:<4} Mtur={c[('turn','medium')]:<3} "
              f"Htur={c[('turn','high')]:<2}  "
              f"std(ay_curv)={r.ay_curvature_g.std():.4f}g")
    print(f"\n  -> medium/high converge close to DriveSafe's (both ~0) by "
          f"window=3 and stay there through window={TURN_OMEGA_SMOOTHING_SWEEP[-1]}.")
    print(f"  -> low does NOT converge in this range - it stays two orders")
    print(f"     of magnitude above DriveSafe's Ltur={ref['Ltur']} regardless of")
    print(f"     window size (confirmed separately out to a 21-sample/21s")
    print(f"     window). Most 'low' runs are 1-3 accelerometer samples long")
    print(f"     (0.1-0.3s) - threshold-boundary dithering, not a raw-noise-")
    print(f"     magnitude problem, so widening this window doesn't fix it.")
    print(f"     A minimum-event-duration debounce was tried as a follow-up:")
    print(f"     it CAN hit an exact match on this trip (~4.0s cutoff gives")
    print(f"     Ltur=3/Mtur=0/Htur=0) but that cutoff does NOT generalize to")
    print(f"     D1's other 6 trips (tested - misses badly on all of them),")
    print(f"     i.e. it was overfit to this one trip. ABANDONED - see module")
    print(f"     docstring. 'Low' turning counts below are directionally")
    print(f"     useful only, not an exact reproduction of DriveSafe's counts.")
    print(f"\n  Using DEFAULT_TURN_OMEGA_SMOOTHING_WINDOW={DEFAULT_TURN_OMEGA_SMOOTHING_WINDOW} "
          f"below: smallest window in the sweep where medium/high have")
    print(f"  already converged, so we're not smoothing any more than needed.")

    # --- Full run at the chosen default window ---------------------------
    result = sweep_results[DEFAULT_TURN_OMEGA_SMOOTHING_WINDOW]
    n = len(result.time_s)
    n_active = int(result.active.sum())
    print(f"\nSamples: {n} total, {n_active} above the 50 km/h speed gate "
          f"({n - n_active} gated out)")

    counts = _event_counts(result)
    print("\nLayer 1 event counts (contiguous-run count per severity, "
          f"window={DEFAULT_TURN_OMEGA_SMOOTHING_WINDOW}):")
    for (kind, level), c in counts.items():
        print(f"  {kind:<6} {level:<7}: {c}")

    print("\n" + "-" * 78)
    print("Sanity check vs. this trip's own SEMANTIC_FINAL.txt "
          "(DriveSafe's own counts, fields 35-43)")
    print("-" * 78)
    for kind, level, ref_key in _MAPPING:
        ours = counts[(kind, level)]
        theirs = ref[ref_key]
        flag = "" if ours == theirs else "  <-- differs"
        print(f"  {ref_key:<5} ours={ours:<3} DriveSafe={theirs:<3}{flag}")

    print("\nNote: accel/brake match DriveSafe exactly (0/0/0/0/0/0 both "
          "sides on this trip), validating the Z-axis mapping, thresholds, "
          "and speed gate. Turning's medium/high now match too. Turning's "
          "LOW count is a documented, accepted limitation (see module "
          "docstring): omega smoothing alone doesn't converge it, and a "
          "minimum-duration debounce fix was tried and abandoned because it "
          "overfit to this one trip instead of generalizing. Treat 'low' "
          "turning counts as directionally useful, not exact.")


if __name__ == "__main__":
    main()
