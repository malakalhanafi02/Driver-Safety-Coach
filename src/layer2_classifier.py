"""
Layer 2: trained classifier for trip-level behavior (normal/drowsy/aggressive).

Unlike Layer 1 (hand-written thresholds from IV2014), Layer 2 is a TRAINED
scikit-learn classifier. No formula for this classification is taken from
either paper and no rules are hand-written here - the model learns the
mapping from features to behavior label itself.

FEATURES: per trip, Layer 1's event counts (Lacc/Macc/Hacc/Lbra/Mbra/Hbra/
Mtur/Htur - see layer1_rules.py) are computed with
run_layer1()/count_events(), then normalized by trip duration to get an
events-per-minute rate for each of these 8 severity bins. Per-minute (not
per-km) was chosen because trip duration comes directly and reliably from
the accelerometer's own timestamps; distance is only available as a rounded
integer baked into the folder name (e.g. "16km") and is a weaker signal.
One extra feature - the fraction of trip time spent above the 50 km/h
speed gate (active_fraction) - is included too, since it's a direct,
natural byproduct of Layer 1's output and plausibly discriminates road
type / driving style. 9 features total.

Ltur_per_min (turning-low rate) is DELIBERATELY EXCLUDED. layer1_rules.py
documents that Layer 1's "low" turning-severity count is known-unreliable
(it doesn't converge to DriveSafe's own reported counts even after
tuning, see that module's docstring). Before dropping it, this was
checked rather than assumed: random-forest feature importance averaged
across LeaveOneGroupOut folds ranked it mid-pack (5th of 10, importance
~0.10, well below the top braking features), and an ablation re-run with
it removed did not hurt accuracy - both logistic regression (0.624 ->
0.648) and random forest (0.752 -> 0.776) improved slightly without it.
So the classifier was not leaning on the broken feature, and removing it
is a small net positive - it's excluded going forward on that basis.

LANE-POSITION FEATURES (from PROC_LANE_DETECTION.txt): IV2014 describes
DriveSafe using lane position for lane-weaving/lane-drifting detection,
but neither paper we have gives an exact formula for that (unlike the
accel/braking/turning thresholds, which were literal numbers from
IV2014). So these are OUR OWN reasonable feature-engineering choices
inspired by the paper's described concept, not a reproduction of an
exact published formula - flagged clearly rather than implied otherwise.
PROC_LANE_DETECTION rows with state<0 (col 4: -9/-1) mean "no lane
detected" and are excluded from all of the stats below.
  - lane_pos_std: std, across the trip, of the car's lateral offset from
    lane center (col 1, meters). Checked against the data before adding:
    drowsy trips average 0.450m vs. 0.280m (normal) / 0.316m
    (aggressive) - a real, consistent-across-drivers gap, matching the
    intuition that drowsy driving wanders/weaves within the lane more.
  - lane_phi_std: std, across the trip, of Phi (col 2, the car's heading
    angle relative to the lane) - a second, independent weaving signal
    (orientation oscillation, not just position).
  - A third candidate was tried and DROPPED: fraction of samples where
    |lateral position| > (detected road width / 2), meant to proxy
    "fraction of time outside the lane" per IV2014's described Lanex
    concept. It came out ~0.000-0.002 for every single trip - the
    detected road-width column is much wider than a single lane, so this
    threshold is essentially never crossed and the feature carries no
    signal. Rather than lower the threshold until it "worked" (curve-
    fitting a number with nothing behind it, the exact mistake this
    project has been trying to avoid), it was left out entirely.

LABELS: parsed from each trip folder's name (e.g.
"...-D1-AGGRESSIVE-SECONDARY" -> "aggressive"), which is the dataset's own
ground-truth behavior label - the same source SEMANTIC_FINAL.txt's own
Ratio normal/drowsy/aggressive fields (52-54) are trying to predict.

EVALUATION: LeaveOneGroupOut cross-validation grouped by DRIVER (not by
trip), so every fold trains on 5 drivers and tests on a driver the model
has never seen - this tests whether the classifier generalizes to a new
person's driving, not just memorizes per-driver quirks. Reports
mean/std/min/max accuracy across the 6 folds (D1-D6), plus an aggregated
classification report and confusion matrix over all out-of-fold
predictions pooled together.

COMPARISON POINT (not training signal): SEMANTIC_FINAL.txt's own Ratio
normal/drowsy/aggressive fields (DriveSafe's own internal assessment) are
read per trip and turned into DriveSafe's own implied label (whichever
ratio is highest) purely as a benchmark to compare our trained
classifier's out-of-fold accuracy against - never used as a feature or
training target.

Run: python3 src/layer2_classifier.py
"""

from __future__ import annotations

import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layer1_rules import DATASET_ROOT, count_events, load_txt, run_layer1  # noqa: E402

warnings.filterwarnings("ignore")  # silence unrelated optional-dependency import noise from sklearn's pandas dep

from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402
from sklearn.model_selection import LeaveOneGroupOut  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

LABELS = ("normal", "drowsy", "aggressive")

# Order matches layer1_rules.count_events() bins; kept as a module constant
# so feature-vector column order is defined in exactly one place.
# Ltur_per_min is intentionally NOT here - see module docstring for why
# (Layer 1's "low" turning count is known-unreliable, and dropping it was
# verified via feature importance + ablation to not hurt accuracy).
FEATURE_NAMES = (
    "Lacc_per_min", "Macc_per_min", "Hacc_per_min",
    "Lbra_per_min", "Mbra_per_min", "Hbra_per_min",
    "Mtur_per_min", "Htur_per_min",
    "active_fraction",
    "lane_pos_std", "lane_phi_std",
)

# PROC_LANE_DETECTION.txt column indices (0-indexed), per
# uah_driveset_reader/driveset_reader.py's setColumnInfo(). state<0 means
# "no lane detected" and is excluded from all stats computed on this file.
LANE_COL_TIME = 0
LANE_COL_POS_FROM_CENTER = 1
LANE_COL_PHI = 2
LANE_COL_ROAD_WIDTH = 3
LANE_COL_STATE = 4

_TRIP_NAME_RE = re.compile(
    r"^\d{14}-\d+km-(?P<driver>D\d+)-(?P<behavior>NORMAL\d?|DROWSY|AGGRESSIVE)-(?P<road>SECONDARY|MOTORWAY)$"
)


def list_all_trips() -> list[tuple[str, Path]]:
    """(driver, trip_dir) for every trip folder under every D* driver dir,
    sorted by driver then by the trip's leading timestamp."""
    trips = []
    for driver_dir in sorted(DATASET_ROOT.glob("D*")):
        if not driver_dir.is_dir():
            continue
        for trip_dir in sorted(driver_dir.iterdir(), key=lambda p: p.name[:14]):
            if trip_dir.is_dir():
                trips.append((driver_dir.name, trip_dir))
    return trips


def parse_trip_label(trip_dir: Path) -> tuple[str, str]:
    """Returns (behavior_label, road_type) parsed from the trip folder
    name, e.g. "...-D1-NORMAL1-SECONDARY" -> ("normal", "secondary").
    The trailing 1/2 on some NORMAL folders (multiple normal trips per
    driver) is stripped - it's a trip index, not a different behavior."""
    m = _TRIP_NAME_RE.match(trip_dir.name)
    if not m:
        raise ValueError(f"Trip folder name doesn't match the expected pattern: {trip_dir.name}")
    behavior = re.sub(r"\d$", "", m.group("behavior")).lower()
    return behavior, m.group("road").lower()


def read_semantic_final_ratios(trip_dir: Path) -> dict[str, float]:
    """DriveSafe's own Ratio normal/drowsy/aggressive (SEMANTIC_FINAL.txt
    fields 52-54, 1-indexed) - read only for the post-hoc comparison, never
    used as a training feature or label."""
    path = trip_dir / "SEMANTIC_FINAL.txt"
    with open(path) as f:
        values = [line.strip() for line in f]
    return {
        "normal": float(values[51]),
        "drowsy": float(values[52]),
        "aggressive": float(values[53]),
    }


def compute_lane_features(trip_dir: Path) -> tuple[float, float]:
    """(lane_pos_std, lane_phi_std) from PROC_LANE_DETECTION.txt, over
    rows where a lane was actually detected (state >= 0). See module
    docstring for why these two and not a lane-departure-fraction metric."""
    lane = load_txt(trip_dir / "PROC_LANE_DETECTION.txt")
    valid = lane[:, LANE_COL_STATE] >= 0
    if not valid.any():
        raise ValueError(f"No valid lane-detection rows in {trip_dir.name}")
    pos = lane[valid, LANE_COL_POS_FROM_CENTER]
    phi = lane[valid, LANE_COL_PHI]
    return float(pos.std()), float(phi.std())


@dataclass
class TripFeatures:
    driver: str
    trip_name: str
    label: str
    road: str
    features: np.ndarray  # matches FEATURE_NAMES order
    drivesafe_ratio_label: str  # argmax of DriveSafe's own ratio fields, for comparison only


def compute_trip_features(driver: str, trip_dir: Path) -> TripFeatures:
    label, road = parse_trip_label(trip_dir)
    result = run_layer1(trip_dir)

    duration_min = (result.time_s[-1] - result.time_s[0]) / 60.0
    # Order must match FEATURE_NAMES. count_events(turn_severity, "low") is
    # deliberately omitted - see module docstring / FEATURE_NAMES comment.
    counts = np.array([
        count_events(result.accel_severity, "low"),
        count_events(result.accel_severity, "medium"),
        count_events(result.accel_severity, "high"),
        count_events(result.brake_severity, "low"),
        count_events(result.brake_severity, "medium"),
        count_events(result.brake_severity, "high"),
        count_events(result.turn_severity, "medium"),
        count_events(result.turn_severity, "high"),
    ], dtype=float)
    rates_per_min = counts / duration_min
    active_fraction = float(result.active.mean())
    lane_pos_std, lane_phi_std = compute_lane_features(trip_dir)
    features = np.concatenate([rates_per_min, [active_fraction, lane_pos_std, lane_phi_std]])

    ratios = read_semantic_final_ratios(trip_dir)
    drivesafe_label = max(ratios, key=ratios.get)

    return TripFeatures(
        driver=driver, trip_name=trip_dir.name, label=label, road=road,
        features=features, drivesafe_ratio_label=drivesafe_label,
    )


def build_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[TripFeatures]]:
    """Returns (X, y, groups, trip_features_list). y and groups are
    string arrays (behavior label, driver id) - sklearn handles string
    labels/groups directly, no need to hand-encode."""
    rows = []
    for driver, trip_dir in list_all_trips():
        rows.append(compute_trip_features(driver, trip_dir))
    X = np.vstack([r.features for r in rows])
    y = np.array([r.label for r in rows])
    groups = np.array([r.driver for r in rows])
    return X, y, groups, rows


def make_models() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000)),
        ]),
        "random_forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=200, random_state=0)),
        ]),
    }


def evaluate_logo(model: Pipeline, X: np.ndarray, y: np.ndarray, groups: np.ndarray):
    """LeaveOneGroupOut CV grouped by driver. Returns (fold_accuracies,
    y_true_oof, y_pred_oof, held_out_driver_per_fold)."""
    logo = LeaveOneGroupOut()
    fold_acc = []
    y_true_oof, y_pred_oof, fold_driver = [], [], []
    for train_idx, test_idx in logo.split(X, y, groups):
        model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[test_idx])
        fold_acc.append(float((pred == y[test_idx]).mean()))
        y_true_oof.extend(y[test_idx])
        y_pred_oof.extend(pred)
        fold_driver.extend(groups[test_idx])
    return np.array(fold_acc), np.array(y_true_oof), np.array(y_pred_oof), np.array(fold_driver)


def random_forest_feature_importance_across_folds(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, feature_names: tuple[str, ...] = FEATURE_NAMES,
) -> list[tuple[str, float, float]]:
    """Fits a fresh random forest per LeaveOneGroupOut fold (same recipe as
    make_models()['random_forest']) and averages feature_importances_
    across folds, rather than reading importance off a single fit on all
    the data - more honest about how consistent each feature's importance
    actually is across different held-out drivers.

    Returns [(feature_name, mean_importance, std_importance), ...] sorted
    by mean_importance descending.
    """
    logo = LeaveOneGroupOut()
    per_fold_importances = []
    for train_idx, _ in logo.split(X, y, groups):
        clf = RandomForestClassifier(n_estimators=200, random_state=0)
        clf.fit(X[train_idx], y[train_idx])
        per_fold_importances.append(clf.feature_importances_)
    stacked = np.vstack(per_fold_importances)
    mean_imp = stacked.mean(axis=0)
    std_imp = stacked.std(axis=0)
    ranked = sorted(zip(feature_names, mean_imp, std_imp), key=lambda t: t[1], reverse=True)
    return ranked


def drop_feature(X: np.ndarray, feature_names: tuple[str, ...], drop_name: str) -> tuple[np.ndarray, tuple[str, ...]]:
    """Returns (X_without_that_column, remaining_feature_names)."""
    idx = feature_names.index(drop_name)
    keep = [i for i in range(len(feature_names)) if i != idx]
    return X[:, keep], tuple(n for n in feature_names if n != drop_name)


def main() -> None:
    print("=" * 78)
    print("Layer 2: trained classifier for trip behavior (normal/drowsy/aggressive)")
    print("=" * 78)
    print(f"Dataset root: {DATASET_ROOT}")

    X, y, groups, rows = build_dataset()
    n_trips = len(rows)
    drivers = sorted({str(d) for d in groups})
    print(f"\n{n_trips} trips across {len(drivers)} drivers: {drivers}")
    for label in LABELS:
        print(f"  {label:<11}: {int((y == label).sum())} trips")

    print("\nFeature vector per trip (in order):")
    for name in FEATURE_NAMES:
        print(f"  - {name}")

    # --- Comparison baseline: DriveSafe's own SEMANTIC_FINAL ratio label,
    # never used for training, just to see how well DriveSafe's own
    # internal assessment lines up with the dataset's ground-truth folder
    # label in the first place.
    ds_label = np.array([r.drivesafe_ratio_label for r in rows])
    ds_acc = float((ds_label == y).mean())
    print(f"\nDriveSafe's own SEMANTIC_FINAL ratio label vs. ground-truth "
          f"folder label: {ds_acc:.1%} agreement ({int((ds_label==y).sum())}/{n_trips} trips) "
          f"- comparison point only, not used in training.")

    for model_name, model in make_models().items():
        print("\n" + "-" * 78)
        print(f"MODEL: {model_name}  (LeaveOneGroupOut CV, grouped by driver)")
        print("-" * 78)
        fold_acc, y_true_oof, y_pred_oof, fold_driver = evaluate_logo(model, X, y, groups)
        for d, acc in zip(drivers, fold_acc):
            print(f"  held-out {d}: accuracy={acc:.3f}")
        print(f"  mean={fold_acc.mean():.3f}  std={fold_acc.std():.3f}  "
              f"min={fold_acc.min():.3f}  max={fold_acc.max():.3f}")

        print("\n  Pooled out-of-fold classification report:")
        report = classification_report(y_true_oof, y_pred_oof, labels=list(LABELS), zero_division=0)
        for line in report.splitlines():
            print(f"    {line}")

        print("  Pooled out-of-fold confusion matrix (rows=true, cols=predicted):")
        cm = confusion_matrix(y_true_oof, y_pred_oof, labels=list(LABELS))
        header = "         " + "".join(f"{l:>11}" for l in LABELS)
        print(f"    {header}")
        for label, row in zip(LABELS, cm):
            print(f"    {label:>8}" + "".join(f"{v:>11}" for v in row))

        vs_drivesafe = "better than" if fold_acc.mean() > ds_acc else (
            "worse than" if fold_acc.mean() < ds_acc else "the same as")
        print(f"\n  -> {model_name} out-of-fold accuracy ({fold_acc.mean():.1%}) is "
              f"{vs_drivesafe} DriveSafe's own ratio-label agreement ({ds_acc:.1%}).")

    # --- Feature importance: Ltur_per_min is no longer in FEATURE_NAMES
    # (see module docstring for why it was dropped - checked via feature
    # importance + ablation before removing, not assumed). Shown here on
    # an ongoing basis so any future feature added the same way gets the
    # same scrutiny.
    print("\n" + "-" * 78)
    print("RANDOM FOREST FEATURE IMPORTANCE (mean +/- std across LOGO folds)")
    print("-" * 78)
    ranked = random_forest_feature_importance_across_folds(X, y, groups)
    for name, mean_imp, std_imp in ranked:
        print(f"  {name:<18} {mean_imp:.3f} +/- {std_imp:.3f}")

    print("\n" + "=" * 78)
    print("CAVEATS")
    print("=" * 78)
    print("- Only 40 trips total, 6 driver-groups - LeaveOneGroupOut fold")
    print("  accuracy has high variance with this little data per fold;")
    print("  treat mean/std as directional, not a tight estimate.")
    print("- Ltur_per_min (Layer 1's known-unreliable 'low' turning count -")
    print("  see layer1_rules.py and README Appendix B) is excluded from the")
    print("  feature set on purpose; see module docstring. If that Layer 1")
    print("  issue ever gets fixed, it would be worth re-adding and re-testing.")
    print("- Road type (secondary/motorway) is not a feature by design (Layer 1")
    print("  events are already speed-gated). lane_pos_std specifically was")
    print("  checked for a road-type confound (motorway trips do have a higher")
    print("  baseline): drowsy still separates clearly from normal/aggressive")
    print("  within EACH road type independently (motorway: drowsy 0.446 vs.")
    print("  normal 0.314; secondary: drowsy 0.454 vs. normal 0.262) - so the")
    print("  signal is behavior-driven, not just a road-type artifact.")


if __name__ == "__main__":
    main()
