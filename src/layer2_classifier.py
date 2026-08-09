"""
Layer 2: trained classifier for trip behavior (normal/drowsy/aggressive).

Scikit-learn model (logistic regression, random forest) trained on Layer
1 event rates plus lane-position features from PROC_LANE_DETECTION.txt.
Evaluated with LeaveOneGroupOut cross-validation, grouped by driver.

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

warnings.filterwarnings("ignore")  # suppress sklearn's pandas import warnings

from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402
from sklearn.model_selection import LeaveOneGroupOut  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

LABELS = ("normal", "drowsy", "aggressive")

# feature vector column order (Ltur_per_min omitted, unreliable in Layer 1)
FEATURE_NAMES = (
    "Lacc_per_min", "Macc_per_min", "Hacc_per_min",
    "Lbra_per_min", "Mbra_per_min", "Hbra_per_min",
    "Mtur_per_min", "Htur_per_min",
    "active_fraction",
    "lane_pos_std", "lane_phi_std",
)

# PROC_LANE_DETECTION.txt columns; state<0 = no lane detected
LANE_COL_TIME = 0
LANE_COL_POS_FROM_CENTER = 1
LANE_COL_PHI = 2
LANE_COL_ROAD_WIDTH = 3
LANE_COL_STATE = 4

_TRIP_NAME_RE = re.compile(
    r"^\d{14}-\d+km-(?P<driver>D\d+)-(?P<behavior>NORMAL\d?|DROWSY|AGGRESSIVE)-(?P<road>SECONDARY|MOTORWAY)$"
)


def list_all_trips() -> list[tuple[str, Path]]:
    """List every trip folder across all drivers, sorted by driver then timestamp."""
    trips = []
    for driver_dir in sorted(DATASET_ROOT.glob("D*")):
        if not driver_dir.is_dir():
            continue
        for trip_dir in sorted(driver_dir.iterdir(), key=lambda p: p.name[:14]):
            if trip_dir.is_dir():
                trips.append((driver_dir.name, trip_dir))
    return trips


def parse_trip_label(trip_dir: Path) -> tuple[str, str]:
    """Parse (behavior, road_type) from a trip folder name."""
    m = _TRIP_NAME_RE.match(trip_dir.name)
    if not m:
        raise ValueError(f"Trip folder name doesn't match the expected pattern: {trip_dir.name}")
    behavior = re.sub(r"\d$", "", m.group("behavior")).lower()
    return behavior, m.group("road").lower()


def read_semantic_final_ratios(trip_dir: Path) -> dict[str, float]:
    """Read DriveSafe's normal/drowsy/aggressive ratio from SEMANTIC_FINAL.txt."""
    path = trip_dir / "SEMANTIC_FINAL.txt"
    with open(path) as f:
        values = [line.strip() for line in f]
    return {
        "normal": float(values[51]),
        "drowsy": float(values[52]),
        "aggressive": float(values[53]),
    }


def compute_lane_features(trip_dir: Path) -> tuple[float, float]:
    """Compute (lane_pos_std, lane_phi_std) from PROC_LANE_DETECTION.txt."""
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
    # order must match FEATURE_NAMES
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
    """Build the (X, y, groups, trip_features) arrays for all trips."""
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
    """Run LeaveOneGroupOut cross-validation grouped by driver."""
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
    """Average random-forest feature importance across LOGO folds."""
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
    """Drop one named column from a feature matrix."""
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

    ds_label = np.array([r.drivesafe_ratio_label for r in rows])
    ds_acc = float((ds_label == y).mean())
    print(f"\nDriveSafe's own ratio-label agreement with ground truth: "
          f"{ds_acc:.1%} ({int((ds_label==y).sum())}/{n_trips})")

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

        print(f"\n  {model_name} accuracy: {fold_acc.mean():.1%} "
              f"(DriveSafe comparison: {ds_acc:.1%})")

    print("\n" + "-" * 78)
    print("RANDOM FOREST FEATURE IMPORTANCE (mean +/- std across LOGO folds)")
    print("-" * 78)
    ranked = random_forest_feature_importance_across_folds(X, y, groups)
    for name, mean_imp, std_imp in ranked:
        print(f"  {name:<18} {mean_imp:.3f} +/- {std_imp:.3f}")


if __name__ == "__main__":
    main()
