"""
Verify raw UAH-DriveSet sensor units and format before hardcoding any
thresholds, checked against the reader tool source and the ITSC2016
paper instead of assumed. Flags anything still undocumented.

Run: python3 src/verify_sensor_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = REPO_ROOT / "data" / "raw" / "UAH-DRIVESET-v1"
READER_SOURCE = DATASET_ROOT / "uah_driveset_reader" / "driveset_reader.py"
TOP_README = DATASET_ROOT / "README"

DRIVER = "D1"

ITSC2016_CITATION = (
    'E. Romera, L.M. Bergasa, R. Arroyo, "Need Data for Driver Behaviour '
    'Analysis? Presenting the Public UAH-DriveSet", ITSC 2016.'
)

# Base labels are from driveset_reader.py's setColumnInfo(); axis
# semantics and accuracy units are from the ITSC2016 paper instead.
# Column 0 (timestamp) isn't labeled by the reader - inferred from its
# own plotting code (self.datax = self.data[:, 0]).
RAW_ACCELEROMETERS_COLUMNS = {
    0: "Timestamp (s), inferred",
    1: "Activation bool (1 if speed>50km/h)",
    2: "X accel (Gs) = vertical [ITSC2016]",
    3: "Y accel (Gs) = lateral/turning [ITSC2016]",
    4: "Z accel (Gs) = longitudinal, +accel/-brake [ITSC2016]",
    5: "X accel KF-filtered (Gs) = vertical [ITSC2016]",
    6: "Y accel KF-filtered (Gs) = lateral/turning [ITSC2016]",
    7: "Z accel KF-filtered (Gs) = longitudinal, +accel/-brake [ITSC2016]",
    8: "Roll (degrees)",
    9: "Pitch (degrees)",
    10: "Yaw (degrees)",
}

RAW_GPS_COLUMNS = {
    0: "Timestamp (s), inferred",
    1: "Speed (km/h)",
    2: "Latitude",
    3: "Longitude",
    4: "Altitude, unit unconfirmed",
    5: "Vertical accuracy (degrees, per ITSC2016)",
    6: "Horizontal accuracy (degrees, per ITSC2016)",
    7: "Course (degrees)",
    8: "Difcourse: course variation",
    9: "Position state [internal]",
    10: "Lanex dist state [internal]",
    11: "Lanex history [internal]",
}

# Undocumented anywhere in the bundle or the paper; guessed from
# eyeballing the raw values.
EVENTS_INERTIAL_GUESS = [
    "col0: timestamp (s), guess",
    "col1: event type code, guess",
    "col2: severity/level code, guess",
    "col3: latitude, guess",
    "col4: longitude, guess",
    "col5: wall-clock timestamp YYYYMMDDhhmmss, guess",
]

STILL_UNVERIFIED = [
    "GPS altitude units - likely meters, not stated in either paper",
    "EVENTS_INERTIAL.txt column layout - undocumented anywhere",
    "PROC_LANE_DETECTION / PROC_VEHICLE_DETECTION / PROC_OPENSTREETMAP_DATA "
    "column layouts - reader tool source only, not paper-verified",
    "Whether 10Hz accel / 1Hz GPS sampling holds across all 6 drivers",
]


def find_first_trip(driver: str) -> Path:
    """Return the chronologically first trip folder for a driver."""
    driver_dir = DATASET_ROOT / driver
    if not driver_dir.is_dir():
        sys.exit(f"ERROR: driver folder not found: {driver_dir}")
    trip_dirs = [p for p in driver_dir.iterdir() if p.is_dir()]
    if not trip_dirs:
        sys.exit(f"ERROR: no trip folders found under {driver_dir}")
    trip_dirs.sort(key=lambda p: p.name[:14])  # leading timestamp
    return trip_dirs[0]


def load_txt(path: Path) -> np.ndarray:
    if not path.exists():
        sys.exit(f"ERROR: expected file missing: {path}")
    return np.genfromtxt(path, dtype=float)


def describe_sampling(timestamps: np.ndarray, label: str) -> None:
    dt = np.diff(timestamps)
    print(f"  {label}: n={len(timestamps)}  "
          f"dt mean={dt.mean():.4f}s std={dt.std():.4f}s  "
          f"~{1.0 / dt.mean():.2f}Hz")


def print_column_ranges(data: np.ndarray, columns: dict[int, str]) -> None:
    for idx, label in columns.items():
        if idx >= data.shape[1]:
            print(f"  col {idx}: <declared but file only has {data.shape[1]} columns> - {label}")
            continue
        col = data[:, idx]
        print(f"  col {idx:>2}: min={col.min():>12.4f}  max={col.max():>12.4f}"
              f"  mean={col.mean():>12.4f}   {label}")


def main() -> None:
    print("=" * 78)
    print("UAH-DriveSet raw sensor verification")
    print("=" * 78)
    print(f"Dataset root : {DATASET_ROOT}")
    print(f"README       : {TOP_README}")
    print(f"Reader source: {READER_SOURCE}")
    print(f"Paper        : {ITSC2016_CITATION}")

    trip_dir = find_first_trip(DRIVER)
    print(f"\nDriver/trip: {DRIVER} / {trip_dir.name}")

    acc = load_txt(trip_dir / "RAW_ACCELEROMETERS.txt")
    gps = load_txt(trip_dir / "RAW_GPS.txt")
    events_path = trip_dir / "EVENTS_INERTIAL.txt"

    print("\n" + "-" * 78)
    print(f"RAW_ACCELEROMETERS.txt  {acc.shape}")
    print("-" * 78)
    if acc.shape[1] != len(RAW_ACCELEROMETERS_COLUMNS):
        print(f"  !! {acc.shape[1]} columns in file, "
              f"{len(RAW_ACCELEROMETERS_COLUMNS)} documented")
    print_column_ranges(acc, RAW_ACCELEROMETERS_COLUMNS)

    print("\n" + "-" * 78)
    print(f"RAW_GPS.txt  {gps.shape}")
    print("-" * 78)
    if gps.shape[1] != len(RAW_GPS_COLUMNS):
        print(f"  !! {gps.shape[1]} columns in file, "
              f"{len(RAW_GPS_COLUMNS)} documented")
    print_column_ranges(gps, RAW_GPS_COLUMNS)

    print("\n" + "-" * 78)
    print("Sampling rate (paper: accel 10Hz, downsampled from 100Hz; GPS 1Hz)")
    print("-" * 78)
    describe_sampling(acc[:, 0], "RAW_ACCELEROMETERS")
    describe_sampling(gps[:, 0], "RAW_GPS")

    print("\n" + "-" * 78)
    print("Units (confirmed against ITSC2016 unless noted)")
    print("-" * 78)
    print("  Acceleration: Gs (g-force), not m/s^2")
    print("  Speed: km/h, not m/s")
    print("  Lat/lon: decimal degrees")
    print("  Altitude: unit not stated anywhere - inferred meters")
    print("  GPS vertical/horizontal accuracy: degrees, not meters (unusual, but per paper)")
    print("  Roll/Pitch/Yaw: degrees")

    print("\n" + "-" * 78)
    print("Axis mapping (ITSC2016): X=vertical  Y=lateral  Z=longitudinal (+accel/-brake)")
    print("-" * 78)
    z, zkf = acc[:, 4], acc[:, 7]
    print(f"  Z range: raw [{z.min():.3f}, {z.max():.3f}]  "
          f"KF [{zkf.min():.3f}, {zkf.max():.3f}] Gs")
    print("  centered near 0: gravity is removed by the phone's per-route calibration")

    activation = acc[:, 1]
    speed = gps[:, 1]
    gate_ok = activation.min() == 1 and speed.min() > 50
    print(f"\nSpeed-gate check: activation flag always 1, "
          f"speed range [{speed.min():.1f}, {speed.max():.1f}] km/h - "
          f"{'consistent' if gate_ok else '!! FLAG: inconsistent'}")

    print("\n" + "-" * 78)
    print("EVENTS_INERTIAL.txt - undocumented, column layout unverified")
    print("-" * 78)
    if events_path.exists():
        events = load_txt(events_path)
        print(f"  shape: {events.shape}")
        with open(events_path) as f:
            for i, line in enumerate(f):
                if i >= 3:
                    break
                print(f"  {line.rstrip()}")
        for line in EVENTS_INERTIAL_GUESS:
            print(f"    {line}")
    else:
        print(f"  not found at {events_path}")

    print("\n" + "-" * 78)
    print("Still unverified")
    print("-" * 78)
    for item in STILL_UNVERIFIED:
        print(f"  - {item}")


if __name__ == "__main__":
    main()
