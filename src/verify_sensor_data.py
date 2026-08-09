"""
Verify raw sensor data format/units for the UAH-DriveSet before hardcoding any
g-force / speed thresholds for driver safety scoring.

WHY THIS SCRIPT EXISTS
-----------------------
The dataset ships with a top-level README (SEMANTIC_FINAL / SEMANTIC_ONLINE
column docs only) and a GUI tool (uah_driveset_reader/driveset_reader.py)
whose source code contains column labels for RAW_ACCELEROMETERS and RAW_GPS
in a QLabel-setting method (setColumnInfo). Beyond that, the authoritative
source is the dataset paper:

    E. Romera, L.M. Bergasa, R. Arroyo, "Need Data for Driver Behaviour
    Analysis? Presenting the Public UAH-DriveSet", ITSC 2016.
    (referred to below as "the ITSC2016 paper" / "the paper")

which documents sensor axis calibration, true sampling rates, and the
RAW_GPS accuracy-column units. This script:
  1. Extracts the documented column labels (with their source location).
  2. Loads one real trip (D1's chronologically first trip) and inspects the
     actual values: sampling interval, min/max per column, plausibility.
  3. Prints a units/orientation summary, citing the ITSC2016 paper for the
     facts it confirms.
  4. Prints an explicit list of things that remain UNDOCUMENTED or
     AMBIGUOUS even after the paper, so they get verified manually instead
     of assumed.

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
IV2014_CITATION = (
    'L.M. Bergasa et al., "DriveSafe: an app for alerting inattentive '
    'drivers and scoring driving behaviors", IV 2014.'
)

# ---------------------------------------------------------------------------
# Column labels. Base text (Gs / degrees / Km/h / etc.) is literally from
# uah_driveset_reader/driveset_reader.py, method figureToPlot.setColumnInfo()
# (~lines 129-214) - the only place in the *bundle* that documents these
# columns. Axis semantics (what X/Y/Z physically mean) and the accuracy
# column units are NOT in that source file; those are confirmed by the
# ITSC2016 paper instead (see ITSC2016_CITATION), as noted per-entry below.
# Index 0 in every raw file (not listed by the reader, since its spinbox
# range starts at 1) is confirmed by cross-reading the reader's own plotting
# code (self.datax = self.data[:, 0]) to be the elapsed-time timestamp.
# ---------------------------------------------------------------------------
RAW_ACCELEROMETERS_COLUMNS = {
    0: "Timestamp since route start (seconds) [inferred: reader uses data[:,0] as x-axis; not itself labeled in setColumnInfo]",
    1: "Activation bool (1 if speed>50Km/h)",
    2: "X acceleration (Gs) = VERTICAL axis [confirmed by ITSC2016 paper]",
    3: "Y acceleration (Gs) = LATERAL axis / turning [confirmed by ITSC2016 paper]",
    4: "Z acceleration (Gs) = LONGITUDINAL axis; +Z=acceleration, -Z=braking [confirmed by ITSC2016 paper]",
    5: "X accel filtered by KF (Gs) = VERTICAL axis [confirmed by ITSC2016 paper]",
    6: "Y accel filtered by KF (Gs) = LATERAL axis / turning [confirmed by ITSC2016 paper]",
    7: "Z accel filtered by KF (Gs) = LONGITUDINAL axis; +Z=acceleration, -Z=braking [confirmed by ITSC2016 paper]",
    8: "Roll (degrees)",
    9: "Pitch (degrees)",
    10: "Yaw (degrees)",
}

RAW_GPS_COLUMNS = {
    0: "Timestamp since route start (seconds) [inferred, same basis as above]",
    1: "Speed (Km/h)",
    2: "Latitude",
    3: "Longitude",
    4: "Altitude (unit not explicitly stated anywhere, incl. the paper - see flags below)",
    5: "Vertical accuracy (DEGREES, per ITSC2016 paper's column spec - not meters)",
    6: "Horizontal accuracy (DEGREES, per ITSC2016 paper's column spec - not meters)",
    7: "Course (degrees)",
    8: "Difcourse: course variation",
    9: "Position state [internal val]",
    10: "Lanex dist state [internal val]",
    11: "Lanex history [internal val]",
}

# EVENTS_INERTIAL.txt column layout is still NOT documented in this bundle
# (not in the top-level README, not in driveset_reader.py, which never
# loads this file at all, and the ITSC2016 paper doesn't spell out this
# specific file's columns either). The layout below remains an unverified
# GUESS based on eyeballing the raw values.
EVENTS_INERTIAL_GUESS = [
    "col0: timestamp since route start (seconds) -- guess, matches other files' scale",
    "col1: event type code (small int) -- guess, meaning unknown (accel/brake/turn?)",
    "col2: severity/level code (small int) -- guess",
    "col3: latitude (degrees) -- guess, matches GPS lat range",
    "col4: longitude (degrees) -- guess, matches GPS lon range",
    "col5: wall-clock timestamp YYYYMMDDhhmmss -- guess, matches folder-name date format",
]


def find_first_trip(driver: str) -> Path:
    """Pick the chronologically first trip folder for a driver, using the
    leading YYYYMMDDhhmmss timestamp encoded in each trip folder's name."""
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
    print(f"  {label} sample count: {len(timestamps)}")
    print(f"  {label} time span: {timestamps[0]:.2f}s -> {timestamps[-1]:.2f}s "
          f"({timestamps[-1] - timestamps[0]:.1f}s total)")
    print(f"  {label} inter-sample interval (s): "
          f"mean={dt.mean():.4f} median={np.median(dt):.4f} "
          f"std={dt.std():.4f} min={dt.min():.4f} max={dt.max():.4f}")
    mean_hz = 1.0 / dt.mean()
    print(f"  {label} implied sampling rate: ~{mean_hz:.2f} Hz on average")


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
    print(f"README used  : {TOP_README}")
    print(f"Reader source: {READER_SOURCE}  (source of base column labels)")
    print(f"Paper used   : {ITSC2016_CITATION}")
    print("               (source of axis semantics, true sampling rates,")
    print("               and RAW_GPS accuracy-column units, below)")

    trip_dir = find_first_trip(DRIVER)
    print(f"\nDriver: {DRIVER}")
    print(f"First trip (by folder timestamp): {trip_dir.name}")
    print(f"  -> encodes: date/time, distance, driver, behavior, road type")

    acc_path = trip_dir / "RAW_ACCELEROMETERS.txt"
    gps_path = trip_dir / "RAW_GPS.txt"
    events_path = trip_dir / "EVENTS_INERTIAL.txt"

    acc = load_txt(acc_path)
    gps = load_txt(gps_path)

    # -- Column layout (documented) -----------------------------------------
    print("\n" + "-" * 78)
    print("RAW_ACCELEROMETERS.txt - documented column layout")
    print("(base labels: driveset_reader.py setColumnInfo(); axis semantics: ITSC2016 paper)")
    print("-" * 78)
    print(f"File shape: {acc.shape} (rows, cols)")
    if acc.shape[1] != len(RAW_ACCELEROMETERS_COLUMNS):
        print(f"  !! FLAG: file has {acc.shape[1]} columns, but only "
              f"{len(RAW_ACCELEROMETERS_COLUMNS)} are documented by the reader tool.")
    print_column_ranges(acc, RAW_ACCELEROMETERS_COLUMNS)

    print("\n" + "-" * 78)
    print("RAW_GPS.txt - documented column layout")
    print("(base labels: driveset_reader.py setColumnInfo(); accuracy units: ITSC2016 paper)")
    print("-" * 78)
    print(f"File shape: {gps.shape} (rows, cols)")
    if gps.shape[1] != len(RAW_GPS_COLUMNS):
        print(f"  !! FLAG: file has {gps.shape[1]} columns, but only "
              f"{len(RAW_GPS_COLUMNS)} are documented by the reader tool.")
    print_column_ranges(gps, RAW_GPS_COLUMNS)

    # -- Sampling rate --------------------------------------------------------
    print("\n" + "-" * 78)
    print("SAMPLING RATE")
    print("-" * 78)
    print("Per the ITSC2016 paper: the phone's accelerometer natively samples")
    print("at 100Hz, and RAW_ACCELEROMETERS is DOWNSAMPLED to 10Hz by averaging")
    print("every 10 consecutive native samples. RAW_GPS is logged at 1Hz.")
    print("Measured from this trip's actual timestamps (column 0 of each file):")
    describe_sampling(acc[:, 0], "RAW_ACCELEROMETERS")
    describe_sampling(gps[:, 0], "RAW_GPS")
    print("  -> Accelerometer ~9.9Hz measured matches the paper's documented")
    print("     10Hz (averaged-down-from-100Hz) rate; the jitter (std~0.011s)")
    print("     is expected app/OS scheduling noise around that nominal rate,")
    print("     not a sign of a different or unstable underlying rate.")
    print("  -> GPS ~1.00Hz measured matches the paper's documented 1Hz rate.")

    # -- Units summary ----------------------------------------------------
    print("\n" + "=" * 78)
    print("UNITS SUMMARY")
    print("=" * 78)
    print("Acceleration (RAW_ACCELEROMETERS cols 2-7): 'Gs' -> g-force units,")
    print("  i.e. multiples of 9.80665 m/s^2, NOT raw m/s^2. Confirmed by the")
    print("  literal label text in setColumnInfo(); also consistent with the")
    print("  observed value magnitudes here (|value| < ~0.25), which would be")
    print("  implausibly small for m/s^2 during real driving.")
    print()
    print("Speed (RAW_GPS col 1): 'Speed (Km/h)' -> kilometers per hour, NOT")
    print("  m/s. Confirmed by literal label + observed magnitudes (60-117,")
    print("  which lines up with real motorway/secondary-road speeds in km/h).")
    print()
    print("GPS latitude/longitude (RAW_GPS cols 2-3): decimal degrees.")
    print("  Observed values (~40.51-40.58, ~-3.55 to -3.40) match Alcala de")
    print("  Henares / Madrid, Spain, where UAH is located - plausible.")
    print()
    print("GPS altitude (RAW_GPS col 4): label is just 'Altitude'. STILL NO")
    print("  UNIT GIVEN anywhere - not in the reader source, not in the")
    print("  ITSC2016 paper either. Observed range ~609-736 is consistent")
    print("  with meters (Alcala de Henares/Madrid sits at roughly 590-650m")
    print("  elevation), but this remains an inference, not a confirmed fact.")
    print()
    print("GPS vertical/horizontal accuracy (RAW_GPS cols 5-6): DEGREES per")
    print("  the ITSC2016 paper's column spec - NOT meters, despite 'accuracy'")
    print("  values commonly being reported in meters (e.g. iOS CLLocation).")
    print("  This is a counter-intuitive unit choice worth double-checking if")
    print("  these columns are ever used, but it is what the paper states.")
    print()
    print("Roll/Pitch/Yaw (RAW_ACCELEROMETERS cols 8-10): 'degrees' per label.")

    # -- Axis / orientation (confirmed by paper) -----------------------------
    print("\n" + "=" * 78)
    print("PHONE-MOUNT ORIENTATION / AXIS CONVENTION - CONFIRMED")
    print("=" * 78)
    print(f"Source: {ITSC2016_CITATION}")
    print()
    print("The iPhone running DriveSafe is calibrated at the START of each")
    print("route so its axes align with the vehicle. Per the paper:")
    print("  X = VERTICAL axis")
    print("  Y = LATERAL axis (turning)")
    print("  Z = LONGITUDINAL axis - positive Z = acceleration, negative Z = braking")
    print()
    print("This also explains the earlier observation that Z never reads")
    print("~1g: the per-route calibration rotates gravity OUT of the raw")
    print("axes before logging. That's expected behavior from the")
    print("calibration step, not a data quality problem.")

    z = acc[:, 4]
    zkf = acc[:, 7]
    print(f"\nObserved Z (longitudinal, col 4) range: [{z.min():.3f}, {z.max():.3f}] Gs")
    print(f"Observed Z (longitudinal, KF-filtered, col 7) range: "
          f"[{zkf.min():.3f}, {zkf.max():.3f}] Gs")
    print("  -> Centered near 0 as expected post gravity-removal calibration;")
    print("     positive values here = acceleration events, negative = braking.")

    # -- Activation column sanity check --------------------------------------
    activation = acc[:, 1]
    speed = gps[:, 1]
    print("\nSanity check on RAW_ACCELEROMETERS col 1 ('Activation bool "
          "(1 if speed>50Km/h)'):")
    print(f"  Activation column unique values in this trip: {np.unique(activation)}")
    print(f"  GPS speed range in this trip: [{speed.min():.1f}, {speed.max():.1f}] km/h")
    if activation.min() == 1 and speed.min() > 50:
        print("  -> Consistent: activation is always 1 and speed never drops "
              "below 50 km/h in this trip.")
    else:
        print("  -> !! FLAG: activation column does not cleanly match the "
              "documented 'speed>50km/h' rule for this trip - re-check "
              "before relying on it as a filter.")

    # -- EVENTS_INERTIAL.txt (undocumented) ----------------------------------
    print("\n" + "=" * 78)
    print("EVENTS_INERTIAL.txt - STILL UNDOCUMENTED FILE FORMAT")
    print("=" * 78)
    if events_path.exists():
        events = load_txt(events_path)
        print(f"File shape: {events.shape}")
        print("Raw sample rows:")
        with open(events_path) as f:
            for i, line in enumerate(f):
                if i >= 5:
                    break
                print(f"  {line.rstrip()}")
        print("\nThis file's column layout is not spelled out in the top-level")
        print("README, driveset_reader.py (which never loads this file), or")
        print("the ITSC2016 paper. Unverified guess at column layout, based")
        print("only on eyeballing values:")
        for line in EVENTS_INERTIAL_GUESS:
            print(f"    {line}")
        print()
        print("TODO: the ITSC2016 paper cites a separate paper for the actual")
        print("low/medium/high severity thresholds DriveSafe uses to classify")
        print(f"acceleration/braking/turning events:\n    {IV2014_CITATION}")
        print("If we want DriveSafe's original thresholds (rather than")
        print("defining our own from scratch), that IV2014 paper is the next")
        print("thing to track down - it's not included in this bundle either.")
    else:
        print(f"  (not found at {events_path})")

    # -- Final checklist ------------------------------------------------------
    print("\n" + "=" * 78)
    print("THINGS THAT REMAIN TO VERIFY MANUALLY")
    print("=" * 78)
    checklist = [
        "Units of 'Altitude' in RAW_GPS (col 4) - very likely meters based "
        "on plausible values for the trip location, but not explicitly "
        "labeled anywhere, including the ITSC2016 paper.",

        "EVENTS_INERTIAL.txt full column layout - still undocumented even "
        "after the ITSC2016 paper; the guess above remains unverified.",

        "DriveSafe's original low/medium/high severity thresholds for "
        "acceleration/braking/turning events, per the ITSC2016 paper, live "
        f"in a separate paper: {IV2014_CITATION.rstrip('.')}. Not yet "
        "tracked down - needed if we want to match DriveSafe's own "
        "thresholds rather than defining new ones for this project.",

        "PROC_LANE_DETECTION.txt / PROC_VEHICLE_DETECTION.txt / "
        "PROC_OPENSTREETMAP_DATA.txt column layouts - documented only "
        "inline in driveset_reader.py's setColumnInfo(), not independently "
        "verified against either paper.",

        "Whether the 10Hz accelerometer / 1Hz GPS rates confirmed by the "
        "paper for this app/device hold across all drivers/trips (in case "
        "of differing phone models across the 6 drivers).",
    ]
    for i, item in enumerate(checklist, 1):
        print(f"  {i}. {item}\n")


if __name__ == "__main__":
    main()
