# Driver Safety Coach

Turns raw phone-sensor driving data into a fair, explainable driver safety
score — built so every threshold traces back to a published source and gets
checked against real driving data before it's trusted, instead of guessed.

## The idea

Phones already log everything needed to judge driving behavior:
accelerometer + GPS. The hard part isn't collecting the data, it's scoring
it *fairly* — a driver taking a sharp highway cloverleaf at a safe speed
shouldn't get flagged the same as one swerving through traffic.

This project is built on the [UAH-DriveSet](data/raw/UAH-DRIVESET-v1)
(500 minutes of real driving, 6 drivers, normal/drowsy/aggressive
behavior) and scores it in layers:

- **Layer 1 (built):** rule-based flagging of harsh acceleration,
  braking, and turning, using the actual thresholds from the DriveSafe
  research this dataset came from — not invented numbers — gated so they
  only apply at real driving speeds, and correcting turning so a driver
  isn't penalized just because the road curves.
- **Layers 2+ (not yet built):** behavioral trends, trip-level scoring,
  coaching feedback.

### Why phone sensors, not dashcams or dedicated hardware

The premise behind the original DriveSafe research (per both papers cited
below) is that purpose-built driver-monitoring hardware is expensive, but
a phone already sitting in the car — accelerometer, GPS, camera — can
approximate the same signals at near-zero marginal cost. UAH-DriveSet was
collected exactly that way: an iPhone running the DriveSafe app, mounted
on the windshield, no dedicated automotive sensors involved. That
tradeoff is also the direct explanation for the sensor-noise issues
documented in this project — like the GPS-course-derived turning-detection
problem in [Appendix B](#appendix-b-layer-1-rule-based-event-flagging): a
phone's GPS and accelerometer are simply noisier than purpose-built
automotive sensors. That's a real cost of the phone-based approach the
original research chose, not a flaw introduced by this project's pipeline.

## Use Cases

Fairness-aware driver safety scoring built on data a driver already
generates has a few concrete applications:

- **Fleet management** — monitor driver safety across a fleet using Layer
  1/2 output without penalizing drivers stuck with harder routes (city
  driving vs. highway); Layer 1's curvature-adjusted turning specifically
  exists so a curvy route doesn't read as aggressive driving.
- **Usage-based insurance** — score driving behavior from data collected
  on a phone drivers already own, instead of requiring a separate
  hardware "black box" installed in the vehicle.
- **Driver coaching/training programs** — Layer 2's behavior
  classification (normal/drowsy/aggressive) feeds specific, constructive
  feedback instead of a raw score, which is what Layer 3's AI coaching is
  for: telling a driver *what* to improve, not just *that* something
  needs improving.
- **Personal driving improvement** — an individual driver running this
  voluntarily on their own trips to see how patterns like harsh-braking
  rate or lane weaving trend over time.

## Status

- ✅ **Sensor format verified, not assumed** — units, axis orientation
  (which way is forward/lateral/vertical), and sampling rate all traced
  to source and cross-checked against real values before any threshold
  was written. [`src/verify_sensor_data.py`](src/verify_sensor_data.py) →
  [Appendix A](#appendix-a-sensor-data-verification).
- ✅ **Acceleration & braking detection validated** — thresholds from the
  original DriveSafe paper, exact match against that paper's own app's
  reported event counts on real trip data.
- ⚠️ **Turning detection: mostly validated, one open gap** — medium/high
  severity match; low-severity count is a documented approximation, not
  exact, with the investigation and reasoning kept in the code and in
  [Appendix B](#appendix-b-layer-1-rule-based-event-flagging) rather than
  silently shipped as if it were solved.
  [`src/layer1_rules.py`](src/layer1_rules.py)

## Open items

- Turning "low"-severity count still needs a real fix (see Appendix B) —
  current smoothing-only approach undercounts precision on that one bin.
- Validation so far is one driver's trips; worth re-running across all 6
  drivers before trusting thresholds broadly.
- A few raw columns (GPS altitude units, `EVENTS_INERTIAL.txt` layout,
  the `PROC_*` files) are still flagged as unverified — see Appendix A.

---

## Appendix A: Sensor data verification

Before hardcoding any g-force / speed thresholds, the raw UAH-DriveSet
sensor format was verified against the dataset's own source rather than
assumed. See [`src/verify_sensor_data.py`](src/verify_sensor_data.py) and
the citation chain inside it:

- E. Romera, L.M. Bergasa, R. Arroyo, "Need Data for Driver Behaviour
  Analysis? Presenting the Public UAH-DriveSet", ITSC 2016 — axis
  semantics, sampling rates, RAW_GPS accuracy-column units.
- L.M. Bergasa et al., "DriveSafe: an App for Alerting Inattentive Drivers
  and Scoring Driving Behaviors", IV 2014 — Layer 1's acceleration/
  braking/turning severity thresholds.

Still unverified / flagged in the script's output: GPS altitude's unit
(likely meters, never explicitly stated in either source), the full
column layout of `EVENTS_INERTIAL.txt`, and the `PROC_*` file layouts
(documented only inline in the bundled reader tool, not independently
confirmed against either paper).

## Appendix B: Layer 1 rule-based event flagging

[`src/layer1_rules.py`](src/layer1_rules.py) implements IV2014's
low/medium/high thresholds for acceleration, braking, and turning, gated
to only apply above 50 km/h (per IV2014), with turning using
curvature-adjusted lateral acceleration (`a'y = ay - a_y^c`, per IV2014's
method) so a car following a curving road at steady speed isn't flagged as
turning aggressively just because the road curves.

### Documented deviation from the source papers: turning-signal smoothing

Neither IV2014 nor the ITSC2016 paper specifies any smoothing of the
GPS-course-derived angular rate used to estimate `a_y^c`. Implementing the
bare formula literally (`a_y^c = v * omega` from single consecutive 1Hz
GPS fixes) failed validation badly: turning events came out ~60x over
DriveSafe's own reported counts for D1's first trip, because RAW_GPS
course is only ~0.1 deg resolution at 1Hz, and dividing a small course
change by a ~1s interval then multiplying by highway speed amplifies
ordinary GPS jitter into curvature-estimate noise as large as the real
signal it's meant to cancel out.

**Fix applied:** a 3-sample (~3s) moving average is applied to the
course-derived angular rate before computing `a_y^c`. This window size was
chosen empirically by validating against D1 trip 1's `SEMANTIC_FINAL.txt`
turning counts (`Ltur`/`Mtur`/`Htur`) — it is not derived from either
paper. Effect: acceleration and braking counts match DriveSafe's own
counts exactly on D1 trip 1 (0/0/0/0/0/0), and turning's medium/high
counts converge close to DriveSafe's (both ~0) with this smoothing.

**Known open limitation:** turning's **low**-severity count does not
converge with smoothing alone — it stays roughly two orders of magnitude
above DriveSafe's reported count regardless of window size (tested 1
through 21 samples), because most "low" runs are 1-3 accelerometer
samples long (0.1-0.3s), consistent with the signal dithering across the
0.1g threshold boundary rather than sustained real turns. A follow-up fix
(a fixed minimum-event-duration debounce on top of the smoothing) was
tried and could hit an exact match on D1 trip 1 (~4.0s cutoff), but that
cutoff did **not** generalize to D1's other 6 trips — it missed badly on
all of them, confirming it was overfit to trip 1's specific run-length
distribution rather than a real fix. That debounce approach was abandoned.

**Current status:** Layer 1's acceleration, braking, and turning
medium/high severities are validated against DriveSafe's own numbers.
Turning's **low** severity count should be treated as directionally
useful (more low-severity samples generally means more/sharper turning)
but **not** as an exact reproduction of DriveSafe's own turn-event
counts. Do not hardcode a "low" turning threshold, alert rate, or scoring
weight from this signal without accounting for that gap. Revisit if a
better event-segmentation approach (matching DriveSafe's undocumented
internal debounce/hysteresis logic) is found later.
