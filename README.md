# Driver-Safety-Coach

## Data verification

Before hardcoding any g-force / speed thresholds, the raw UAH-DriveSet
sensor format was verified against the dataset's own source rather than
assumed. See [`src/verify_sensor_data.py`](src/verify_sensor_data.py) and
the citation chain inside it:

- E. Romera, L.M. Bergasa, R. Arroyo, "Need Data for Driver Behaviour
  Analysis? Presenting the Public UAH-DriveSet", ITSC 2016 - axis
  semantics, sampling rates, RAW_GPS accuracy-column units.
- L.M. Bergasa et al., "DriveSafe: an App for Alerting Inattentive Drivers
  and Scoring Driving Behaviors", IV 2014 - Layer 1's acceleration/
  braking/turning severity thresholds.

## Layer 1: rule-based event flagging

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
turning counts (`Ltur`/`Mtur`/`Htur`) - it is not derived from either
paper. Effect: acceleration and braking counts match DriveSafe's own
counts exactly on D1 trip 1 (0/0/0/0/0/0), and turning's medium/high
counts converge close to DriveSafe's (both ~0) with this smoothing.

**Known open limitation:** turning's **low**-severity count does not
converge with smoothing alone - it stays roughly two orders of magnitude
above DriveSafe's reported count regardless of window size (tested 1
through 21 samples), because most "low" runs are 1-3 accelerometer
samples long (0.1-0.3s), consistent with the signal dithering across the
0.1g threshold boundary rather than sustained real turns. A follow-up fix
(a fixed minimum-event-duration debounce on top of the smoothing) was
tried and could hit an exact match on D1 trip 1 (~4.0s cutoff), but that
cutoff did **not** generalize to D1's other 6 trips - it missed badly on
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
