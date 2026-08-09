# Driver Safety Coach

A driver safety scorer built on phone sensor data, designed around one idea: don't penalize a driver for a hard route. Every threshold here comes from a published paper and gets checked against real driving data before being trusted.

## The idea

A phone's accelerometer and GPS already carry what you need to judge driving behavior. The hard part is scoring it fairly. Someone taking a highway cloverleaf at a safe speed shouldn't get flagged the same way as someone weaving through traffic.

This is built on the [UAH-DriveSet](data/raw/UAH-DRIVESET-v1), 500 minutes of real driving from 6 drivers labeled normal, drowsy, or aggressive. Layer 1 is the only piece built so far: it flags harsh acceleration, braking, and turning using the thresholds from the original [DriveSafe research](http://www.robesafe.uah.es/personal/roberto.arroyo/docs/Bergasa14iv.pdf) (Bergasa et al., IV 2014), not invented numbers, and only applies them above 50 km/h. Turning gets a curvature correction so a road that just happens to curve doesn't read as aggressive driving. Behavior classification and coaching feedback, Layers 2 and 3, haven't been built yet.

The dataset itself was collected with an iPhone mounted on the windshield, no dedicated hardware. That's the actual premise behind DriveSafe: professional driver-monitoring equipment costs real money, but a phone's sensors can approximate the same signals for free. It's also why this project ran into GPS noise problems with turning detection, covered below. That's a real cost of using phone sensors, not a flaw in this pipeline.

## Use cases

Fleet management is the most direct one: score drivers across a fleet without punishing whoever got assigned the city route instead of the highway. Usage-based insurance is another angle. Insurers could price risk off data from a phone a driver already owns instead of shipping out a hardware black box. Driver coaching programs could use the behavior classification to give specific feedback instead of a bare number, which is the point of the (also unbuilt) Layer 3 coaching component. And a driver could just run this on their own trips out of curiosity, to see how their braking or lane control looks over time.

## What's actually working

Sensor units, axis orientation, and sampling rate were all verified against source instead of assumed, in `src/verify_sensor_data.py`, checked against the [ITSC2016 paper](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera16itsc.pdf) that documents this dataset (Romera, Bergasa, Arroyo).

Acceleration and braking detection works: run against D1's first trip, the thresholds produce an exact match with DriveSafe's own reported event counts. Both sides come out at zero events for every severity level, since that trip has none.

Turning is messier. The correction described above comes from IV2014's own formula: subtract the road's own centripetal acceleration from lateral acceleration. Applied literally, it overcounted turning events by roughly 60x. GPS course readings are noisy at 1Hz, and that noise gets amplified once you divide by a ~1-second interval and multiply by highway speed. Smoothing the angular rate over a 3-sample window fixes medium and high severity turning. Both come out close to zero, matching DriveSafe closely. That window size was chosen by testing against DriveSafe's own counts, not derived from either paper.

Low-severity turning never converges, no matter the window size tried. Most of those flagged "events" turn out to be single-sample noise dithering around the threshold rather than real turns. A minimum-duration cutoff got an exact match on one trip, but failed badly on the other six, so it was dropped instead of kept for a number that didn't generalize. Treat low-severity turning counts as roughly indicative, not exact.

## Known limitations and next steps

Turning's low-severity count is the main one: usable as a directional signal today, but getting it to match DriveSafe's own counts precisely will take more than smoothing. A couple of raw columns are still open questions rather than confirmed facts - GPS altitude is almost certainly meters going by the values, but neither paper states it outright, and `EVENTS_INERTIAL.txt` and the `PROC_*` files are only documented in the bundled reader tool's source, not cross-checked against a paper. Validation so far also leans on one driver's trips; extending it across all six is the natural next step before leaning on these thresholds more broadly.
