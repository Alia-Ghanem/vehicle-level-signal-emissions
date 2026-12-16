# Protocol v3: matched random-hold null controller and leakage audit (Paper 4)

Written before any null-controller result existed. The check that the null loop reproduces actuated control exactly (q = 0) passed before this text was written (max |dCO2| 6e-8 g, max |dTimeLoss| 0 s on one recording).

## A. Null controller (new simulation)
Same recordings (39 held-out), tests T1-T4 and evaluation seeds 0-2 as the real controller (12 cells x 39 recordings), same SUMO closed loop, same actuated base policy, same decision moments (green onsets, 120 s <= t <= T). The twin is not consulted. At each green onset of phase g the null applies a hold with probability q, where q is the share of green onsets of phase g at which the real controller overrode in the same recording, test and seed; the hold length is drawn uniformly from the holds the real controller chose in that cell and phase. So the number, the length distribution and the phase mix of the holds match the real controller; only the timing is random. Two independent draws (0 and 1) per cell. Nothing else is tuned.

Questions, fixed before the run:
1. Net effect: is the net CO2 change of the real controller (per-vehicle sums, share of total baseline CO2, 95% bootstrap CI over the 16 recording days) different from the null's? Primary quantity: real minus null, per recording-day, bootstrap over days.
2. Does the stopper/non-stopper split (leave-seed-out baseline status, same definition as before) appear under random holds? Report stoppers, non-stoppers, net, for the null and the difference real minus null.
3. Delay, stopped time and approach-level shares for the null in the same format.
Rule: the result is reported whatever it shows. Holds are not assumed to cost or save emissions in themselves; the null says how much of the effect is due to holding at all and how much to choosing when to hold.

## B. Leakage audit of the XAI analysis (no new simulation)
L1. Recompute the leave-seed-out baseline features of each vehicle-cell independently and assert equality with the stored values; assert that no baseline feature uses the run of the cell's own seed or any controller run.
L2. Assert that no feature is computed from controller-run outcomes (CO2, delay, stops, hold flags); list the final feature set and its availability (before the vehicle arrives / known only after the recording).
L3. Check identity overlap: no vehicle id or recording appears in two recording days; the 12 cells of one vehicle are always in the same cross-validation fold (day-grouped folds).
L4. Target permutation: shuffle dCO2 within each day (200 permutations of the whole pipeline is not needed; 20 are enough for the R2 distribution); out-of-fold R2 must centre on <= 0.
L5. Feature-family ablation: (a) drop whole-recording descriptors that are not known when a vehicle arrives (arm share, vehicles per hour, cycle length); (b) drop all baseline-behaviour features; (c) only site descriptors. Report out-of-fold R2 and decile lift for each.
L6. Alternative split: leave-one-city-out and leave-one-test-out, to show the results do not depend on the day-grouped split.
L7. The mechanism flag (hold active) is post-treatment and is not a model feature (assert).
Reported as they come out.
