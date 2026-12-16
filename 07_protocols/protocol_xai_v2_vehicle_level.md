# Protocol v2: who gains and who pays? Vehicle-level explanation of the controller effect

Written before any vehicle-level result was computed. The recording-level analysis (protocol v1) was run first and is reported as it is: no pre-deployment property of a recording predicts its gain (leave-one-day-out R2 0.02 to 0.04, permutation p 0.09 to 0.17). v2 moves from recordings to vehicles, because the effect of the controller is a redistribution between vehicles and approaches that the recording mean hides.

## Data (no new simulation)
Held-out recordings (n = 39), controller tests T1-T4 x evaluation seeds 0-2 (12 cells), the saved per-vehicle outputs of Paper 1. Vehicles are paired by recording and vehicle id with the actuated run of the same seed (same demand, same departure times). Pair difference of a vehicle: dCO2 (g), dDelay (SUMO time loss, s), dStopped (stopped time, s). All vehicles are used; no vehicle is excluded.

## Analyses (fixed)
1. Decomposition of the net CO2 effect: sum over vehicles of dCO2 by the baseline status of the vehicle (would stop under actuated control: yes/no). Baseline status is taken from the actuated runs of the OTHER two seeds (leave-seed-out), so that the status is independent of the pair noise (regression to the mean). Report total gain among baseline stoppers, total cost among non-stoppers, net, and each as share of baseline CO2; 95% bootstrap CI over recordings (5,000 draws).
2. Approach-level transfer: per recording, cell-averaged mean dCO2 per vehicle for each approach with at least 30 vehicles; the share of recordings with at least one approach that has a higher CO2 per vehicle and at least one with lower; the median spread between the most gaining and the most losing approach.
3. Predictability: gradient boosting (LightGBM, 300 trees, 15 leaves, learning rate 0.05, min child 200; fixed, not tuned) predicting dCO2 of a vehicle in a cell from pre-deployment features only: baseline stop probability, mean baseline stopped time, mean baseline time loss, mean baseline speed (all from the other two seeds), vehicle class, departure time as share of recording length, approach, share of the recording's vehicles on the approach, cycle length, vehicles per hour, city. Leave-one-day-out cross-validation (16 days); metric R2 against the training mean, and the share of the net effect captured when vehicles are sorted by predicted dCO2 (top-decile lift).
4. Explanation: TreeSHAP of the final model on a random sample of 20,000 vehicle-cells; mean |SHAP| ranking; for the top 3 features the dependence is summarised in bins. Stability: ranking in each of the 4 tests separately.
5. Mechanism check (secondary): whether a hold of the controller was active (an override whose hold window overlaps the vehicle's presence) and the vehicle's dCO2.

## Reporting rules
Everything is reported whatever it shows. Associations, not causal effects; 4 cities, 39 recordings, SUMO simulation. A feature is called important only if it is in the top 3 of mean |SHAP| in each of the four tests.
