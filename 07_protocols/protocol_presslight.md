# Protocol: PressLight-style learned baseline (Paper 4 revision, written before any training run)
Written 2026-12-16 16:58:54 UTC.
Reason: reviewer 2 (comment 3) asked for a comparison with a stronger learned controller from the literature (PressLight / MPLight / CoLight).
CoLight and MPLight coordinate several intersections; the data are isolated intersections, so the single-intersection member of that
family, PressLight (Wei et al., KDD 2019), is implemented.
Agent: state, reward and learner as in rev/rl/presslight_dqn.py (state per arm: incoming vehicles in three segments, outgoing vehicles,
current-green flag; plus elapsed and minimum green; reward minus absolute intersection pressure / 20; Double DQN, MLP 64-64, Huber, Adam).
Decision points, constraints and simulation: identical to Max-Pressure, SAMP and PPO of the paper (keep or end every 5 s after the
pedestrian minimum green, green <= 60 s, yellow 3 s); same rerun pipeline as the ten-seed reruns (SUMO 1.28.0).
Training: 16 calibration recordings only, random recording and random SUMO seed >= 100 per episode; budget fixed in advance at
300,000 decisions (as PPO); epsilon 1.0 -> 0.05 linearly over the first 150,000 decisions; gamma 0.9; replay 100,000; batch 64;
learning rate 1e-3; one update per collected decision after 5,000 decisions; target network copied every 1,000 updates;
4 episodes collected in parallel per round with the current weights; network seed 0. Checkpoints every 25,000 decisions.
Selection (rule of PPO and SAMP): on the calibration recordings, seed 0, greedy policy: among checkpoints with mean paired delay
difference vs actuated <= 0, the lowest mean paired CO2 difference vs actuated; if none qualifies, the lowest CO2.
Held-out: the selected checkpoint, greedy, 39 held-out recordings, seeds 0, 1, 2, run once and reported whatever the result,
paired with actuated control of the same pipeline and seeds; decomposition G, C, net and rho as for the other controllers.
