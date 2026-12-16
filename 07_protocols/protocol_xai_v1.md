# Protocol: when does the twin-in-the-loop controller help? (explainability study)

Written before any model is fitted on the outcome data. Data: the saved per-vehicle outputs of the frozen robust controller of Paper 1 (06C_v3f, tests T1-T4, seeds 0-2) and the actuated reference on the 39 held-out recordings. No new simulation is run.

## Question
Which properties of a recording that are known BEFORE the controller is deployed explain whether it lowers CO2, NOx and delay relative to actuated control, and can the outcome be predicted at all?

## Unit and outcomes
Unit = recording (n = 39); 16 recording days are the grouping unit for cross-validation (a day is the recording id without its last token), so no day is in training and test together.
Outcome per recording and cell (test T1-T4, seed 0-2, 12 cells) = percentage change versus actuated on the same decision blocks (the definition of 06C_v3f kpis()): dCO2, dNOx, dDelay. Primary target = mean over the 12 cells; secondary = each test separately.

## Features
A. Pre-deployment (primary): city; recording duration; signal cycle length; vehicles per hour; actuated mean time loss; actuated stopped-time share; actuated mean speed; share of trucks and buses; mean trip length; variability of the 60-s arrival counts (coefficient of variation); platooning (index of dispersion of the 10-s arrival counts).
B. Controller behaviour (secondary, post-deployment, never mixed with A): share of green onsets overridden; mean visible upstream vehicles; mean predicted CO2 gain at overrides; mean hold length.

## Analysis (fixed)
1. Spearman correlation of each A-feature with each target, Holm over all feature-target pairs.
2. Predictability: leave-one-day-out cross-validation of (a) ridge (standardised), (b) random forest (500 trees, min leaf 3), (c) gradient boosting (200 trees, depth 2, learning rate 0.05); hyper-parameters fixed here, not tuned. Metric R2 against the training-mean predictor; 1,000 target permutations for p. The primary model is the random forest; the others are reported as checks.
3. Explanation only if the primary R2 > 0 with permutation p < 0.05: TreeSHAP of the random forest fitted on all recordings, with 200 bootstrap refits (over recordings) for the stability of the feature ranking; agreement of the SHAP ranking across T1-T4 (Spearman).
4. Rule: a depth-2 decision tree for "CO2 gain" (dCO2 < 0) and for "delay does not rise by more than 10%", with leave-one-day-out accuracy against the majority class.
5. Feature set B is analysed separately as a mechanism check.

## Reporting rules
Every result is reported whatever it shows. If R2 is not above 0, the paper states that the outcome is not predictable from these features. Associations are not causal; n = 39 recordings in 4 cities; simulation only (SUMO). A feature is called important only if it is in the top 3 of the SHAP ranking in at least 80% of bootstrap refits.
