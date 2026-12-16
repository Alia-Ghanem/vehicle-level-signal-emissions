# Deviations from protocol_xai_v1.md (written before any permutation p-value was seen)
1. Permutation test of the random forest uses 200 target permutations instead of 1,000 (runtime of 16 folds x 500 trees). The smallest attainable p is therefore 0.005; a result is called significant only at p < 0.05, so the decision rule is unchanged.
2. The Spearman table includes the four city dummies as features (city enters as one-hot variables in every model).
