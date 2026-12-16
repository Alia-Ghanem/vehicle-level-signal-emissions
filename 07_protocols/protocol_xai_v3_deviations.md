# Deviations from protocol v3 (written before any null-controller result was analysed)
1. Null draws: the protocol fixed two draws. The simulations took about 2.5 minutes per draw, so four independent draws (0 to 3) are run to reduce the Monte Carlo noise of the null. This was decided before the null results were opened.
2. L6: leave-one-test-out is not run. The same vehicles appear in all four tests, so that split would itself leak vehicle identity across training and test; the day-grouped split (all cells of a recording day in the same fold) is the strict version. Leave-one-city-out is run in its place and in addition.
3. L4: 10 permutations of the target (not 20), each through the full day-grouped cross-validation.
