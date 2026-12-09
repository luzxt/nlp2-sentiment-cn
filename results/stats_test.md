# Paired significance tests: TF-IDF baseline vs neural models

All predictions come from the same 6254-row split_test.csv, in file order.
McNemar: two-sided exact binomial test on the discordant pairs (p = 0.5); no chi-square approximation.
Bootstrap: 2000 paired resamples of the test rows, numpy default_rng(seed=42), percentile 95% CI.

| comparison | acc base | acc model | F1 base | F1 model | delta F1 | b | c | discordant | McNemar p | boot delta mean | 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline vs bilstm_s42 | 0.9360 | 0.9346 | 0.9360 | 0.9346 | -0.0014 | 136 | 127 | 263 | 0.621884 | -0.0015 | [-0.0069, +0.0038] |
| baseline vs cnn_w2v_s42 | 0.9360 | 0.9332 | 0.9360 | 0.9332 | -0.0029 | 144 | 126 | 270 | 0.300852 | -0.0029 | [-0.0082, +0.0022] |

b = baseline right and model wrong; c = baseline wrong and model right.
