# External comparison

- `per_variant_external_wilcoxon.csv`: Wilcoxon signed-rank tests of every model variant against the external methods, one row per variant,
  method and metric.
- `per_variant_external_summary.csv`: the counts and win rates of these tests per variant.

The core tests are the rows with NMI, ARI, ASW or DAV and 12 dataset pairs (`N_pairs` = 12). For `DPMM-Base`, 176 of 407 tests are
significant wins (`Significant_005` = Yes and `Mean_diff` > 0), and 31 of the 44 core tests.
