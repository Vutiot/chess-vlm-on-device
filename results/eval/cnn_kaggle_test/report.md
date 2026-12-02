# Kaggle test: outputs/cnn_baseline_20261202-091832/kaggle_test_preds.jsonl

| Metric | Value | 95 % CI |
|---|---|---|
| n | 1000 | |
| Exact | 100.00 % (1000) | 99.62 % to 100.00 % (Wilson) |
| Squares (0 if invalid) | 100.00 % | 100.00 % to 100.00 % (bootstrap over images) |
| Valid FEN | 100.00 % (1000) | |
| Occupied squares, precision | 100.00 % | |
| Occupied squares, recall | 100.00 % | |
| Abstention, coverage | 100.00 % | |
| Abstention, precision of accepted answers | 100.00 % | |

Occupied squares: a wrong piece counts against both. An unreadable board has no prediction, so it lowers recall only.

## Confusion matrix (1000 valid boards)

Rows: target. Columns: prediction. `.` is an empty square.

| | `.` | `P` | `N` | `B` | `R` | `Q` | `K` | `p` | `n` | `b` | `r` | `q` | `k` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `.` | 53479 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `P` | 0 | 921 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `N` | 0 | 0 | 1059 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `B` | 0 | 0 | 0 | 1231 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `R` | 0 | 0 | 0 | 0 | 909 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `Q` | 0 | 0 | 0 | 0 | 0 | 429 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `K` | 0 | 0 | 0 | 0 | 0 | 0 | 1000 | 0 | 0 | 0 | 0 | 0 | 0 |
| `p` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 898 | 0 | 0 | 0 | 0 | 0 |
| `n` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 839 | 0 | 0 | 0 | 0 |
| `b` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 907 | 0 | 0 | 0 |
| `r` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 900 | 0 | 0 |
| `q` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 428 | 0 |
| `k` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1000 |
