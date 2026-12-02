# Kaggle val: outputs/smolvlm-256m-fen_20261109-0943/gguf/smolvlm-fen-q8_0.gguf

| Metric | Value | 95 % CI |
|---|---|---|
| n | 50 | |
| Exact | 94.00 % (47) | 83.78 % to 97.94 % (Wilson) |
| Squares (0 if invalid) | 94.00 % | 86.00 % to 100.00 % (bootstrap over images) |
| Valid FEN | 94.00 % (47) | |
| Occupied squares, precision | 100.00 % | |
| Occupied squares, recall | 93.09 % | |
| Abstention, coverage | 94.00 % | |
| Abstention, precision of accepted answers | 100.00 % | |

Occupied squares: a wrong piece counts against both. An unreadable board has no prediction, so it lowers recall only.

## Confusion matrix (47 valid boards)

Rows: target. Columns: prediction. `.` is an empty square.

| | `.` | `P` | `N` | `B` | `R` | `Q` | `K` | `p` | `n` | `b` | `r` | `q` | `k` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `.` | 2550 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `P` | 0 | 39 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `N` | 0 | 0 | 43 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `B` | 0 | 0 | 0 | 51 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `R` | 0 | 0 | 0 | 0 | 34 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `Q` | 0 | 0 | 0 | 0 | 0 | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `K` | 0 | 0 | 0 | 0 | 0 | 0 | 47 | 0 | 0 | 0 | 0 | 0 | 0 |
| `p` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36 | 0 | 0 | 0 | 0 | 0 |
| `n` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 39 | 0 | 0 | 0 | 0 |
| `b` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 39 | 0 | 0 | 0 |
| `r` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 47 | 0 | 0 |
| `q` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 17 | 0 |
| `k` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 47 |
