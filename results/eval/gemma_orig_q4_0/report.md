# Kaggle val: outputs/gemma4-e2b-fen_20261120-1447/gguf/gemma4-e2b-fen-q4_0.gguf

| Metric | Value | 95 % CI |
|---|---|---|
| n | 50 | |
| Exact | 62.00 % (31) | 48.15 % to 74.14 % (Wilson) |
| Squares (0 if invalid) | 84.28 % | 73.94 % to 92.88 % (bootstrap over images) |
| Valid FEN | 86.00 % (43) | |
| Occupied squares, precision | 92.87 % | |
| Occupied squares, recall | 79.47 % | |
| Abstention, coverage | 86.00 % | |
| Abstention, precision of accepted answers | 72.09 % | |

Occupied squares: a wrong piece counts against both. An unreadable board has no prediction, so it lowers recall only.

## Confusion matrix (43 valid boards)

Rows: target. Columns: prediction. `.` is an empty square.

| | `.` | `P` | `N` | `B` | `R` | `Q` | `K` | `p` | `n` | `b` | `r` | `q` | `k` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `.` | 2306 | 1 | 4 | 4 | 0 | 2 | 3 | 1 | 4 | 4 | 0 | 0 | 3 |
| `P` | 1 | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `N` | 4 | 0 | 31 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| `B` | 2 | 0 | 1 | 43 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| `R` | 1 | 0 | 0 | 0 | 29 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `Q` | 2 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `K` | 3 | 0 | 0 | 0 | 0 | 0 | 40 | 0 | 0 | 0 | 0 | 0 | 0 |
| `p` | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 33 | 0 | 0 | 0 | 0 | 0 |
| `n` | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 34 | 0 | 0 | 0 | 0 |
| `b` | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 35 | 0 | 0 | 0 |
| `r` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 43 | 0 | 0 |
| `q` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 15 | 0 |
| `k` | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
