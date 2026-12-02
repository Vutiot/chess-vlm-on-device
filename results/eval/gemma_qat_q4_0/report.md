# Kaggle val: outputs/gemma4-e2b-qat-fen_20261120-1742/gguf/gemma4-e2b-qat-fen-q4_0.gguf

| Metric | Value | 95 % CI |
|---|---|---|
| n | 50 | |
| Exact | 0.00 % (0) | 0.00 % to 7.13 % (Wilson) |
| Squares (0 if invalid) | 79.06 % | 74.84 % to 82.22 % (bootstrap over images) |
| Valid FEN | 98.00 % (49) | |
| Occupied squares, precision | 22.11 % | |
| Occupied squares, recall | 13.21 % | |
| Abstention, coverage | 18.00 % | |
| Abstention, precision of accepted answers | 0.00 % | |

Occupied squares: a wrong piece counts against both. An unreadable board has no prediction, so it lowers recall only.

## Confusion matrix (49 valid boards)

Rows: target. Columns: prediction. `.` is an empty square.

| | `.` | `P` | `N` | `B` | `R` | `Q` | `K` | `p` | `n` | `b` | `r` | `q` | `k` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `.` | 2465 | 14 | 16 | 15 | 13 | 6 | 16 | 15 | 14 | 17 | 40 | 10 | 18 |
| `P` | 28 | 12 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 |
| `N` | 35 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 2 | 1 | 1 | 0 | 2 |
| `B` | 44 | 0 | 0 | 8 | 1 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |
| `R` | 29 | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 1 | 2 | 0 | 0 |
| `Q` | 17 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| `K` | 39 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 2 | 0 | 2 |
| `p` | 29 | 0 | 0 | 0 | 1 | 1 | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| `n` | 30 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 6 | 0 | 1 | 1 | 0 |
| `b` | 31 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 4 | 0 | 0 | 0 |
| `r` | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 8 | 0 | 0 |
| `q` | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| `k` | 41 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 6 |
