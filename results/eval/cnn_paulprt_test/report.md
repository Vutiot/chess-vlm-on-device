# paulprt test: outputs/cnn_baseline_20261202-091832/paulprt_test_preds.jsonl

| Metric | Value | 95 % CI |
|---|---|---|
| n | 500 | |
| Exact | 1.40 % (7) | 0.68 % to 2.86 % (Wilson) |
| Squares (0 if invalid) | 68.03 % | 65.77 % to 70.09 % (bootstrap over images) |
| Valid FEN | 100.00 % (500) | |
| Occupied squares, precision | 37.55 % | |
| Occupied squares, recall | 35.34 % | |
| Abstention, coverage | 25.40 % | |
| Abstention, precision of accepted answers | 5.51 % | |

Occupied squares: a wrong piece counts against both. An unreadable board has no prediction, so it lowers recall only.

## Confusion matrix (500 valid boards)

Rows: target. Columns: prediction. `.` is an empty square.

| | `.` | `P` | `N` | `B` | `R` | `Q` | `K` | `p` | `n` | `b` | `r` | `q` | `k` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `.` | 17844 | 814 | 182 | 110 | 431 | 96 | 147 | 536 | 186 | 85 | 223 | 63 | 180 |
| `P` | 728 | 1159 | 97 | 6 | 36 | 3 | 64 | 374 | 83 | 16 | 167 | 11 | 21 |
| `N` | 183 | 7 | 270 | 0 | 2 | 5 | 1 | 17 | 102 | 3 | 2 | 2 | 1 |
| `B` | 239 | 12 | 7 | 104 | 10 | 1 | 109 | 23 | 3 | 6 | 15 | 0 | 75 |
| `R` | 514 | 65 | 0 | 0 | 140 | 0 | 8 | 7 | 2 | 0 | 13 | 2 | 16 |
| `Q` | 75 | 3 | 2 | 1 | 51 | 125 | 2 | 4 | 3 | 2 | 8 | 2 | 78 |
| `K` | 171 | 5 | 0 | 0 | 10 | 0 | 219 | 3 | 4 | 0 | 11 | 45 | 32 |
| `p` | 791 | 609 | 18 | 26 | 65 | 13 | 13 | 955 | 42 | 5 | 197 | 3 | 17 |
| `n` | 159 | 25 | 97 | 1 | 10 | 2 | 2 | 7 | 262 | 0 | 1 | 1 | 0 |
| `b` | 193 | 31 | 35 | 49 | 24 | 4 | 27 | 20 | 58 | 150 | 6 | 0 | 13 |
| `r` | 414 | 23 | 5 | 2 | 78 | 4 | 9 | 3 | 0 | 0 | 171 | 0 | 43 |
| `q` | 73 | 14 | 3 | 0 | 6 | 2 | 73 | 2 | 2 | 0 | 0 | 157 | 1 |
| `k` | 166 | 5 | 5 | 1 | 7 | 76 | 1 | 18 | 0 | 0 | 9 | 0 | 212 |
