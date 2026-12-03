# Kaggle val: outputs/pixel_bundle/results/phone/20261203-003923_q4_k_m_server_t4/eval/predictions.jsonl

| Metric | Value | 95 % CI |
|---|---|---|
| n | 50 | |
| Exact | 98.00 % (49) | 89.50 % to 99.65 % (Wilson) |
| Squares (0 if invalid) | 98.00 % | 94.00 % to 100.00 % (bootstrap over images) |
| Valid FEN | 98.00 % (49) | |
| Occupied squares, precision | 100.00 % | |
| Occupied squares, recall | 96.95 % | |
| Abstention, coverage | 98.00 % | |
| Abstention, precision of accepted answers | 100.00 % | |

Occupied squares: a wrong piece counts against both. An unreadable board has no prediction, so it lowers recall only.

## Confusion matrix (49 valid boards)

Rows: target. Columns: prediction. `.` is an empty square.

| | `.` | `P` | `N` | `B` | `R` | `Q` | `K` | `p` | `n` | `b` | `r` | `q` | `k` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `.` | 2659 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `P` | 0 | 39 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `N` | 0 | 0 | 45 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `B` | 0 | 0 | 0 | 54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `R` | 0 | 0 | 0 | 0 | 36 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `Q` | 0 | 0 | 0 | 0 | 0 | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `K` | 0 | 0 | 0 | 0 | 0 | 0 | 49 | 0 | 0 | 0 | 0 | 0 | 0 |
| `p` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 37 | 0 | 0 | 0 | 0 | 0 |
| `n` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 42 | 0 | 0 | 0 | 0 |
| `b` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 | 0 | 0 | 0 |
| `r` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 50 | 0 | 0 |
| `q` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 17 | 0 |
| `k` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 49 |
