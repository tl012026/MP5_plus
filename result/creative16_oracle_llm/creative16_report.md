# creative16_oracle_llm

```
{
  "counts": {
    "A": 37,
    "B": 0,
    "C": 5,
    "D": 33,
    "E": 5,
    "X": 0
  },
  "paper_counts": {
    "A": 37,
    "B": 0,
    "C": 0,
    "D": 38,
    "E": 5,
    "X": 0
  },
  "n": 80,
  "target_found": 0.4625,
  "paper_rule": 0.9375,
  "paper_rule_every_frame": 0.875,
  "sr_b": 0.25,
  "coverage": 0.525,
  "false_stop_rate": 0.0
}
```

## per level (95% CI: bootstrap over worlds)

| level | n | worlds | A | B | C | D | E | C_every_frame | target_found | target_found_95ci_worlds | paper_rule | paper_rule_every_frame | sr_b |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 20 | 10 | 14 | 0 | 0 | 6 | 0 | 0 | 14/20 | [0.58, 0.86] | 20/20 | 20/20 | 8/20 |
| 2 | 20 | 15 | 5 | 0 | 0 | 13 | 2 | 2 | 5/20 | [0.08, 0.50] | 18/20 | 16/20 | 3/20 |
| 3 | 20 | 15 | 11 | 0 | 0 | 8 | 1 | 1 | 11/20 | [0.32, 0.78] | 19/20 | 18/20 | 5/20 |
| 4 | 20 | 15 | 7 | 0 | 0 | 11 | 2 | 2 | 7/20 | [0.16, 0.58] | 18/20 | 16/20 | 4/20 |
| all | 80 | 15 | 37 | 0 | 0 | 38 | 5 | 5 | 37/80 | [0.32, 0.64] | 75/80 | 70/80 | 20/80 |

## start-up turn: summoned mob at reset vs outcome

| summoned mob at reset | episodes | A |
|---|---|---|
| in view after the turn (bearing -138 to -42 deg) | 14 | 11 |
| elsewhere | 41 | 1 |

## episodes

| task | seed | category | paper_category | stop_step | first_met_step | steps | sr_a | sr_b | stop_target_dist | initial_target_distance | target_never_seen | never_met | death_cause | perception_calls | elapsed_s | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1-1 | 19 | A | A | 1383 | 1 | 1383 | True | True | 0.75 | 9.62 | False |  |  | 34 | 488.70 |  |
| 1-1 | 29 | A | A | 80 | 21 | 80 | True | False | 4.17 |  | False |  |  | 4 | 197.90 |  |
| 1-1 | 39 | A | A | 263 | 38 | 263 | True | False | 3.81 | 23.73 | False |  |  | 11 | 312.00 |  |
| 1-1 | 49 | A | A | 6 | 1 | 6 | True | True | 2.59 | 3.37 | False |  |  | 2 | 66.60 |  |
| 1-1 | 9 | A | A | 127 | 1 | 127 | True | True | 0.67 | 0.50 | False |  |  | 4 | 369.60 |  |
| 1-2 | 19 | A | A | 6 | 1 | 6 | True | True | 1.57 | 1.57 | False |  |  | 1 | 60.50 |  |
| 1-2 | 29 | A | A | 6 | 1 | 6 | True | True | 1.80 | 1.57 | False |  |  | 1 | 63.00 |  |
| 1-2 | 39 | A | A | 6 | 1 | 6 | True | True | 1.80 | 2.21 | False |  |  | 1 | 62.00 |  |
| 1-2 | 49 | A | A | 6 | 1 | 6 | True | True | 1.57 | 1.57 | False |  |  | 1 | 61.20 |  |
| 1-2 | 9 | A | A | 6 | 1 | 6 | True | True | 1.45 | 1.91 | False |  |  | 1 | 65.10 |  |
| 1-3 | 19 | D | D |  |  | 3001 | False | False |  | 6.13 | True | target |  | 79 | 899.40 |  |
| 1-3 | 29 | D | D |  |  | 3001 | False | False |  | 7.57 | True | target |  | 79 | 870.60 |  |
| 1-3 | 39 | A | A | 6 | 1 | 6 | True | False | 7.22 | 7.25 | False |  |  | 1 | 63.80 |  |
| 1-3 | 49 | A | A | 6 | 1 | 6 | True | False | 38.67 | 6.75 | False |  |  | 1 | 61.00 |  |
| 1-3 | 9 | A | A | 6 | 1 | 6 | True | False | 4.55 | 4.55 | False |  |  | 1 | 70.00 |  |
| 1-4 | 19 | A | A | 6 | 1 | 6 | True | False | 6.80 | 7.28 | False |  |  | 1 | 67.70 |  |
| 1-4 | 29 | D | D |  |  | 3001 | False | False |  | 3.97 | True | target |  | 79 | 867.30 |  |
| 1-4 | 39 | D | D |  |  | 3001 | False | False |  | 6.80 | True | target |  | 78 | 882.40 |  |
| 1-4 | 49 | D | D |  |  | 3001 | False | False |  | 6.64 | True | target |  | 81 | 863.00 |  |
| 1-4 | 9 | D | D |  |  | 3001 | False | False |  | 6.72 | True | target |  | 89 | 922.90 |  |
| 2-1 | 19 | A | A | 1383 | 1 | 1383 | True | True | 0.75 | 9.62 | False |  |  | 64 | 550.70 |  |
| 2-1 | 29 | A | A | 43 | 21 | 43 | True | False | 6.82 |  | False |  |  | 3 | 185.50 |  |
| 2-1 | 39 | A | A | 117 | 38 | 117 | True | False | 3.81 | 23.73 | False |  |  | 8 | 269.90 |  |
| 2-1 | 49 | A | A | 6 | 1 | 6 | True | True | 2.59 | 3.37 | False |  |  | 2 | 66.90 |  |
| 2-1 | 9 | A | A | 127 | 1 | 127 | True | True | 0.67 | 0.50 | False |  |  | 7 | 419.50 |  |
| 2-2 | 19 | C | D |  | 502 | 3001 | False | False | 1.45 | 1.57 | False |  |  | 110 | 984.20 |  |
| 2-2 | 29 | D | D |  |  | 3001 | False | False | 1.73 | 1.57 | False | near:pig |  | 94 | 953.10 |  |
| 2-2 | 39 | D | D |  |  | 3001 | False | False | 1.46 | 2.21 | False | near:pig |  | 94 | 968.80 |  |
| 2-2 | 49 | D | D |  |  | 3001 | False | False | 1.48 | 1.57 | False | near:pig |  | 94 | 932.20 |  |
| 2-2 | 9 | D | D |  |  | 3001 | False | False | 1.78 | 1.91 | False | near:pig |  | 125 | 1013.20 |  |
| 2-3 | 19 | D | D |  |  | 3001 | False | False |  | 3.96 | True | target |  | 154 | 1210.90 |  |
| 2-3 | 29 | E | E |  |  | 2156 | False | False |  | 4.45 | True | target | was pricked to death | 70 | 810.60 |  |
| 2-3 | 39 | E | E |  |  | 248 | False | False |  | 6.64 | True | target | was pricked to death | 10 | 191.90 |  |
| 2-3 | 49 | D | D |  |  | 3001 | False | False |  | 3.60 | True | target |  | 110 | 1140.50 |  |
| 2-3 | 9 | D | D |  |  | 3001 | False | False |  | 6.08 | True | target |  | 147 | 1089.40 |  |
| 2-4 | 19 | C | D |  | 502 | 3001 | False | False |  | 4.84 | False |  |  | 186 | 1192.60 |  |
| 2-4 | 29 | D | D |  |  | 3001 | False | False |  | 5.66 | True | target |  | 200 | 1118.10 |  |
| 2-4 | 39 | D | D |  |  | 3001 | False | False |  | 8.06 | True | target |  | 187 | 1078.20 |  |
| 2-4 | 49 | D | D |  |  | 3001 | False | False |  | 5.10 | True | target |  | 190 | 1083.90 |  |
| 2-4 | 9 | D | D |  |  | 3001 | False | False |  | 5.17 | True | target |  | 192 | 1178.70 |  |
| 3-1 | 19 | A | A | 1383 | 1 | 1383 | True | True | 0.75 | 9.62 | False |  |  | 99 | 631.10 |  |
| 3-1 | 29 | A | A | 43 | 21 | 43 | True | False | 6.82 |  | False |  |  | 6 | 188.30 |  |
| 3-1 | 39 | A | A | 117 | 38 | 117 | True | False | 3.81 | 23.73 | False |  |  | 12 | 287.10 |  |
| 3-1 | 49 | A | A | 6 | 1 | 6 | True | True | 2.59 | 3.37 | False |  |  | 3 | 69.40 |  |
| 3-1 | 9 | A | A | 127 | 1 | 127 | True | True | 0.67 | 0.50 | False |  |  | 12 | 413.80 |  |
| 3-2 | 19 | C | D |  | 502 | 3001 | False | False | 1.55 | 1.57 | False |  |  | 80 | 935.80 |  |
| 3-2 | 29 | D | D |  |  | 3001 | False | False | 1.73 | 1.57 | False | near:pig |  | 92 | 969.70 |  |
| 3-2 | 39 | D | D |  |  | 3001 | False | False | 1.45 | 2.21 | False | near:pig |  | 90 | 958.70 |  |
| 3-2 | 49 | A | A | 12 | 1 | 12 | True | True | 1.57 | 1.57 | False |  |  | 6 | 78.00 |  |
| 3-2 | 9 | A | A | 12 | 1 | 12 | True | True | 1.45 | 1.91 | False |  |  | 6 | 83.90 |  |
| 3-3 | 19 | D | D |  |  | 3001 | False | False |  | 6.58 | True | target |  | 241 | 1372.50 |  |
| 3-3 | 29 | E | E |  |  | 2155 | False | False |  | 5.95 | True | target | was pricked to death | 171 | 1118.60 |  |
| 3-3 | 39 | A | A | 6 | 1 | 6 | True | False | 6.46 | 6.44 | False |  |  | 3 | 127.70 |  |
| 3-3 | 49 | D | D |  |  | 3001 | False | False |  | 6.75 | True | target |  | 236 | 1382.90 |  |
| 3-3 | 9 | A | A | 6 | 1 | 6 | True | False | 6.59 | 6.58 | False |  |  | 3 | 72.40 |  |
| 3-4 | 19 | A | A | 6 | 1 | 6 | True | False | 5.90 | 5.96 | False |  |  | 3 | 68.90 |  |
| 3-4 | 29 | D | D |  |  | 3001 | False | False |  | 6.40 | True | target |  | 237 | 1192.70 |  |
| 3-4 | 39 | D | D |  |  | 3001 | False | False |  | 6.08 | True | target |  | 231 | 1266.10 |  |
| 3-4 | 49 | A | A | 6 | 1 | 6 | True | False | 5.88 | 5.41 | False |  |  | 3 | 67.10 |  |
| 3-4 | 9 | D | D |  |  | 3001 | False | False |  | 6.85 | True | target |  | 246 | 1255.10 |  |
| 4-1 | 19 | A | A | 1383 | 1 | 1383 | True | True | 0.75 | 9.62 | False |  |  | 136 | 735.70 |  |
| 4-1 | 29 | A | A | 43 | 21 | 43 | True | False | 6.82 |  | False |  |  | 8 | 198.20 |  |
| 4-1 | 39 | A | A | 117 | 38 | 117 | True | False | 3.81 | 23.73 | False |  |  | 16 | 294.50 |  |
| 4-1 | 49 | A | A | 6 | 1 | 6 | True | True | 2.59 | 3.37 | False |  |  | 4 | 71.50 |  |
| 4-1 | 9 | A | A | 127 | 1 | 127 | True | True | 0.67 | 0.50 | False |  |  | 16 | 411.20 |  |
| 4-2 | 19 | C | D |  | 502 | 3001 | False | False | 1.45 | 1.57 | False |  |  | 187 | 1225.70 |  |
| 4-2 | 29 | D | D |  |  | 3001 | False | False | 1.73 | 1.57 | False | near:pig |  | 229 | 1290.10 |  |
| 4-2 | 39 | D | D |  |  | 3001 | False | False | 1.19 | 2.21 | False | near:pig |  | 176 | 1167.50 |  |
| 4-2 | 49 | D | D |  |  | 3001 | False | False | 1.45 | 1.57 | False | near:pig |  | 231 | 1263.50 |  |
| 4-2 | 9 | A | A | 12 | 1 | 12 | True | True | 1.45 | 1.91 | False |  |  | 8 | 81.60 |  |
| 4-3 | 19 | D | D |  |  | 3001 | False | False |  | 5.03 | False |  |  | 221 | 1299.40 |  |
| 4-3 | 29 | E | E |  |  | 2156 | False | False |  | 6.58 | True | near:water;target | was pricked to death | 116 | 888.10 |  |
| 4-3 | 39 | E | E |  |  | 248 | False | False |  | 6.56 | True | near:water;target | was pricked to death | 21 | 218.60 |  |
| 4-3 | 49 | D | D |  |  | 3001 | False | False |  | 5.83 | True | near:water;target |  | 201 | 1274.00 |  |
| 4-3 | 9 | D | D |  |  | 3001 | False | False |  | 6.09 | False | near:water |  | 257 | 1420.50 |  |
| 4-4 | 19 | C | D |  | 502 | 3001 | False | False |  | 4.47 | False |  |  | 179 | 1082.00 |  |
| 4-4 | 29 | A | A | 6 | 1 | 6 | True | False | 5.10 | 5.17 | False |  |  | 6 | 74.30 |  |
| 4-4 | 39 | D | D |  |  | 3001 | False | False |  | 5.00 | True | target |  | 123 | 986.40 |  |
| 4-4 | 49 | D | D |  |  | 3001 | False | False |  | 7.28 | True | target |  | 97 | 899.10 |  |
| 4-4 | 9 | D | D |  |  | 3001 | False | False |  | 5.31 | True | target |  | 221 | 1267.20 |  |

