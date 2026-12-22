# creative16_gt_stop

```
{
  "counts": {
    "A": 42,
    "B": 0,
    "C": 0,
    "D": 34,
    "E": 4,
    "X": 0
  },
  "paper_counts": {
    "A": 42,
    "B": 0,
    "C": 0,
    "D": 34,
    "E": 4,
    "X": 0
  },
  "n": 80,
  "target_found": 0.525,
  "paper_rule": 0.95,
  "paper_rule_every_frame": 0.95,
  "sr_b": 0.2375,
  "coverage": 0.525,
  "false_stop_rate": 0.0
}
```

## per level (95% CI: bootstrap over worlds)

| level | n | worlds | A | B | C | D | E | C_every_frame | target_found | target_found_95ci_worlds | paper_rule | paper_rule_every_frame | sr_b |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 20 | 10 | 14 | 0 | 0 | 6 | 0 | 0 | 14/20 | [0.58, 0.86] | 20/20 | 20/20 | 7/20 |
| 2 | 20 | 15 | 7 | 0 | 0 | 11 | 2 | 0 | 7/20 | [0.14, 0.62] | 18/20 | 18/20 | 3/20 |
| 3 | 20 | 15 | 12 | 0 | 0 | 8 | 0 | 0 | 12/20 | [0.35, 0.84] | 20/20 | 20/20 | 5/20 |
| 4 | 20 | 15 | 9 | 0 | 0 | 9 | 2 | 0 | 9/20 | [0.23, 0.68] | 18/20 | 18/20 | 4/20 |
| all | 80 | 15 | 42 | 0 | 0 | 34 | 4 | 0 | 42/80 | [0.36, 0.71] | 76/80 | 76/80 | 19/80 |

## start-up turn: summoned mob at reset vs outcome

| summoned mob at reset | episodes | A |
|---|---|---|
| in view after the turn (bearing -138 to -42 deg) | 14 | 11 |
| elsewhere | 41 | 6 |

## episodes

| task | seed | category | paper_category | stop_step | first_met_step | steps | sr_a | sr_b | stop_target_dist | initial_target_distance | target_never_seen | never_met | death_cause | perception_calls | elapsed_s | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1-1 | 19 | A | A | 0 | 0 | 0 | True | False | 13.99 | 9.62 | False |  |  |  | 58.10 |  |
| 1-1 | 29 | A | A | 16 | 16 | 16 | True | False | 7.38 |  | False |  |  |  | 172.30 |  |
| 1-1 | 39 | A | A | 33 | 33 | 33 | True | False | 11.99 | 23.73 | False |  |  |  | 234.50 |  |
| 1-1 | 49 | A | A | 0 | 0 | 0 | True | True | 2.59 | 3.37 | False |  |  |  | 53.60 |  |
| 1-1 | 9 | A | A | 0 | 0 | 0 | True | True | 0.50 | 0.50 | False |  |  |  | 343.60 |  |
| 1-2 | 19 | A | A | 0 | 0 | 0 | True | True | 1.57 | 1.57 | False |  |  |  | 56.60 |  |
| 1-2 | 29 | A | A | 0 | 0 | 0 | True | True | 1.80 | 1.57 | False |  |  |  | 54.90 |  |
| 1-2 | 39 | A | A | 0 | 0 | 0 | True | True | 1.80 | 2.21 | False |  |  |  | 55.90 |  |
| 1-2 | 49 | A | A | 0 | 0 | 0 | True | True | 1.57 | 1.57 | False |  |  |  | 52.80 |  |
| 1-2 | 9 | A | A | 0 | 0 | 0 | True | True | 1.45 | 1.91 | False |  |  |  | 53.30 |  |
| 1-3 | 19 | D | D |  |  | 3001 | False | False |  | 6.13 | True | target |  |  | 626.30 |  |
| 1-3 | 29 | D | D |  |  | 3001 | False | False |  | 7.57 | True | target |  |  | 646.90 |  |
| 1-3 | 39 | A | A | 0 | 0 | 0 | True | False | 7.22 | 7.25 | False |  |  |  | 54.80 |  |
| 1-3 | 49 | A | A | 0 | 0 | 0 | True | False | 39.11 | 6.75 | False |  |  |  | 54.90 |  |
| 1-3 | 9 | A | A | 0 | 0 | 0 | True | False | 4.55 | 4.55 | False |  |  |  | 58.50 |  |
| 1-4 | 19 | A | A | 0 | 0 | 0 | True | False | 6.80 | 7.28 | False |  |  |  | 56.30 |  |
| 1-4 | 29 | D | D |  |  | 3001 | False | False |  | 3.97 | True | target |  |  | 636.80 |  |
| 1-4 | 39 | D | D |  |  | 3001 | False | False |  | 6.80 | True | target |  |  | 643.60 |  |
| 1-4 | 49 | D | D |  |  | 3001 | False | False |  | 6.64 | True | target |  |  | 625.10 |  |
| 1-4 | 9 | D | D |  |  | 3001 | False | False |  | 6.72 | True | target |  |  | 627.00 |  |
| 2-1 | 19 | A | A | 0 | 0 | 0 | True | False | 13.99 | 9.62 | False |  |  |  | 56.10 |  |
| 2-1 | 29 | A | A | 16 | 16 | 16 | True | False | 7.38 |  | False |  |  |  | 182.30 |  |
| 2-1 | 39 | A | A | 33 | 33 | 33 | True | False | 11.99 | 23.73 | False |  |  |  | 252.40 |  |
| 2-1 | 49 | A | A | 0 | 0 | 0 | True | True | 2.59 | 3.37 | False |  |  |  | 56.00 |  |
| 2-1 | 9 | A | A | 0 | 0 | 0 | True | True | 0.50 | 0.50 | False |  |  |  | 350.80 |  |
| 2-2 | 19 | A | A | 464 | 464 | 464 | True | True | 1.85 | 1.57 | False |  |  |  | 154.90 |  |
| 2-2 | 29 | D | D |  |  | 3001 | False | False | 0.99 | 1.57 | False | near:pig |  |  | 654.90 |  |
| 2-2 | 39 | D | D |  |  | 3001 | False | False | 0.40 | 2.21 | False | near:pig |  |  | 648.40 |  |
| 2-2 | 49 | D | D |  |  | 3001 | False | False | 2.19 | 1.57 | False | near:pig |  |  | 648.50 |  |
| 2-2 | 9 | D | D |  |  | 3001 | False | False | 0.90 | 1.91 | False | near:pig |  |  | 644.90 |  |
| 2-3 | 19 | D | D |  |  | 3001 | False | False |  | 3.96 | True | target |  |  | 685.20 |  |
| 2-3 | 29 | D | D |  |  | 3001 | False | False |  | 4.45 | True | target |  |  | 804.30 |  |
| 2-3 | 39 | E | E |  |  | 213 | False | False |  | 6.64 | True | target | was pricked to death |  | 150.40 |  |
| 2-3 | 49 | D | D |  |  | 3001 | False | False |  | 3.60 | True | target |  |  | 876.10 |  |
| 2-3 | 9 | E | E |  |  | 2828 | False | False |  | 6.08 | True | target | was pricked to death |  | 642.90 |  |
| 2-4 | 19 | A | A | 464 | 464 | 464 | True | False | 57.17 | 4.84 | False |  |  |  | 147.20 |  |
| 2-4 | 29 | D | D |  |  | 3001 | False | False |  | 5.66 | True | target |  |  | 632.30 |  |
| 2-4 | 39 | D | D |  |  | 3001 | False | False |  | 8.06 | True | target |  |  | 640.90 |  |
| 2-4 | 49 | D | D |  |  | 3001 | False | False |  | 5.10 | True | target |  |  | 631.10 |  |
| 2-4 | 9 | D | D |  |  | 3001 | False | False |  | 5.17 | True | target |  |  | 642.20 |  |
| 3-1 | 19 | A | A | 0 | 0 | 0 | True | False | 13.99 | 9.62 | False |  |  |  | 54.90 |  |
| 3-1 | 29 | A | A | 16 | 16 | 16 | True | False | 7.38 |  | False |  |  |  | 176.60 |  |
| 3-1 | 39 | A | A | 33 | 33 | 33 | True | False | 11.99 | 23.73 | False |  |  |  | 253.80 |  |
| 3-1 | 49 | A | A | 0 | 0 | 0 | True | True | 2.59 | 3.37 | False |  |  |  | 55.20 |  |
| 3-1 | 9 | A | A | 0 | 0 | 0 | True | True | 0.50 | 0.50 | False |  |  |  | 353.50 |  |
| 3-2 | 19 | A | A | 464 | 464 | 464 | True | True | 1.85 | 1.57 | False |  |  |  | 150.90 |  |
| 3-2 | 29 | D | D |  |  | 3001 | False | False | 0.99 | 1.57 | False | near:pig |  |  | 650.70 |  |
| 3-2 | 39 | D | D |  |  | 3001 | False | False | 0.40 | 2.21 | False | near:pig |  |  | 667.60 |  |
| 3-2 | 49 | A | A | 0 | 0 | 0 | True | True | 1.57 | 1.57 | False |  |  |  | 61.10 |  |
| 3-2 | 9 | A | A | 0 | 0 | 0 | True | True | 1.45 | 1.91 | False |  |  |  | 62.20 |  |
| 3-3 | 19 | D | D |  |  | 3001 | False | False |  | 6.58 | True | target |  |  | 768.20 |  |
| 3-3 | 29 | D | D |  |  | 3001 | False | False |  | 5.95 | True | target |  |  | 1063.90 |  |
| 3-3 | 39 | A | A | 0 | 0 | 0 | True | False | 6.46 | 6.44 | False |  |  |  | 117.20 |  |
| 3-3 | 49 | D | D |  |  | 3001 | False | False |  | 6.75 | True | target |  |  | 844.30 |  |
| 3-3 | 9 | A | A | 0 | 0 | 0 | True | False | 6.59 | 6.58 | False |  |  |  | 59.00 |  |
| 3-4 | 19 | A | A | 0 | 0 | 0 | True | False | 5.90 | 5.96 | False |  |  |  | 56.40 |  |
| 3-4 | 29 | D | D |  |  | 3001 | False | False |  | 6.40 | True | target |  |  | 646.80 |  |
| 3-4 | 39 | D | D |  |  | 3001 | False | False |  | 6.08 | True | target |  |  | 652.20 |  |
| 3-4 | 49 | A | A | 0 | 0 | 0 | True | False | 5.10 | 5.10 | False |  |  |  | 56.90 |  |
| 3-4 | 9 | D | D |  |  | 3001 | False | False |  | 6.85 | True | target |  |  | 645.10 |  |
| 4-1 | 19 | A | A | 0 | 0 | 0 | True | False | 13.99 | 9.62 | False |  |  |  | 54.80 |  |
| 4-1 | 29 | A | A | 16 | 16 | 16 | True | False | 7.38 |  | False |  |  |  | 183.70 |  |
| 4-1 | 39 | A | A | 33 | 33 | 33 | True | False | 11.99 | 23.73 | False |  |  |  | 231.30 |  |
| 4-1 | 49 | A | A | 11 | 11 | 11 | True | True | 2.59 | 3.37 | False |  |  |  | 55.50 |  |
| 4-1 | 9 | A | A | 0 | 0 | 0 | True | True | 0.50 | 0.50 | False |  |  |  | 339.10 |  |
| 4-2 | 19 | A | A | 464 | 464 | 464 | True | True | 1.85 | 1.57 | False |  |  |  | 148.80 |  |
| 4-2 | 29 | D | D |  |  | 3001 | False | False | 0.99 | 1.57 | False | near:pig |  |  | 675.30 |  |
| 4-2 | 39 | D | D |  |  | 3001 | False | False | 4.29 | 2.21 | False | near:pig |  |  | 666.80 |  |
| 4-2 | 49 | D | D |  |  | 3001 | False | False | 1.50 | 1.57 | False | near:pig |  |  | 642.60 |  |
| 4-2 | 9 | A | A | 0 | 0 | 0 | True | True | 1.45 | 1.91 | False |  |  |  | 63.70 |  |
| 4-3 | 19 | D | D |  |  | 3001 | False | False |  | 5.03 | False |  |  |  | 711.50 |  |
| 4-3 | 29 | D | D |  |  | 3001 | False | False |  | 6.44 | True | near:water;target |  |  | 953.70 |  |
| 4-3 | 39 | E | E |  |  | 213 | False | False |  | 6.56 | True | near:water;target | was pricked to death |  | 150.00 |  |
| 4-3 | 49 | D | D |  |  | 3001 | False | False |  | 5.83 | True | near:water;target |  |  | 849.00 |  |
| 4-3 | 9 | E | E |  |  | 2828 | False | False |  | 5.90 | False | near:water | was pricked to death |  | 643.60 |  |
| 4-4 | 19 | A | A | 464 | 464 | 464 | True | False | 57.17 | 4.47 | False |  |  |  | 143.40 |  |
| 4-4 | 29 | A | A | 0 | 0 | 0 | True | False | 5.10 | 5.17 | False |  |  |  | 56.90 |  |
| 4-4 | 39 | D | D |  |  | 3001 | False | False |  | 5.00 | True | target |  |  | 630.70 |  |
| 4-4 | 49 | D | D |  |  | 3001 | False | False |  | 7.28 | True | target |  |  | 620.20 |  |
| 4-4 | 9 | D | D |  |  | 3001 | False | False |  | 5.31 | True | target |  |  | 621.70 |  |

