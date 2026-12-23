# Decoding settings on val (2026-12-23)

**Decision: greedy stays.** No setting beats it on macro exact match.

Checkpoint `runs/full/checkpoint_best` (seed 42), val split, 6,853 pairs. Outputs: `$SPATIAL_DATA_ROOT/runs/decode_val/<name>`. No test data was read or scored.

| Setting (`evaluate` flags) | macro | micro | what_is_there | what_relation | where | clauses where / what_is_there |
|---|---|---|---|---|---|---|
| greedy (none) | **0.5087** | 0.5323 | 0.162 | 0.716 | 0.106 | 1.09 / 1.78 |
| `--num-beams 3` | 0.5075 | 0.5329 | 0.147 | 0.722 | 0.108 | 1.12 / 1.78 |
| `--num-beams 5` | 0.5075 | 0.5329 | 0.147 | 0.722 | 0.108 | 1.13 / 1.78 |
| `--num-beams 5 --length-penalty 2` | 0.5065 | 0.5320 | 0.143 | 0.722 | 0.106 | 1.41 / 1.90 |
| `--end-bias 1` | 0.5070 | 0.5313 | 0.154 | 0.716 | 0.103 | 1.24 / 1.88 |
| `--end-bias 2` | 0.5027 | 0.5265 | 0.143 | 0.716 | 0.088 | 1.58 / 1.98 |
| `--end-bias 3` | 0.4981 | 0.5174 | 0.147 | 0.716 | 0.057 | 2.10 / 2.12 |
| `--end-bias 4` | 0.4927 | 0.5090 | 0.143 | 0.716 | 0.028 | 2.58 / 2.27 |

Gold mean clauses: where 1.83, what_is_there 2.33. count_class (0.822), count_total (0.496) and yes_no (0.750) are the same in every row.

- Greedy 95% CI: 0.489 to 0.527. The beam and `--end-bias 1` differences are much smaller than that interval; no paired test was run.
- Longer answers do not become correct answers: the end bias raises the clause count towards gold while exact match on `where` falls.
- The default path is unchanged: greedy predictions are byte-identical to the earlier val run (`runs/r6_eval_val/full-checkpoint_best`).
- Only one seed was tried.
