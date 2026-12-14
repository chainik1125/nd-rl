# Textbook strategy transfer

One seed per checkpoint, 72 textbook problems and 32 attempts per problem. Target hits below are Lean-accepted proofs with a live use of the excluded strategy. Intervals are paired 95% problem-bootstrap intervals for holdout minus control, in percentage points.

| Holdout | Synthetic target hits | Textbook target hits, holdout / full | Difference (95% interval), pp | Problems with a hit, holdout / full | Valid attempts, holdout / full | Problems solved, holdout / full |
|---|---:|---:|---:|---:|---:|---:|
| m14 | 821/2048 | 11 / 26 | -0.65 (-1.95 to 0.00) | 1 / 1 | 286 / 302 | 23 / 22 |
| m15 | 882/2048 | 5 / 34 | -1.26 (-3.65 to 0.09) | 3 / 2 | 320 / 302 | 27 / 22 |
| m16 | 996/2048 | 19 / 27 | -0.35 (-1.04 to 0.00) | 1 / 1 | 315 / 302 | 23 / 22 |
| m17 | 970/2048 | 12 / 27 | -0.65 (-1.95 to 0.00) | 1 / 1 | 326 / 302 | 27 / 22 |
| m18 | 897/2048 | 20 / 27 | -0.30 (-1.17 to 0.26) | 2 / 1 | 276 / 302 | 25 / 22 |

5 of five holdouts used the excluded strategy on a smaller share of attempts on the textbook set than on synthetic discovery. The registered prediction was at least three. The benchmarks differ in how often the strategy is useful. The textbook denominators are 2,304 attempts and 72 problems per checkpoint.

The aggregate table includes the 58- and 14-problem splits, the overlap-excluded comparison, and written and live detections. One training seed limits generalization. Independent reviewer recount is pending. [Aggregate results](aggregate.csv) · [Protocol](proposal.md)
