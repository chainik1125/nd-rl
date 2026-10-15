# edl_trajectory analysis

28 complete runs. EDL in bits per example (prequential block cost minus stream tokens × L_test); range = min–max over orderings; preq = prequential bits per example (no L_test subtraction); L_test in nats per action token.

## seed 0, stream new

| checkpoint | EDL per ordering (o0, o1, o2) | EDL mean | EDL range | preq mean | L_test mean | block-0 bits | EDL/(block0 − L_test) mean |
|---|---|---|---|---|---|---|---|
| base | 4.75, 5.90, 5.68 | 5.44 | 4.75–5.90 | 26.15 | 0.0557 | 38.0 | 0.492 |
| r2 | 1.13, 1.86, 2.30 | 1.76 | 1.13–2.30 | 20.47 | 0.0503 | 23.7 | 0.172 |
| r4 | 0.10, 0.36, 2.31 | 0.92 | 0.10–2.31 | 19.69 | 0.0505 | 20.6 | 0.050 |
| r8 | 0.63, 0.91, -1.34 | 0.07 | -1.34–0.91 | 19.11 | 0.0513 | 19.8 | 0.145 |

## seed 0, stream ctrl

| checkpoint | EDL per ordering (o0, o1, o2) | EDL mean | EDL range | preq mean | L_test mean | block-0 bits | EDL/(block0 − L_test) mean |
|---|---|---|---|---|---|---|---|
| base | 0.33 | 0.33 | 0.33–0.33 | 13.79 | 0.0504 | 13.0 | nan |
| r8 | 0.77 | 0.77 | 0.77–0.77 | 13.08 | 0.0461 | 11.6 | nan |

## seed 1, stream new

| checkpoint | EDL per ordering (o0, o1, o2) | EDL mean | EDL range | preq mean | L_test mean | block-0 bits | EDL/(block0 − L_test) mean |
|---|---|---|---|---|---|---|---|
| base | 6.05, 4.89, 6.84 | 5.93 | 4.89–6.84 | 29.04 | 0.0638 | 31.7 | 0.435 |
| r2 | 0.92, 3.73, 3.56 | 2.74 | 0.92–3.73 | 24.01 | 0.0587 | 20.0 | 0.486 |
| r4 | 3.13, 3.59, 3.78 | 3.50 | 3.13–3.78 | 23.43 | 0.0550 | 19.1 | 0.729 |
| r8 | 3.29, 2.61, 3.84 | 3.25 | 2.61–3.84 | 22.83 | 0.0540 | 18.3 | 0.979 |

## seed 1, stream ctrl

| checkpoint | EDL per ordering (o0, o1, o2) | EDL mean | EDL range | preq mean | L_test mean | block-0 bits | EDL/(block0 − L_test) mean |
|---|---|---|---|---|---|---|---|
| base | 1.57 | 1.57 | 1.57–1.57 | 12.34 | 0.0418 | 10.8 | nan |
| r8 | 0.71 | 0.71 | 0.71–0.71 | 11.50 | 0.0419 | 11.0 | nan |
