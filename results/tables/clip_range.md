| Clip range ε | Final return | Per seed | Average return during training | Steps to reach 1000 (seeds) | Steps to reach 2000 (seeds) | Mean KL per update | Samples clipped |
|---|---|---|---|---|---|---|---|
| 0.05 | 2164 ± 1300 | 1303, 1531, 3659 | 1262 ± 383 | 492k (3/3) | 717k (2/3) | 0.0010 | 20 % |
| 0.2 (default) | 2537 ± 1146 | 1282, 2799, 3529 | 2200 ± 1003 | 205k (3/3) | 246k (2/3) | 0.0091 | 12 % |
| 0.5 | 2069 ± 1105 | 1653, 1233, 3322 | 1730 ± 572 | 246k (3/3) | 389k (2/3) | 0.0660 | 12 % |
