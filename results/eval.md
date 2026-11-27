### in_dist

| method | gap to optimal (bits) | cost / optimal | optimal % | beats greedy % | worse than greedy % | valid % |
|---|---|---|---|---|---|---|
| optimal (DP oracle) | 0.000 | 1.000x | 100.0 | 69.5 | 0.0 | 100.0 |
| greedy-cost (SFT teacher) | 0.660 | 1.580x | 30.5 | 0.0 | 0.0 | 100.0 |
| greedy-size | 0.788 | 1.727x | 25.0 | 42.0 | 50.0 | 100.0 |
| random | 3.151 | 8.881x | 2.0 | 8.5 | 88.5 | 100.0 |
| random best-of-8 | 1.009 | 2.013x | 16.5 | 30.0 | 56.0 | 100.0 |
| base (greedy decode) | 1.024 | 2.034x | 24.5 | 4.0 | 19.0 | 0.0 |
| base best-of-8 | 0.591 | 1.506x | 36.0 | 13.5 | 1.0 | 1.0 |
| sft (greedy decode) | 0.661 | 1.581x | 31.5 | 2.0 | 0.5 | 100.0 |
| sft best-of-8 | 0.658 | 1.578x | 31.5 | 2.5 | 0.5 | 100.0 |
| policy_iter (greedy decode) | 0.201 | 1.150x | 51.0 | 50.5 | 16.0 | 100.0 |
| policy_iter best-of-8 | 0.062 | 1.044x | 75.5 | 61.0 | 5.5 | 100.0 |
| policy_iter_sampling (greedy decode) | 0.668 | 1.589x | 30.0 | 2.0 | 4.5 | 100.0 |
| policy_iter_sampling best-of-8 | 0.552 | 1.466x | 37.0 | 19.5 | 2.5 | 100.0 |
| grpo (greedy decode) | 0.661 | 1.581x | 31.5 | 2.0 | 0.5 | 100.0 |
| grpo best-of-8 | 0.648 | 1.568x | 32.5 | 4.0 | 0.5 | 100.0 |

### ood_size

| method | gap to optimal (bits) | cost / optimal | optimal % | beats greedy % | worse than greedy % | valid % |
|---|---|---|---|---|---|---|
| optimal (DP oracle) | 0.000 | 1.000x | 100.0 | 88.0 | 0.0 | 100.0 |
| greedy-cost (SFT teacher) | 1.224 | 2.336x | 12.0 | 0.0 | 0.0 | 100.0 |
| greedy-size | 1.030 | 2.042x | 6.0 | 55.5 | 44.5 | 100.0 |
| random | 4.604 | 24.327x | 0.0 | 12.0 | 88.0 | 100.0 |
| random best-of-8 | 1.893 | 3.713x | 1.0 | 35.0 | 65.0 | 100.0 |
| base (greedy decode) | 1.769 | 3.407x | 9.5 | 7.5 | 33.5 | 0.0 |
| base best-of-8 | 1.055 | 2.078x | 12.5 | 19.5 | 0.0 | 0.0 |
| sft (greedy decode) | 1.248 | 2.375x | 11.5 | 0.5 | 4.0 | 100.0 |
| sft best-of-8 | 1.231 | 2.347x | 12.0 | 3.0 | 2.5 | 100.0 |
| policy_iter (greedy decode) | 0.372 | 1.294x | 32.0 | 72.0 | 17.0 | 100.0 |
| policy_iter best-of-8 | 0.133 | 1.097x | 47.5 | 79.5 | 8.0 | 100.0 |
| policy_iter_sampling (greedy decode) | 1.305 | 2.471x | 11.0 | 3.5 | 6.5 | 100.0 |
| policy_iter_sampling best-of-8 | 0.928 | 1.903x | 14.0 | 31.0 | 1.5 | 100.0 |
| grpo (greedy decode) | 1.248 | 2.375x | 11.5 | 0.5 | 4.0 | 100.0 |
| grpo best-of-8 | 1.193 | 2.287x | 11.5 | 4.0 | 2.5 | 100.0 |

### ood_topology

| method | gap to optimal (bits) | cost / optimal | optimal % | beats greedy % | worse than greedy % | valid % |
|---|---|---|---|---|---|---|
| optimal (DP oracle) | 0.000 | 1.000x | 100.0 | 81.5 | 0.0 | 100.0 |
| greedy-cost (SFT teacher) | 0.762 | 1.695x | 18.5 | 0.0 | 0.0 | 100.0 |
| greedy-size | 1.386 | 2.614x | 10.0 | 37.5 | 60.5 | 100.0 |
| random | 5.847 | 57.560x | 0.5 | 3.0 | 96.5 | 100.0 |
| random best-of-8 | 2.532 | 5.784x | 2.5 | 18.0 | 81.0 | 100.0 |
| base (greedy decode) | 1.357 | 2.562x | 13.0 | 5.5 | 31.5 | 0.0 |
| base best-of-8 | 0.565 | 1.479x | 19.5 | 22.5 | 0.0 | 0.0 |
| sft (greedy decode) | 0.794 | 1.733x | 17.0 | 1.5 | 4.5 | 100.0 |
| sft best-of-8 | 0.780 | 1.717x | 17.5 | 5.5 | 3.0 | 100.0 |
| policy_iter (greedy decode) | 0.446 | 1.362x | 32.5 | 56.0 | 18.5 | 100.0 |
| policy_iter best-of-8 | 0.151 | 1.110x | 50.5 | 73.0 | 6.0 | 100.0 |
| policy_iter_sampling (greedy decode) | 0.824 | 1.770x | 16.0 | 5.0 | 7.0 | 100.0 |
| policy_iter_sampling best-of-8 | 0.596 | 1.511x | 22.5 | 27.0 | 4.0 | 100.0 |
| grpo (greedy decode) | 0.794 | 1.733x | 17.0 | 1.5 | 4.5 | 100.0 |
| grpo best-of-8 | 0.774 | 1.710x | 17.5 | 6.0 | 3.0 | 100.0 |
