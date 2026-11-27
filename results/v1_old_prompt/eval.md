### in_dist

| method | gap to optimal (bits) | cost / optimal | optimal % | beats greedy % | worse than greedy % | valid % |
|---|---|---|---|---|---|---|
| optimal (DP oracle) | 0.000 | 1.000x | 100.0 | 69.5 | 0.0 | 100.0 |
| greedy-cost (SFT teacher) | 0.660 | 1.580x | 30.5 | 0.0 | 0.0 | 100.0 |
| greedy-size | 0.788 | 1.727x | 25.0 | 42.0 | 50.0 | 100.0 |
| random | 3.151 | 8.881x | 2.0 | 8.5 | 88.5 | 100.0 |
| random best-of-8 | 1.009 | 2.013x | 16.5 | 30.0 | 56.0 | 100.0 |
| base (greedy decode) | 0.727 | 1.655x | 29.0 | 0.0 | 2.0 | 0.0 |
| base best-of-8 | 0.638 | 1.556x | 32.0 | 3.0 | 0.0 | 0.0 |
| sft (greedy decode) | 0.774 | 1.710x | 22.0 | 0.0 | 29.0 | 100.0 |
| sft best-of-8 | 0.635 | 1.553x | 29.0 | 5.0 | 7.0 | 100.0 |
| rl (greedy decode) | 0.774 | 1.710x | 22.0 | 0.0 | 29.0 | 100.0 |
| rl best-of-8 | 0.655 | 1.575x | 29.0 | 5.0 | 6.0 | 100.0 |
| rl_no_sil (greedy decode) | 0.788 | 1.727x | 23.0 | 2.0 | 30.5 | 100.0 |
| rl_no_sil best-of-8 | 0.740 | 1.670x | 24.0 | 2.5 | 25.5 | 100.0 |
| rl_reinforce (greedy decode) | 0.774 | 1.710x | 22.0 | 0.0 | 29.0 | 100.0 |
| rl_reinforce best-of-8 | 0.652 | 1.572x | 28.5 | 6.5 | 8.5 | 100.0 |

### ood_size

| method | gap to optimal (bits) | cost / optimal | optimal % | beats greedy % | worse than greedy % | valid % |
|---|---|---|---|---|---|---|
| optimal (DP oracle) | 0.000 | 1.000x | 100.0 | 88.0 | 0.0 | 100.0 |
| greedy-cost (SFT teacher) | 1.224 | 2.336x | 12.0 | 0.0 | 0.0 | 100.0 |
| greedy-size | 1.030 | 2.042x | 6.0 | 55.5 | 44.5 | 100.0 |
| random | 4.604 | 24.327x | 0.0 | 12.0 | 88.0 | 100.0 |
| random best-of-8 | 1.893 | 3.713x | 1.0 | 35.0 | 65.0 | 100.0 |
| base (greedy decode) | 1.219 | 2.329x | 12.0 | 0.5 | 1.0 | 0.0 |
| base best-of-8 | 1.203 | 2.302x | 12.0 | 5.5 | 0.0 | 0.0 |
| sft (greedy decode) | 1.408 | 2.654x | 5.0 | 3.5 | 40.5 | 100.0 |
| sft best-of-8 | 1.165 | 2.242x | 9.0 | 12.0 | 13.0 | 100.0 |
| rl (greedy decode) | 1.408 | 2.654x | 5.0 | 3.5 | 40.5 | 100.0 |
| rl best-of-8 | 1.171 | 2.252x | 10.0 | 10.0 | 14.0 | 100.0 |
| rl_no_sil (greedy decode) | 1.389 | 2.620x | 4.0 | 5.0 | 45.5 | 100.0 |
| rl_no_sil best-of-8 | 1.273 | 2.416x | 6.0 | 7.5 | 37.0 | 100.0 |
| rl_reinforce (greedy decode) | 1.408 | 2.654x | 5.0 | 3.5 | 40.5 | 100.0 |
| rl_reinforce best-of-8 | 1.179 | 2.264x | 9.5 | 7.5 | 12.5 | 100.0 |

### ood_topology

| method | gap to optimal (bits) | cost / optimal | optimal % | beats greedy % | worse than greedy % | valid % |
|---|---|---|---|---|---|---|
| optimal (DP oracle) | 0.000 | 1.000x | 100.0 | 81.5 | 0.0 | 100.0 |
| greedy-cost (SFT teacher) | 0.762 | 1.695x | 18.5 | 0.0 | 0.0 | 100.0 |
| greedy-size | 1.386 | 2.614x | 10.0 | 37.5 | 60.5 | 100.0 |
| random | 5.847 | 57.560x | 0.5 | 3.0 | 96.5 | 100.0 |
| random best-of-8 | 2.532 | 5.784x | 2.5 | 18.0 | 81.0 | 100.0 |
| base (greedy decode) | 0.764 | 1.699x | 18.5 | 0.0 | 0.5 | 0.0 |
| base best-of-8 | 0.719 | 1.646x | 18.5 | 6.0 | 0.0 | 0.0 |
| sft (greedy decode) | 0.952 | 1.935x | 11.5 | 1.0 | 30.5 | 100.0 |
| sft best-of-8 | 0.788 | 1.727x | 16.0 | 7.5 | 7.0 | 100.0 |
| rl (greedy decode) | 0.952 | 1.935x | 11.5 | 1.0 | 30.5 | 100.0 |
| rl best-of-8 | 0.755 | 1.688x | 18.0 | 7.0 | 7.0 | 100.0 |
| rl_no_sil (greedy decode) | 1.028 | 2.039x | 14.0 | 4.0 | 32.5 | 100.0 |
| rl_no_sil best-of-8 | 0.855 | 1.808x | 14.5 | 6.5 | 22.5 | 100.0 |
| rl_reinforce (greedy decode) | 0.952 | 1.935x | 11.5 | 1.0 | 30.5 | 100.0 |
| rl_reinforce best-of-8 | 0.789 | 1.728x | 17.5 | 6.0 | 8.0 | 100.0 |
