## Main RMSE

```
factory                                          FD001          FD002         FD003 FD004 (held out)
setting                                                                                             
Local-only FD001                          14.81 ± 0.67   20.77 ± 2.22  24.52 ± 1.48     26.19 ± 1.16
Local-only FD002                          15.09 ± 1.08   14.52 ± 0.75  26.93 ± 1.84     25.95 ± 1.54
Local-only FD003                          22.35 ± 2.61   31.65 ± 1.54  15.35 ± 1.22      25.1 ± 1.71
Centralized                               13.17 ± 0.37    14.1 ± 0.23  16.22 ± 0.54      17.5 ± 0.84
FedAvg                                     14.1 ± 0.73    14.99 ± 0.3   19.5 ± 1.36     18.96 ± 0.69
FedProx                                   14.18 ± 0.82   15.25 ± 0.38  18.43 ± 0.66     18.43 ± 0.63
FedAvg + local fine-tune                  13.84 ± 0.31   14.24 ± 0.35  14.15 ± 0.74     18.96 ± 0.69
Centralized (v1 prep)                     14.95 ± 0.57   16.93 ± 0.48  16.01 ± 0.65     29.21 ± 1.33
FedAvg (v1 prep)                          26.03 ± 7.51  31.28 ± 10.39  25.64 ± 9.91     36.32 ± 5.59
Naive (always predict mean training RUL)         40.93          43.89         40.20            43.26
```

## Own test set

```
factory                          FD001         FD002         FD003
setting                                                           
Centralized               13.17 ± 0.37  14.10 ± 0.23  16.22 ± 0.54
FedAvg                    14.10 ± 0.73  14.99 ± 0.30  19.50 ± 1.36
FedAvg + local fine-tune  13.84 ± 0.31  14.24 ± 0.35  14.15 ± 0.74
FedProx                   14.18 ± 0.82  15.25 ± 0.38  18.43 ± 0.66
Local-only (own model)    14.81 ± 0.67  14.52 ± 0.75  15.35 ± 1.22
```

## Tests

```
                                        comparison factory  n   mean_A   mean_B     diff  t-test p  Wilcoxon p  TOST ±2.0 p
0                          FedAvg  vs  Centralized   FD004  5  18.9628  17.4998   1.4630    0.0524      0.0625       0.1864
1                              FedAvg  vs  FedProx   FD004  5  18.9628  18.4255   0.5373    0.2951      0.4375       0.0153
2                     FedAvg  vs  Local-only FD003   FD004  5  18.9628  25.0956  -6.1328    0.0008      0.0625       0.9982
3                     FedAvg  vs  FedAvg (v1 prep)   FD004  5  18.9628  36.3231 -17.3603    0.0028      0.0625       0.9978
4           Centralized  vs  Centralized (v1 prep)   FD004  5  17.4998  29.2100 -11.7102    0.0001      0.0625       0.9999
5                     FedAvg  vs  Local-only FD001   FD001  5  14.0991  14.8058  -0.7067    0.0333      0.0625       0.0022
6   FedAvg + local fine-tune  vs  Local-only FD001   FD001  5  13.8377  14.8058  -0.9681    0.0100      0.0625       0.0040
7                     FedAvg  vs  Local-only FD002   FD002  5  14.9884  14.5206   0.4678    0.3185      0.4375       0.0102
8   FedAvg + local fine-tune  vs  Local-only FD002   FD002  5  14.2443  14.5206  -0.2763    0.4590      0.8125       0.0035
9                     FedAvg  vs  Local-only FD003   FD003  5  19.5020  15.3491   4.1529    0.0033      0.0625       0.9843
10  FedAvg + local fine-tune  vs  Local-only FD003   FD003  5  14.1541  15.3491  -1.1950    0.1712      0.3125       0.1624
```

## v1 vs v2

```
         model v1 report (3 seeds)  v2 (5 seeds)  change
0  Centralized        33.52 ± 0.81  17.50 ± 0.84  -16.02
1       FedAvg        33.27 ± 1.00  18.96 ± 0.69  -14.31
2      FedProx        33.05 ± 0.39  18.43 ± 0.63  -14.62
```

## Subsets

```
                      mean   std
k factories                     
1 FD001              26.25  1.93
  FD002              26.25  0.82
  FD003              23.85  0.33
2 FD001+FD002        23.04  1.37
  FD001+FD003        21.78  0.01
  FD002+FD003        19.53  0.22
3 FD001+FD002+FD003  19.36  0.92
```

## DP

```
       RMSE_mean  RMSE_std  epsilon_median  rounds
sigma                                             
0.01       19.89      3.95        89526.29    17.5
0.1        28.39      2.87         1655.16    28.0
0.3        48.06      3.67          167.84    18.0
1.0        73.20     16.03           18.90     9.0
no DP      19.36      0.92             inf     NaN
```

## Faithfulness

```
                 sensors removed  mean |change in predicted RUL|
0  top-3 by integrated gradients                       22.440001
1      top-3 by gradient x input                       21.680000
2               3 random sensors                        8.870000
```

## Key numbers

```
                                                             value
held-out RMSE FedAvg                                  18.96 ± 0.69
held-out RMSE Centralized                             17.50 ± 0.84
held-out RMSE best local (Local-only FD003)           25.10 ± 1.71
held-out RMSE FedAvg (v1 prep)                        36.32 ± 5.59
held-out RMSE 5-model FedAvg ensemble                        18.39
FD001 own RMSE: local / FedAvg / FedAvg+FT   14.81 / 14.10 / 13.84
FD002 own RMSE: local / FedAvg / FedAvg+FT   14.52 / 14.99 / 14.24
FD003 own RMSE: local / FedAvg / FedAvg+FT   15.35 / 19.50 / 14.15
```

## Azure

```
                  heldout_PRAUC        heldout_F1        home_PRAUC       
                           mean    std       mean    std       mean    std
setting                                                                   
Centralized               0.966  0.020      0.949  0.005      0.996  0.000
FedAvg                    0.982  0.007      0.941  0.004      0.995  0.000
FedProx                   0.950  0.016      0.930  0.006      0.993  0.000
Local-only model1         0.926  0.012      0.899  0.003      0.995  0.000
Local-only model2         0.903  0.009      0.915  0.002      0.991  0.008
Local-only model3         0.990  0.004      0.953  0.018      0.996  0.001
```

