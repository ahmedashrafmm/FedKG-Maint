# FedKG-Maint v2 — Results Report

**Federated, privacy-preserving predictive maintenance with knowledge-graph-grounded LLM explanations**

| | |
|---|---|
| **Author** | Ahmed Ashraf Mohamed |
| **Data** | NASA C-MAPSS (FD001–FD004); Microsoft Azure Predictive Maintenance |
| **Code** | [`notebooks/FedKG_Maint_v2.ipynb`](../notebooks/FedKG_Maint_v2.ipynb) — one self-contained notebook, every output included |
| **Raw results** | [`results/v2/`](../results/v2/) |
| **Compute** | Single consumer GPU (RTX 3050, 6 GB); the full notebook runs in about 1 h 40 min |
| **LLMs** | Generator: `openai/gpt-oss-120b`; judge: `qwen/qwen3.8-27b` (both via the Groq API) |

---

## Summary

Three factories (C-MAPSS FD001–FD003) jointly train one remaining-useful-life (RUL) model with federated learning, sharing only model updates. FD004 (six operating conditions, two fault modes) is a **new factory that never trains**: it is used only for evaluation.

| | v1 report | **v2 (this report)** |
|---|---|---|
| Held-out FD004 RMSE, FedAvg | 33.27 ± 1.00 | **18.96 ± 0.69** |
| Held-out FD004 RMSE, centralized | 33.52 ± 0.81 | **17.50 ± 0.84** |
| Does every factory gain from joining? | No (federated model worse at home) | **Yes**, with a local fine-tune |
| Privacy guarantee | None reported | Formal ε (RDP accountant) |
| Unsupported claims in LLM explanations | 87 % → 39 % with KG | **72 % → 1 %** with KG, **0 %** constrained |

Key findings:

1. **Per-operating-condition normalisation roughly halved the error on the new factory** (FedAvg 36.3 → 19.0 with identical training code). Always predicting the average RUL scores 43.3.
2. **Federated learning clearly beats training alone.** On FD004, FedAvg (19.0) beats the best single-factory model (25.1, p < 0.001) and comes within about 1.5 RMSE of centralized training on pooled data (17.5).
3. **With a short local fine-tune, every factory does at least as well as with its own model**: FD001 13.8 vs 14.8, FD002 14.2 vs 14.5, FD003 14.2 vs 15.3.
4. **FedProx and FedAvg are statistically equivalent** (within ±2 RMSE, TOST p = 0.015).
5. **With three clients, client-level differential privacy cannot give a meaningful guarantee at useful accuracy.** ε ≈ 19 costs about 54 RMSE points.
6. **Knowledge-graph grounding almost eliminates unsupported claims** (72 % → 1 %, p = 0.0005). The sensor attributions passed to the LLM are faithful to the model (deletion test p ≈ 10⁻²⁸).
7. **Compared with the published C-MAPSS literature**, in-domain accuracy is competitive with strong LSTM/CNN papers. The FD004 result, obtained with **no FD004 labels**, falls in the range of models trained directly on FD004.

---

## 1. Problem and research questions

Machines fail rarely, so one factory seldom has enough failures to train a reliable model, and factories cannot pool raw sensor data. Factories also differ in machines, operating conditions and fault modes (non-IID data), and engineers need to know *why* a failure is predicted.

- **RQ1:** Does federated learning close the gap between local-only and centralized training, and does it generalise to a new factory?
- **RQ2:** Which strategy copes best with heterogeneity: FedAvg, FedProx or a personalised method?
- **RQ3:** What accuracy is lost at different privacy levels, and what can still leak?
- **RQ4:** Does knowledge-graph grounding make LLM explanations more faithful?

## 2. What changed from v1

| # | Change | Why |
|---|---|---|
| 1 | Sensors normalised **per operating condition** inside each factory. Conditions are found from the factory's own operating settings: no labels, nothing shared. | v1 used one mean/std per factory. In FD002/FD004 the six operating regimes dominate the sensors, so the same value meant different physical states at different factories. |
| 2 | **Validation split** (15 % of each factory's engines) with early stopping | v1 had no validation set, and the number of rounds/epochs was arbitrary. Nothing is now tuned on the held-out factory. |
| 3 | Centralized baseline keeps **one Adam optimiser** and gets the **same epoch budget** as federated training | v1 reset the optimiser every epoch, which handicapped the upper bound. |
| 4 | **Personalisation**: FedAvg followed by a local fine-tune | In v1 the shared model was worse than each factory's own model, so no factory had a reason to join. |
| 5 | **5 seeds**, paired t-test, Wilcoxon and **TOST** equivalence test | v1 used 3 seeds (1 for some tables), and a t-test cannot show equivalence. |
| 6 | **DP noise calibrated to the size-weighted average** (sensitivity = largest weight × C) and **ε via an RDP accountant** | v1 added noise for C/n, 1.62× too little, and reported no ε. |
| 7 | Integrated-gradients attribution, **deletion (faithfulness) test**, ensemble confidence, a **judge from a different model family**, and a **constrained** grounded variant | In v1 the generator graded its own output, and attribution named the same three sensors for almost every engine. |

## 3. Experimental setup

| Item | Choice |
|---|---|
| Factories | FD001, FD002, FD003 train; **FD004 held out** (evaluation only) |
| Inputs | 14 informative sensors; the 3 operating settings are used only to find the operating condition; 30-cycle windows |
| Target | RUL capped at 125 cycles; test = last window of each engine (true test RUL also capped at 125, as in v1 and most papers) |
| Model | 2-layer LSTM, hidden 64, 55,873 parameters (0.22 MB) |
| Federated training | 2 local epochs per round, Adam (lr 1e-3), batch 128, size-weighted averaging, up to 60 rounds, early stopping on validation RMSE (patience 8 rounds) |
| Centralized / local | Up to 120 epochs (same budget: 1 round = 2 epochs), early stopping (patience 16 epochs) |
| FedProx | μ chosen on validation from {0.01, 0.1, 1.0} → **μ = 1.0** |
| Personalisation | Fine-tune the final FedAvg model locally (lr 3e-4, early stopping on the factory's own validation engines) |
| Seeds | 5 for the main comparison; 2 for the subset and DP studies |
| Metrics | RMSE (headline) and the asymmetric NASA score |

![Per-condition normalisation](../results/v2/normalisation_example.png)

*Figure 1. One FD002 engine's sensor s11. Raw values and v1 normalisation are dominated by jumps between operating conditions; per-condition normalisation reveals the degradation trend.*

## 4. Results — RUL prediction (C-MAPSS)

### 4.1 Every model on every factory

Test RMSE, mean ± std over 5 seeds (lower is better).

| Model | FD001 | FD002 | FD003 | **FD004 (held out)** |
|---|---|---|---|---|
| Local-only FD001 | 14.81 ± 0.67 | 20.77 ± 2.22 | 24.52 ± 1.48 | 26.19 ± 1.16 |
| Local-only FD002 | 15.09 ± 1.08 | 14.52 ± 0.75 | 26.93 ± 1.84 | 25.95 ± 1.54 |
| Local-only FD003 | 22.35 ± 2.61 | 31.65 ± 1.54 | 15.35 ± 1.22 | 25.10 ± 1.71 |
| Centralized (upper bound) | **13.17 ± 0.37** | **14.10 ± 0.23** | 16.22 ± 0.54 | **17.50 ± 0.84** |
| FedAvg | 14.10 ± 0.73 | 14.99 ± 0.30 | 19.50 ± 1.36 | 18.96 ± 0.69 |
| FedProx (μ = 1.0) | 14.18 ± 0.82 | 15.25 ± 0.38 | 18.43 ± 0.66 | 18.43 ± 0.63 |
| **FedAvg + local fine-tune** | 13.84 ± 0.31 | 14.24 ± 0.35 | **14.15 ± 0.74** | 18.96 ± 0.69 ¹ |
| Centralized, v1 preprocessing | 14.95 ± 0.57 | 16.93 ± 0.48 | 16.01 ± 0.65 | 29.21 ± 1.33 |
| FedAvg, v1 preprocessing | 26.03 ± 7.51 | 31.28 ± 10.39 | 25.64 ± 9.91 | 36.32 ± 5.59 |
| Naive (always predict the mean training RUL) | 40.93 | 43.89 | 40.20 | 43.26 |

¹ A new factory has no labels to fine-tune on, so it uses the global FedAvg model.

![Held-out RMSE](../results/v2/heldout_rmse.png)

*Figure 2. Held-out FD004 RMSE per model (mean ± std over 5 seeds); dashed line = v1 FedAvg.*

### 4.2 RQ1 — Does federation help?

| Comparison on FD004 | Mean A | Mean B | Diff | t-test p | TOST ±2 p |
|---|---|---|---|---|---|
| FedAvg vs centralized | 18.96 | 17.50 | +1.46 | 0.052 | 0.19 |
| FedAvg vs best local model (FD003) | 18.96 | 25.10 | −6.13 | **0.0008** | — |
| FedAvg vs FedAvg with v1 preprocessing | 18.96 | 36.32 | −17.36 | **0.003** | — |
| Centralized vs centralized with v1 preprocessing | 17.50 | 29.21 | −11.71 | **0.0001** | — |

- **Federation strongly beats training alone on a new factory** (−6.1 RMSE).
- FedAvg is **close to** centralized training (gap 1.5) but **not proven equivalent** within ±2 (TOST p = 0.19). The accurate wording is "close to centralized", not "equal".
- **More, and more diverse, factories help** (Table 4.3). The best pair is FD002 + FD003, which together cover both properties of FD004: multiple operating conditions and the fan fault.

### 4.3 Which and how many factories (FedAvg, held-out RMSE, 2 seeds)

| Training factories | RMSE |
|---|---|
| FD001 | 26.25 ± 1.93 |
| FD002 | 26.25 ± 0.82 |
| FD003 | 23.85 ± 0.33 |
| FD001 + FD002 | 23.04 ± 1.37 |
| FD001 + FD003 | 21.78 ± 0.01 |
| FD002 + FD003 | 19.53 ± 0.22 |
| **FD001 + FD002 + FD003** | **19.36 ± 0.92** |

In v1, FD001 + FD003 scored 59.5, worse than either factory alone. After per-condition normalisation it is 21.8: the "negative transfer" in v1 was caused by inconsistent normalisation across factories.

### 4.4 RQ2 — Does joining pay off for each factory?

RMSE on each factory's **own** test set.

| Model | FD001 | FD002 | FD003 |
|---|---|---|---|
| Local-only (own model) | 14.81 ± 0.67 | 14.52 ± 0.75 | 15.35 ± 1.22 |
| FedAvg | 14.10 ± 0.73 | 14.99 ± 0.30 | 19.50 ± 1.36 |
| FedProx | 14.18 ± 0.82 | 15.25 ± 0.38 | 18.43 ± 0.66 |
| **FedAvg + local fine-tune** | **13.84 ± 0.31** | **14.24 ± 0.35** | **14.15 ± 0.74** |
| Centralized (reference) | 13.17 ± 0.37 | 14.10 ± 0.23 | 16.22 ± 0.54 |

- Plain FedAvg is significantly **worse** than FD003's own model on FD003 (19.5 vs 15.3, p = 0.003). FD003 is the only fan-fault training factory, and the size-weighted average leans towards FD002, which holds 54 % of the data.
- **After a local fine-tune, every factory beats or matches its own model**: FD001 −1.0 (p = 0.01), FD002 −0.3 (equivalent, TOST p = 0.004), FD003 −1.2. On FD003 the fine-tuned model also beats centralized training (14.2 vs 16.2).
- **FedProx vs FedAvg:** equivalent on the held-out factory (diff 0.5, TOST p = 0.015). FedProx helps FD003 a little (18.4 vs 19.5) but does not replace personalisation.

## 5. Comparison with published C-MAPSS results

Published numbers train and test on the **same** sub-dataset. Our FD001–FD003 numbers are comparable to them; our FD004 numbers are not, because the model never saw any FD004 data.

| Method | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| DCNN (Li et al., 2018) | 12.61 | 22.36 | 12.64 | 23.31 |
| BiLSTM (2018) | 13.65 | 23.18 | 13.74 | 24.86 |
| BiLSTM + attention (2021) | 13.78 | 15.94 | 14.36 | 16.96 |
| TCNN + Transformer (Wang et al.) | 12.31 | 15.35 | 12.32 | 18.35 |
| STAR hierarchical transformer (2024) | 10.61 | 13.47 | 10.71 | 15.87 |
| **Ours — centralized** | 13.17 | 14.10 | 16.22 | 17.50 * |
| **Ours — FedAvg + local fine-tune** | 13.84 | 14.24 | 14.15 | 18.96 * |
| Ours — v1 | 18.23 | 21.62 | 17.78 | 33.44 * |

\* Held-out factory: no FD004 data was used for training.

- **FD001: competitive** with the classic CNN/LSTM papers (12.3–13.8); behind the newest transformers (about 10.6).
- **FD002: near the state of the art.** 14.1–14.2, against 13.5 for the best reported and 22–23 for the older CNN/LSTM baselines, thanks to per-condition normalisation.
- **FD003: the weakest subset** (14.2–16.2 against 10.7–12.6), consistent with the fan-fault factory being underserved by the shared model.
- **FD004: strong.** 17.5–19.0 on an **unseen** factory falls inside the range of models trained directly on FD004 (15.9–24.9) and beats the in-domain DCNN and BiLSTM.
- Our numbers are **means over 5 seeds**; many papers report a single best run.
- Most federated C-MAPSS studies split one sub-dataset across clients. Here the factories are different sub-datasets and one is held out entirely, which is a harder, non-IID setting.

## 6. RQ3 — Privacy

Client-level differential privacy: each factory's update is clipped to L2 norm C = 3.32 (the median FedAvg update norm), and Gaussian noise with std σ · C · w_max (w_max = 0.542) is added to the size-weighted average. ε is computed with an RDP accountant for the number of rounds actually run (δ = 1e-5, no client subsampling). Held-out FD004, 2 seeds.

| Noise multiplier σ | RMSE | ε (δ = 1e-5) | Rounds |
|---|---|---|---|
| no DP | 19.36 ± 0.92 | ∞ | — |
| 0.01 | 19.89 ± 3.95 | ≈ 9.0 × 10⁴ | 17.5 |
| 0.1 | 28.39 ± 2.87 | ≈ 1.7 × 10³ | 28 |
| 0.3 | 48.06 ± 3.67 | ≈ 168 | 18 |
| 1.0 | 73.20 ± 16.03 | ≈ 19 | 9 |

![Privacy-utility trade-off](../results/v2/privacy_curve.png)

*Figure 3. Held-out RMSE against ε.*

- **v1's mechanism added 1.62× too little noise.** With size-weighted averaging, one client can move the average by up to w_max · C, not C/n. This is now fixed.
- Small noise keeps accuracy but gives **no meaningful protection** (ε in the thousands or more). A protective ε (about 19) destroys accuracy.
- **Conclusion:** with three clients, client-level DP is not a practical privacy tool. Meaningful guarantees need many more clients (so each client's share is small), client subsampling, or record-level DP-SGD inside each factory.

**What can still leak.** Model updates can reveal information about a factory's data (membership inference, gradient inversion); there is no secure aggregation. The shared graph schema and any shared graph would reveal a factory's components, fault modes and practices. The LLM is an external API, so predictions, influential sensors and graph facts leave the factory; a locally hosted model would close that channel.

## 7. Communication cost

| Quantity | Value |
|---|---|
| Model size | 0.22 MB |
| Per round (3 clients × download + upload) | 1.34 MB |
| Rounds actually run (early stopping, mean) | 11.2 |
| **Total per training run** | **≈ 15 MB** |
| Raw training data of the three factories, for comparison | 16.8 MB |

Early stopping cut communication from about 41 MB (30 fixed rounds in v1) to about 15 MB.

## 8. RQ4 — Knowledge graph and explanations

### 8.1 Knowledge graph

One graph per factory on a shared schema (Machine, Component, Sensor, FailureMode, MaintenanceAction; relations HAS_COMPONENT, MONITORED_BY, EXHIBITS, RESOLVED_BY), 26–29 nodes each. Sensor-to-component links come from the C-MAPSS documentation, and fault modes from the dataset description. The maintenance actions are **illustrative** domain knowledge. For the Azure data, a graph is **mined** from each factory's error and failure records (error codes that precede a failure type within 48 h).

### 8.2 Which sensors drove each prediction, and is that faithful?

| Attribution method | Distinct top-3 sensor sets (248 engines) | Share of the most common set |
|---|---|---|
| Gradient × input (v1) | 29 | 36.7 % |
| **Integrated gradients (v2)** | **61** | **13.3 %** |

| Sensors removed (set to the operating-point mean) | Mean change in predicted RUL |
|---|---|
| **Top-3 by integrated gradients** | **22.4 cycles** |
| Top-3 by gradient × input | 21.7 cycles |
| 3 random sensors | 8.9 cycles |

Removing the attributed sensors moves the prediction 2.5× more than removing random ones (Wilcoxon p ≈ 6.5 × 10⁻²⁹), so the sensors handed to the LLM really drive the model. Integrated gradients also gives more engine-specific explanations (61 vs 29 distinct sensor sets).

**Confidence signal.** The 5 FedAvg seed models form an ensemble. It lowers held-out RMSE from 20.01 (one model) to 18.39. Its disagreement correlates with the real error (Spearman ρ = 0.36, p = 3.6 × 10⁻⁹), so each explanation can report a "± cycles" spread and flag low-confidence predictions without any labels.

### 8.3 Explanation quality

Twelve held-out engines spread across the RUL range. Four explanation types, each judged by an LLM from a **different model family** (Qwen3) than the generator (GPT-OSS). The judge counts factual claims and how many are not supported by the prediction, the influential sensors and the retrieved graph facts.

| Explanation type | Claims per explanation | **Unsupported claims** | Words |
|---|---|---|---|
| Ungrounded LLM | 6.83 | **72 %** | 77 |
| Grounded LLM (graph facts in the prompt) | 5.50 | **1 %** | 59 |
| **Constrained grounded LLM** (chooses cause/action from the graph; text rendered) | 4.92 | **0 %** | 44 |
| Template (no LLM) | 6.33 | 0 % | 52 |

Ungrounded vs grounded: Wilcoxon p = 0.0005 (lower for all 12 engines). Grounded vs constrained: no significant difference (p = 1.0).

**Example (engine 30, predicted RUL 16 ± 2 cycles, top sensors BPR, T24, T50):**

> **Ungrounded** (5 of 7 claims unsupported): *"…the Blade-Pressure-Ratio (BPR s15) is rising and the temperatures at stations 24 (T24 s2) and 50 (T50 s4) are elevated, indicating compressor efficiency loss and turbine overheating… perform an immediate hot-section inspection…"* — misnames BPR (bypass ratio) and invents causes.
>
> **Grounded** (0 of 6 unsupported): *"…Since the fan is known to exhibit degradation and BPR monitors the fan, the likely cause is fan degradation… inspect fan blades for erosion or foreign-object damage and check fan balance."*
>
> **Constrained** (0 of 5 unsupported): *"Predicted RUL 16 ± 2 cycles (critical). Most influential sensors: BPR (s15), T24 (s2), T50 (s4). Possible cause: Fan degradation (evidence: Fan --MONITORED_BY--> BPR (s15); Fan --EXHIBITS--> Fan degradation). Recommended action: Inspect fan blades for erosion or foreign-object damage."*

Compared with v1 (87 % → 39 %), the grounded explanations are now almost fully supported. Contributing factors are the richer prompt (direction of influence, confidence spread), the more faithful attribution, and the independent judge.

## 9. Azure Predictive Maintenance — failure within the next 24 h

Factories = machine models; **model4 is held out**. Features: rolling telemetry statistics (3 h and 24 h), error counts in the last 24 h, and days since each component's last maintenance. Time split: train until July 2015, validate on August, test from September. MLP classifier with class weighting; model selection by validation PR-AUC. 2 seeds.

| Model | Held-out PR-AUC | Held-out F1 | Home-factory PR-AUC |
|---|---|---|---|
| Local-only model1 | 0.926 ± 0.012 | 0.899 ± 0.003 | 0.995 |
| Local-only model2 | 0.903 ± 0.009 | 0.915 ± 0.002 | 0.991 |
| Local-only model3 | 0.990 ± 0.004 | 0.953 ± 0.018 | 0.996 |
| Centralized | 0.966 ± 0.020 | 0.949 ± 0.005 | 0.996 |
| **FedAvg** | **0.982 ± 0.007** | 0.941 ± 0.004 | 0.995 |
| FedProx | 0.950 ± 0.016 | 0.930 ± 0.006 | 0.993 |

A random classifier scores PR-AUC 0.015 (the positive rate). FedAvg matches centralized training and beats two of the three local models on the new factory. However, every method reaches home PR-AUC ≈ 0.99: this synthetic dataset is close to saturated, so it confirms the pipeline works but cannot separate the methods. The C-MAPSS results carry the main conclusions.

## 10. Limitations

- **One held-out factory** (FD004). Rotating the held-out factory (leave-one-factory-out) would make the generalisation claim stronger.
- The DP and factory-subset studies use **2 seeds**; the main comparison uses 5.
- **Only three clients**, which limits both the heterogeneity study and the privacy analysis.
- The **maintenance actions** in the C-MAPSS graph are illustrative, not taken from a maintenance manual.
- The explanation judge is an LLM; **no human rating** yet. Only 12 engines were explained.
- Test RUL is **capped at 125**, as in v1 and most papers.
- Both centralized and federated training reach their best validation score early (about 3–10 epochs or rounds), then slowly overfit. Early stopping handles this, but a tuned learning rate or regularisation may help further.

## 11. Conclusions and next steps

Federated learning across three heterogeneous factories now produces a model that is **far better on a new factory than any factory's own model** (19.0 vs 25.1 RMSE). It is close to centralized training (17.5), and in-domain accuracy is competitive with the published literature. A short local fine-tune makes participation worthwhile for every factory. The single most important fix was **normalising sensors per operating condition**; the second was **validation-based early stopping** and a fair centralized baseline. Knowledge-graph grounding with a faithful attribution makes LLM explanations almost free of unsupported claims. With only three factories, client-level DP cannot provide a useful formal guarantee, and the report states this rather than claiming privacy for free.

**Next steps:**
1. A stronger backbone (a small Transformer or CNN-LSTM) to close the gap to state-of-the-art accuracy on FD001/FD003.
2. Leave-one-factory-out evaluation (each sub-dataset held out in turn).
3. More, smaller clients (engines split across 10–20 factories) for a controlled heterogeneity sweep and meaningful DP.
4. Record-level DP-SGD inside each factory, plus secure aggregation.
5. A locally hosted LLM, and a human rating of explanation usefulness by maintenance engineers.

---

*All numbers in this report are produced by [`notebooks/FedKG_Maint_v2.ipynb`](../notebooks/FedKG_Maint_v2.ipynb); raw per-seed results are in [`results/v2/`](../results/v2/). Literature values are taken from the cited papers' reported tables.*
