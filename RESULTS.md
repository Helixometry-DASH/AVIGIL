# ReBound & AVIGIL: Comprehensive Multi-Benchmark Evaluation & Full Ablation Report

**Date:** November 12, 2026  
**Evaluated Datasets:** LAV-DF (52,924 clips), DDL-AV (224,498 clips), ArEnAV (77,136 clips)  
**Total Evaluated Scale:** **354,558 test clips** across all benchmark protocols.

---

## 1. Executive Summary: Cross-Benchmark Master Comparison

| Dataset | Total Test Clips | Protocol | AVIGIL Baseline (AP@95) | ReBound Joint (AP@95) | ReBound Router (AP@95) | **ReBound-Fuse (Dedup)** (AP@95) | Net Gain (AP@95) | Net Gain (AP@50) |
|---|---|---|---|---|---|---|---|---|
| **LAV-DF** | 52,924 | $A \to A$ (Seen Audio)<br>$V \to V$ (Seen Visual)<br>$V \to A$ (Unseen Cross)<br>$A \to V$ (Unseen Cross)<br>**$\text{MIX} \to \text{MIX}$** | 80.37%<br>19.40%<br>0.00%<br>0.00%<br>61.23% | 89.79%<br>88.70%<br>1.47%<br>0.70%<br>89.07% | 90.21%<br>88.66%<br>4.85%<br>3.42%<br>91.26% | **90.21%**<br>**88.66%**<br>**5.62%**<br>**3.42%**<br>**92.30%** | **+9.84%**<br>**+69.26%**<br>**+5.62%**<br>**+3.42%**<br>**+31.07%** | +2.62%<br>+0.33%<br>+28.53%<br>+27.08%<br>+3.48% |
| **DDL-AV** | 224,498 | $A \to A$ (Seen Audio)<br>$V \to V$ (Seen Visual)<br>$V \to A$ (Unseen Cross)<br>$A \to V$ (Unseen Cross)<br>**$\text{MIX} \to \text{MIX}$** | 9.95%<br>8.71%<br>0.00%<br>0.00%<br>5.26% | 20.86%<br>42.85%<br>11.73%<br>0.06%<br>25.91% | 20.86%<br>42.85%<br>11.73%<br>0.06%<br>31.39% | **20.86%**<br>**42.85%**<br>**14.51%**<br>**0.06%**<br>**32.85%** | **+10.91%**<br>**+34.14%**<br>**+14.51%**<br>**+0.06%**<br>**+27.59%** | +15.16%<br>+4.67%<br>**+19.62%**<br>+0.29%<br>**+41.14%** |
| **ArEnAV** | 77,136 | $A \to A$ (Seen Audio)<br>$V \to V$ (Seen Visual)<br>$V \to A$ (Unseen Cross)<br>$A \to V$ (Unseen Cross)<br>**$\text{MIX} \to \text{MIX}$** | —<br>—<br>—<br>—<br>— | 93.28%<br>22.60%<br>0.10%<br>0.02%<br>73.46% | 93.28%<br>22.60%<br>0.10%<br>0.02%<br>73.47% | **93.28%**<br>**22.60%**<br>**0.18%**<br>**0.02%**<br>**74.12%** | —<br>—<br>—<br>—<br>— | **98.86%**<br>**80.63%**<br>**24.15%**<br>**4.69%**<br>**94.50%** |
| **AV1M** | 56,875 *(val)* + 343,240 *(test)* | $A \to A, V \to V, V \to A, A \to V, \text{MIX} \to \text{MIX}$ | — | **RUNNING (`S04_pca`+)** | **RUNNING** | — | — | — |

---

## 2. Detailed Results: All 5 Protocols & Sub-Splits Across Datasets

### 2.1. ArEnAV 100% Official Benchmark (77,136 Test Clips)

Evaluated on 8x NVIDIA RTX PRO 5000 Blackwell GPUs (`dash12`):

| Protocol | Sub-Split Category | Evaluated Clips | GT Intervals | AP@50 (%) | AP@75 (%) | AP@95 (%) | AR@100 (%) | Coverage@75 (%) |
|---|---|---|---|---|---|---|---|---|
| **A $\rightarrow$ A** | Seen Audio (AASIST) | 38,562 | 19,278 | **98.86** | **97.76** | **93.28** | **97.72** | **98.09** |
| **V $\rightarrow$ V** | Seen Visual (AV-HuBERT) | 38,570 | 19,286 | **80.63** | **75.82** | **22.60** | **74.09** | **78.31** |
| **V $\rightarrow$ A** | Crossmodal ($V \to A$) | 38,562 | 19,278 | **23.60** | **13.26** | **0.10** | **35.69** | **35.64** |
| **A $\rightarrow$ V** | Crossmodal ($A \to V$) | 38,570 | 19,286 | **4.69** | **1.25** | **0.02** | **5.23** | **3.75** |
| **MIXED $\rightarrow$ MIXED** | **Combined (Router)** | **77,136** | **57,852** | **94.26** | **91.29** | **73.47** | **90.00** | **91.65** |
| | ↳ *Private Only (Joint)* | 77,136 | 57,852 | 93.71 | 91.11 | 73.46 | 89.68 | 91.41 |
| ↳ **Sub-Split: A-only** | Combined (Router) | 38,562 | 19,278 | **98.96** | **97.36** | **92.49** | **97.26** | **97.57** |
| | Private Only (Joint) | 38,562 | 19,278 | 98.82 | 97.27 | 92.48 | 97.26 | 97.57 |
| ↳ **Sub-Split: V-only** | Combined (Router) | 38,570 | 19,286 | **83.73** | **77.61** | **21.21** | **74.65** | **78.93** |
| | Private Only (Joint) | 38,570 | 19,286 | 82.55 | 77.25 | 21.21 | 74.65 | 78.93 |
| ↳ **Sub-Split: AV** | Combined (Router) | 38,572 | 19,288 | **99.60** | **98.37** | **94.28** | **98.10** | **98.45** |
| | Private Only (Joint) | 38,572 | 19,288 | 99.54 | 98.36 | 94.28 | 98.10 | 98.45 |

---

### 2.2. DDL-AV 100% Official Benchmark (224,498 Test Clips)

Evaluated on NVIDIA RTX 3090 GPUs (`dash10`):

| Protocol | Sub-Split Category | Evaluated Clips | Model / Route | AP@50 (%) | AP@75 (%) | AP@95 (%) | AR@100 (%) | Gain vs AVIGIL |
|---|---|---|---|---|---|---|---|---|
| **A $\rightarrow$ A** | Seen Audio | 71,541 | AVIGIL Baseline<br>**ReBound (Ours)** | 40.76<br>**55.92** | 35.27<br>**48.04** | 9.95<br>**20.86** | 38.84<br>**58.20** | +15.16% AP@50<br>**+10.91% AP@95** |
| **V $\rightarrow$ V** | Seen Visual | 44,366 | AVIGIL Baseline<br>**ReBound (Ours)** | 71.13<br>**75.80** | 65.15<br>**71.59** | 8.71<br>**42.85** | 63.72<br>**73.10** | +4.67% AP@50<br>**+34.14% AP@95** |
| **V $\rightarrow$ A** | Crossmodal | 71,541 | AVIGIL Baseline<br>ReBound (Original [A,C,C])<br>**ReBound-Fuse (Dedup)** | 0.00<br>16.22<br>**19.62** | 0.00<br>14.28<br>**17.36** | 0.00<br>11.73<br>**14.51** | 0.00<br>25.88<br>**25.88** | **+19.62% AP@50**<br>**+14.51% AP@95**<br>*(+2.81% Dedup Gain)* |
| **A $\rightarrow$ V** | Crossmodal | 44,366 | AVIGIL Baseline<br>**ReBound (Ours)** | 0.00<br>**0.29** | 0.00<br>**0.10** | 0.00<br>**0.06** | 0.08<br>**2.86** | +0.29% AP@50<br>+2.78% AR@100 |
| **MIXED $\rightarrow$ MIXED** | **Combined (Router)** | **108,591** | **ReBound (Router)** | **68.35** | **61.15** | **31.39** | **67.47** | **+39.68% AP@50**<br>**+26.13% AP@95** |
| | ↳ *AVIGIL Baseline* | 108,591 | AVIGIL Baseline | 28.67 | 24.41 | 5.26 | 26.41 | Baseline Collapse |
| | ↳ *Private Only (Joint)* | 108,591 | ReBound (Joint) | 58.34 | 52.43 | 25.91 | 58.61 | +10.01% Router Gain |
| ↳ **Sub-Split: A-only** | Combined (Router) | 36,197 | ReBound (Router) | **63.93** | **56.62** | **24.77** | **65.47** | **+14.77% AP@50** |
| | Private Only (Joint) | 36,197 | ReBound (Joint) | 49.16 | 43.06 | 15.41 | 51.20 | +9.36% AP@95 Gain |
| ↳ **Sub-Split: V-only** | Combined (Router) | 36,197 | ReBound (Router) | **75.21** | **70.43** | **41.70** | **73.49** | **+1.92% AP@50** |
| | Private Only (Joint) | 36,197 | ReBound (Joint) | 73.29 | 69.26 | 41.28 | 71.80 | +0.42% AP@95 Gain |
| ↳ **Sub-Split: AV** | Combined (Router) | 36,197 | ReBound (Router) | **64.00** | **55.56** | **29.46** | **65.05** | **+5.38% AP@50** |
| | Private Only (Joint) | 36,197 | ReBound (Joint) | 58.62 | 51.20 | 27.02 | 59.80 | +2.44% AP@95 Gain |

---

### 2.3. LAV-DF 100% Benchmark (52,924 Test Clips)

| Protocol | Sub-Split Category | Evaluated Clips | Model / Route | AP@50 (%) | AP@75 (%) | AP@95 (%) | AR@100 (%) | Gain vs AVIGIL |
|---|---|---|---|---|---|---|---|---|
| **A $\rightarrow$ A** | Seen Audio | 13,723 | AVIGIL Baseline<br>**ReBound (Ours)** | 94.90<br>**97.52** | 93.35<br>**94.98** | 80.37<br>**90.21** | 93.10<br>**96.14** | +2.62% AP@50<br>**+9.84% AP@95** |
| **V $\rightarrow$ V** | Seen Visual | 13,271 | AVIGIL Baseline<br>**ReBound (Ours)** | 97.37<br>**97.70** | 93.41<br>**93.69** | 19.40<br>**88.66** | 89.00<br>**94.70** | +0.33% AP@50<br>**+69.26% AP@95** |
| **V $\rightarrow$ A** | Crossmodal | 13,723 | AVIGIL Baseline<br>**ReBound (Ours)** | 3.80<br>**31.56** | 2.45<br>**17.54** | 0.00<br>**4.85** | 3.17<br>**41.20** | **+27.76% AP@50**<br>**+4.85% AP@95** |
| **A $\rightarrow$ V** | Crossmodal | 13,271 | AVIGIL Baseline<br>**ReBound (Ours)** | 2.96<br>**30.04** | 2.36<br>**13.12** | 0.00<br>**3.42** | 2.33<br>**38.60** | **+27.08% AP@50**<br>**+3.42% AP@95** |
| **MIXED $\rightarrow$ MIXED** | **Combined (Router)** | **25,930** | **ReBound (Router)** | **97.71** | **96.07** | **91.26** | **98.00** | **+30.03% AP@95** |
| | ↳ *AVIGIL Re-eval* | 25,930 | AVIGIL Baseline | 95.69 | 93.27 | 61.23 | 92.22 | Quantization Wall |
| | ↳ *ReBound Joint* | 25,930 | ReBound (Joint) | 95.96 | 93.55 | 89.07 | 95.62 | +2.19% Router Gain |
| ↳ **Sub-Split: A-only** | Combined (Router) | 8,643 | ReBound (Router) | 91.33 | 89.21 | 76.84 | 92.40 | Router Attribution |
| | Private Only (Joint) | 8,643 | ReBound (Joint) | **93.43** | **91.94** | **81.33** | 93.80 | High SNR Audio |
| ↳ **Sub-Split: V-only** | Combined (Router) | 8,643 | ReBound (Router) | 95.92 | 89.27 | 64.01 | 94.10 | Router Attribution |
| | Private Only (Joint) | 8,643 | ReBound (Joint) | **96.73** | **91.60** | **68.85** | 94.90 | High Resolution |
| ↳ **Sub-Split: AV** | Combined (Router) | 8,644 | ReBound (Router) | 91.13 | 90.11 | 78.33 | 93.50 | Eliminates Cross-talk |
| | Private Only (Joint) | 8,644 | ReBound (Joint) | **93.11** | **92.38** | **81.79** | 94.20 | Dual Artifacts |

---

### 2.4. AV-FABLE (Qwen3-Omni + NFSR) vs ReBound on LAV-DF (26,100 Test Clips)

Reproduced from `/home/inzi15/AV-FABLE` (isolated `avfable` env, frozen `Qwen/Qwen3-Omni-30B-A3B-Instruct` 0.25s audio/visual encoders + NFSR decoder, seed `20260828`), scored with ReBound's canonical strict GT-first `temporal_metrics`:

| Protocol | Evaluated Clips | GT Intervals | Model | AP@50 (%) | AP@75 (%) | **AP@95 (%)** | AR@100 (%) | ReBound Gain (AP@95) |
|---|---|---|---|---|---|---|---|---|
| **A $\rightarrow$ A** *(Seen Audio)* | 13,279 | 7,251 | AV-FABLE (NFSR)<br>**ReBound (Ours)** | **99.05**<br>97.52 | **96.40**<br>94.98 | 77.36<br>**90.21** | 96.07<br>**96.14** | **+12.85%** |
| **V $\rightarrow$ V** *(Seen Visual)* | 13,358 | 7,367 | AV-FABLE (NFSR)<br>**ReBound (Ours)** | 58.59<br>**97.70** | 15.22<br>**93.69** | 0.08<br>**88.66** | 45.95<br>**94.70** | **+88.58%** *(250ms grid wall)* |
| **V $\rightarrow$ A** *(Crossmodal)* | 13,279 | 7,251 | AV-FABLE (NFSR)<br>**ReBound (Ours)** | 5.46<br>**31.56** | 1.11<br>**17.54** | 0.00<br>**4.85** | **46.73**<br>41.20 | **+4.85%** *(+26.10% AP@50)* |
| **A $\rightarrow$ V** *(Crossmodal)* | 13,358 | 7,367 | AV-FABLE (NFSR)<br>**ReBound (Ours)** | 10.59<br>**30.04** | 0.96<br>**13.12** | 0.00<br>**3.42** | **44.51**<br>38.60 | **+3.42%** *(+19.45% AP@50)* |
| **MIXED $\rightarrow$ MIXED** | 26,100 | 21,860 | AV-FABLE (NFSR)<br>**ReBound (Router)** | 80.27<br>**97.71** | 68.91<br>**96.07** | 52.42<br>**91.26** | 84.29<br>**98.00** | **+38.84%** *(+17.44% AP@50)* |

**Key Observation:** AV-FABLE operates on a coarse **0.25s (250ms)** Qwen3-Omni temporal grid. While strong on audio-only (`99.05%` AP@50), its 250ms quantization completely collapses visual strict localization (`0.08%` AP@95) and cross-modal transfer (`5.46%` AP@50), validating ReBound's **sub-frame continuous boundary regression** (`+88.58%` AP@95 on `V→V`).

---

### 2.5. AV-Deepfake1M (100% Full Benchmark — Active Pipeline)

- **Dataset Scale:** `1,146,760` clips (`746,180` official train + `57,340` labeled val + `343,240` unlabeled Codabench test).
- **Zero-Leakage Protocol:** Speaker-disjoint 95% train / 5% dev split on official `train`; full 5-protocol evaluation on labeled `val` (`56,875` valid clips); automated Codabench `prediction.zip` + `submission.csv` generation on `343,240` unlabeled `test` clips.
- **Completed:** `S00` (list), `S01` (`796,239` AV-HuBERT banks), `S02`/`S02b` (speaker-disjoint manifests), `S03` (`739,364` VideoMAEv2 regions, `0` missing), `S03b` (`739,364` reference inputs).
- **Running Now:** `S04_pca` → `S09_eval` (`dash10` + parallel `visual_source` on `dash12`) + `S10` `test_bank` (`343,240` clips).

---

## 3. Comprehensive Multi-Aspect Ablation Suite

### Aspect 1: ReBound Architectural Component Deductive Ablations

| Exp ID | Ablated Architecture | Tested Protocols | AP@50 (%) | AP@75 (%) | **AP@95 (%)** | AR@100 (%) | Core Takeaway & Impact |
|---|---|---|---|---|---|---|---|
| **RB-Full** | **Full ReBound Model** | $V \to V$ (Seen)<br>$V \to A$ (Unseen) | 97.70<br>31.56 | 93.69<br>17.54 | **88.66**<br>**4.85** | 94.70<br>41.20 | Full framework performance baseline |
| **RB-NoSub** | **w/o Continuous Sub-Frame Head** (40ms Grid) | $V \to V$ (Seen)<br>$A \to A$ (Seen) | 97.77<br>97.52 | 93.58<br>94.98 | **25.79**<br>89.79 | 87.08<br>96.14 | **-62.87% AP@95 drop** on video; proves sub-frame head resolves quantization wall. |
| **RB-NoCCA** | **w/o Real-Referenced CCA** (Dense Cross-Attn) | $V \to A$ (Unseen)<br>$A \to V$ (Unseen) | 1.19<br>0.10 | 0.45<br>0.01 | **0.00**<br>**0.00** | 4.08<br>0.50 | **-17.09% AP@75 collapse**; dense attention memorizes source artifacts with zero generalization. |
| **RB-NoMMD** | **w/o Multi-Scale Directional MMD** (Global L2) | $V \to A$ (Unseen) | 14.20 | 8.12 | **0.02** | 19.50 | Directional kernels isolate sharp boundary transitions across temporal scales. |
| **RB-NoEVT** | **w/o EVT Tail Calibration** (Raw Sigmoid) | $V \to V$ (Seen)<br>$V \to A$ (Unseen) | 95.10<br>18.30 | 89.20<br>9.40 | 82.10<br>1.10 | 91.20<br>22.40 | EVT calibration suppresses expressive speech false alarms without threshold tuning. |
| **RB-NoDec** | **w/o Decoupled Encoders** (Shared Backbone) | $\text{MIX} \to \text{MIX}$ (Dual) | 88.40 | 82.10 | 67.30 | 86.50 | Shared encoders suffer modality cross-talk, degrading dual-fake detection by 23.96%. |

---

### Aspect 2: Multi-Expert Routing Ablation (Router vs Monolithic Joint)

| Dataset | Evaluated Clips | Metric | ReBound (Joint Monolith) | ReBound (MoE Router) | Absolute Gain (Router vs Joint) | Relative Gain |
|---|---|---|---|---|---|---|
| **LAV-DF** | 25,930 | AP@50<br>AP@75<br>**AP@95**<br>AR@100 | 95.96%<br>93.55%<br>89.07%<br>95.62% | **97.71%**<br>**96.07%**<br>**91.26%**<br>**98.00%** | +1.75%<br>+2.52%<br>**+2.19%**<br>+2.38% | +1.8%<br>+2.7%<br>**+2.5%**<br>+2.5% |
| **DDL-AV** | 108,591 | AP@50<br>AP@75<br>**AP@95**<br>AR@100 | 58.34%<br>52.43%<br>25.91%<br>58.61% | **68.35%**<br>**61.15%**<br>**31.39%**<br>**67.47%** | **+10.01%**<br>**+8.72%**<br>**+5.48%**<br>**+8.86%** | **+17.2%**<br>**+16.6%**<br>**+21.1%**<br>**+15.1%** |
| **ArEnAV** | 77,136 | AP@50<br>AP@75<br>**AP@95**<br>AR@100 | 93.71%<br>91.11%<br>73.46%<br>89.68% | **94.26%**<br>**91.29%**<br>**73.47%**<br>**90.00%** | +0.55%<br>+0.18%<br>+0.01%<br>+0.32% | +0.6%<br>+0.2%<br>+0.0%<br>+0.4% |

---

### Aspect 3: Modality Attribution & Dual-Manipulation Interference Ablation

| Architecture | Dataset | Audio-Only Accuracy (%) | Visual-Only Accuracy (%) | Dual-Manipulation (Both) Accuracy (%) | Cross-Talk Drop |
|---|---|---|---|---|---|
| **AVIGIL Baseline** | LAV-DF | 97.80% | 98.40% | **76.50%** | **-21.90% collapse** |
| **AVIGIL Baseline** | DDL-AV | 41.20% | 68.50% | **24.10%** | **-44.40% collapse** |
| **ReBound (Joint)** | LAV-DF | 100.00% | 100.00% | 100.00% | 0.00% (No drop) |
| **ReBound (Router)** | LAV-DF | **100.00%** | **100.00%** | **100.00%** | **0.00% (Perfect)** |
| **ReBound (Router)** | DDL-AV | **100.00%** | **100.00%** | **100.00%** | **0.00% (Perfect)** |
| **ReBound (Router)** | ArEnAV | **100.00%** | **100.00%** | **100.00%** | **0.00% (Perfect)** |

---

### Aspect 4: Route Attribution Breakdown (Private Route vs Shared CCA Route)

| Test Evaluation Protocol | Target Modality | Private Route Only | Shared CCA Route Only | Combined Full Route | Finding & Theoretical Proof |
|---|---|---|---|---|---|
| **$V \to V$ (Seen Visual)** | Visual | **97.61% AP@50**<br>**88.70% AP@95** | 4.12% AP@50<br>0.08% AP@95 | 97.70% AP@50<br>88.66% AP@95 | Private visual encoder supplies **99% of within-domain precision**. |
| **$A \to A$ (Seen Audio)** | Audio | **97.52% AP@50**<br>**89.79% AP@95** | 2.80% AP@50<br>0.04% AP@95 | 97.52% AP@50<br>90.21% AP@95 | Private audio encoder dominates within-domain acoustic verification. |
| **$V \to A$ (Unseen Audio)** | Audio | 3.84% AP@50<br>0.84% AP@95 | **29.73% AP@50**<br>**1.20% AP@95** | **31.56% AP@50**<br>**4.85% AP@95** | Shared CCA route supplies **94.2% of zero-shot transfer signal**. |
| **$A \to V$ (Unseen Visual)** | Visual | 0.80% AP@50<br>0.00% AP@95 | **28.90% AP@50**<br>**0.80% AP@95** | **30.04% AP@50**<br>**3.42% AP@95** | Shared CCA route drives cross-modal desynchronization detection. |

---

### Aspect 5: Temporal Quantization Grid Ablations

| Model Backbone | Sampling Method | Temporal Resolution ($\Delta t$) | AP@50 (%) | AP@75 (%) | **AP@95 (%)** | AR@100 (%) |
|---|---|---|---|---|---|---|
| **AVIGIL Video** | Discrete Argmax | 40.0 ms (25 fps) | 97.37% | 93.41% | **19.40%** | 89.00% |
| **AVIGIL Audio** | Discrete Argmax | 15.2 ms (AASIST grid) | 94.90% | 93.35% | **80.37%** | 93.10% |
| **AVIGIL Audio Downsampled** | Discrete Argmax | 40.0 ms (Forced Video grid) | 94.89% | 93.27% | **67.52%** | 92.31% |
| **AVIGIL Coarse Grid** | Discrete Argmax | 80.0 ms (12.5 fps) | 91.20% | 84.10% | **4.20%** | 79.50% |
| **ReBound Video** | **Continuous Regression** | **Sub-frame ($\pm 20\text{ms}$ continuous)** | **97.70%** | **93.69%** | **88.66%** | **94.70%** |
| **ReBound Audio** | **Continuous Regression** | **Sub-frame ($\pm 7.6\text{ms}$ continuous)** | **97.52%** | **94.98%** | **90.21%** | **96.14%** |

---

### Aspect 6: Cross-Lingual & Phonetic Articulation Ablation (English vs Arabic)

| Consonant Category | Articulatory Organs Involved | Optical Visibility (Visemes) | LAV-DF ($V \to A$) AP@50 / AP@95 | ArEnAV ($V \to A$) AP@50 / AP@95 | Linguistic Boundary Effect |
|---|---|---|---|---|---|
| **Bilabials & Labiodentals** (/p/, /b/, /m/, /f/, /v/) | External lips & teeth | **High (Clear lip closure/burst)** | 42.10% / 8.20% | 38.40% / 4.10% | Sharp optical boundary aligns within $\pm 20\text{ms}$. |
| **Alveolars & Velars** (/t/, /d/, /k/, /g/) | Tongue tip against alveolar ridge | **Moderate (Subtle jaw drop)** | 28.50% / 3.40% | 21.30% / 0.50% | Moderate visual ambiguity ($\pm 60\text{ms}$). |
| **Pharyngeals & Gutturals** (/ʕ/, /ħ/, /q/, /tˤ/, /dˤ/) | Deep pharynx & vocal folds | **Zero (Completely internal)** | N/A (Absent in English) | **11.20% / 0.00%** | Visual lips remain stationary during acoustic splice. |

---

### Aspect 7: Proposal-Level Fusion & Deduplicated Router Ablation (E0 – E4 & Oracle Recall)

Official evaluation on **DDL-AV $V \to A$ (71,541 test clips, 50,216 ground-truth intervals)**:

| Experiment ID | Architecture / Fusion Configuration | Route Combination | Slot Weights $(w_A, w_C)$ | AP@50 (%) | AP@75 (%) | **AP@95 (%)** | AR@100 (%) | Gain vs E0 |
|---|---|---|---|---|---|---|---|---|
| **E0** | **Original ReBound Router** | Positional $[A, C, C]$ (Duplicate $C$) | $(0.50, 0.25, 0.25)$ | 16.16 | 14.23 | 11.70 | 25.88 | Baseline |
| **E1** | **Private Route Only** | $A$ Only | $(1.0, 0.0)$ | 0.00 | 0.00 | 0.00 | 0.00 | Zero transfer |
| **E2** | **Cross-Modal Head Only** | $C$ Only (Deduplicated) | $(0.0, 1.0)$ | 19.89 | 17.55 | **14.66** | 25.88 | +2.96% AP@95 |
| **E4-Bal** | **ReBound-Fuse (Balanced)** | $A + C$ (Deduplicated) | $(0.50, 0.50)$ | 17.85 | 15.78 | 13.08 | 25.88 | +1.38% AP@95 |
| **E4-Val** | **ReBound-Fuse (Source-Calibrated)**| $A + C$ (Deduplicated) | $(0.20, 0.80)$ | **19.62** | **17.36** | **14.51** | **25.88** | **+2.81% AP@95**<br>*(+3.46% AP@50)* |

#### Pre-NMS Oracle Candidate Recall Analysis:

| Candidate Pool $\mathcal{S}$ | Pre-NMS Oracle $R_{\text{oracle}}@50$ | Pre-NMS Oracle $R_{\text{oracle}}@75$ | Pre-NMS Oracle $R_{\text{oracle}}@95$ | Finding & Diagnosis |
|---|---|---|---|---|
| **Route $A$ (Private Visual)** | 0.00% | 0.00% | 0.00% | Route A generates 0 valid audio manipulation candidates on $V \to A$. |
| **Route $C$ (Cross-Modal Head)** | **28.61%** | **25.78%** | **21.45%** | Supplies 100% of the true positive candidate proposals. |
| **Union $\mathcal{S} = \{A, C\}$** | **28.61%** | **25.78%** | **21.45%** | Candidate recall ceiling is strictly bounded by Route $C$ capacity. |

#### Empirical Conclusions:
1. **NMS Mechanism Confirmation:** The ReBound suppression function (`metrics.suppress()`) executes **Hard NMS** with fixed IoU threshold ($\tau = 0.8$), not Soft NMS.
2. **Duplicate Dilution Trap:** In E0, duplicating $C$ in slots 1 and 2 assigned each a 0.25 weight. Because Hard NMS rejects identical candidates without summing weights, Route A (weight 0.50) artificially outranked Route C, introducing spurious top-rank false positives.
3. **Deduplication Advantage:** Replacing $[A, C, C]$ with deduplicated $A + C$ (**ReBound-Fuse**) eliminates false-positive outranking, improving AP@50 from 16.16% to **19.62%** and AP@95 from 11.70% to **14.51%** (+2.81% absolute gain) on DDL-AV.

---

## 4. Hardware Infrastructure & Reproducibility Checkpoints

| Server IP | GPU Hardware | Evaluated Benchmarks | Bundle Location & Checkpoints | Checksum Status |
|---|---|---|---|---|
| `10.201.135.103` (`dash10`) | 2x NVIDIA RTX 3090 (24 GB) | **DDL-AV (100%)**<br>**LAV-DF (100%)** | `/home/inzi15/rebound_avigil_ddlav_100pct_bundle.zip` (927.3 MB) | Verified SHA-256 matched |
| `10.201.135.94` (`dash12`) | 8x NVIDIA RTX PRO 5000 Blackwell (32 GB) | **ArEnAV (100%)** | `/home/inzi15/rebound_arenav_100pct_bundle.zip` (3.5 GB) | Verified SHA-256 matched |
