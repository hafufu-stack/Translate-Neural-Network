# Unified Verification Report: Per-Output Switch Rates, Top-8 MAC-Matched Sparsity, and Post-Hoc Module Grafting

- **Generated**: 2026-12-29 01:24:00
- **Runtime**: CPU-only (`torch 2.11.0+cu128`, `threads=12`, `task_seed=2026`)
- **Stage 0**: Per-output switch rate & preservation decomposition from Phase 1 (`n=10` ring pairs)
- **Stage 1**: Zero-tuning Fixed-`sigma=0.6` + Top-8 MAC-matched showdown (`384` active edges = `-83.0%` comm MACs vs dense `2,256` edges, `seeds 200..209`)
- **Stage 2**: Post-Hoc Module Grafting (`18 frozen A + 18 frozen B + 12 trainable C = 48`, constant port gains `IN=2.0 / OUT=3.0`, `yC`-only loss, `n=10` independent seeds, Full-625 & Few-Shot 125→OOD-500)

## Stage 0: Per-Output Target Switch Rate vs. Non-Target Preservation (`n = 10` Ring Pairs)

Separates whether `joint IIA = 0.000` means 'target output never switches' vs 'non-target output was broken':

| Arch & Condition | Role A: `outA` (Switch) / `outB` (Pres.) / `outC` / Joint | Role B: `outB` (Switch) / `outA` (Pres.) / `outC` / Joint | **AB Target Switch** (`p` vs Main) | AB Preserve |
|---|---|---|---|---:|
| GeoNet: **`D_corr → R_corr` (Main)** | 0.841 / 1.000 / 0.506 / 0.501 | 1.000 / 1.000 / 0.734 / 0.734 | **0.920 ± 0.156** (—) | 1.000 |
| GeoNet: Donor `D_wrong` | 0.760 / 1.000 / 0.390 / 0.372 | 0.955 / 1.000 / 0.517 / 0.508 | **0.858 ± 0.152** (`p=0.0078`) | 1.000 |
| GeoNet: Donor `D_disjoint` (0% ov) | 0.790 / 1.000 / 0.424 / 0.405 | 0.985 / 1.000 / 0.611 / 0.610 | **0.888 ± 0.152** (`p=0.0195`) | 1.000 |
| GeoNet: Donor `D_any` | 0.811 / 1.000 / 0.460 / 0.449 | 1.000 / 1.000 / 0.728 / 0.728 | **0.905 ± 0.155** (`p=0.2188`) | 1.000 |
| GeoNet: **Recip `R_wrong`** (0% ov) | 0.000 / 0.204 / 0.182 / 0.000 | 0.000 / 0.283 / 0.138 / 0.000 | **0.000 ± 0.000** (`p=0.0020`) | 0.244 |
| GeoNet: **Recip `R_disjoint`** (0% ov) | 0.000 / 0.428 / 0.145 / 0.000 | 0.000 / 0.471 / 0.190 / 0.000 | **0.000 ± 0.001** (`p=0.0020`) | 0.450 |
| GeoNet: **Recip `R_any`** | 0.488 / 0.674 / 0.205 / 0.088 | 0.685 / 0.533 / 0.276 / 0.116 | **0.586 ± 0.232** (`p=0.0039`) | 0.603 |
| DenseGRU: **`D_corr → R_corr` (Main)** | 0.983 / 1.000 / 0.837 / 0.828 | 0.934 / 1.000 / 0.845 / 0.819 | **0.958 ± 0.038** (—) | 1.000 |
| DenseGRU: Donor `D_wrong` | 0.842 / 1.000 / 0.593 / 0.538 | 0.863 / 1.000 / 0.615 / 0.583 | **0.853 ± 0.072** (`p=0.0039`) | 1.000 |
| DenseGRU: Donor `D_disjoint` (0% ov) | 0.933 / 1.000 / 0.745 / 0.710 | 0.942 / 1.000 / 0.704 / 0.697 | **0.937 ± 0.059** (`p=0.2324`) | 1.000 |
| DenseGRU: Donor `D_any` | 0.979 / 1.000 / 0.808 / 0.795 | 0.961 / 1.000 / 0.838 / 0.826 | **0.970 ± 0.042** (`p=0.2500`) | 1.000 |
| DenseGRU: **Recip `R_wrong`** (0% ov) | 0.000 / 0.210 / 0.181 / 0.000 | 0.000 / 0.203 / 0.188 / 0.000 | **0.000 ± 0.000** (`p=0.0020`) | 0.206 |
| DenseGRU: **Recip `R_disjoint`** (0% ov) | 0.000 / 0.941 / 0.039 / 0.000 | 0.000 / 0.985 / 0.038 / 0.000 | **0.000 ± 0.000** (`p=0.0020`) | 0.963 |
| DenseGRU: **Recip `R_any`** | 0.031 / 0.993 / 0.059 / 0.009 | 0.017 / 0.976 / 0.058 / 0.004 | **0.024 ± 0.032** (`p=0.0020`) | 0.985 |

## Stage 1: Fixed `sigma=0.6` + Top-8 MAC-Matched Sparsity Showdown (`seeds 200..209`, `n = 10`)

| Model | Coupling Params | Active Edges (Comm MACs/step) | Solved | `K/N` | **`func_cka_auto` IIA** | `voronoi` IIA | `allport` IIA | `ARI(F,V)` | **Transplant Main** | `D_disj` (Gap) | `R_disj` |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---|---:|
| **GeoNet-TopK8** | 165 | 384 (7,680; **-83%**) | 10/10 | 1.00 | **0.889 ± 0.137** | 0.897 ± 0.118 | 0.929 ± 0.103 | 0.550 ± 0.086 | **0.702 ± 0.115** | 0.574 (+0.128) | 0.000 |
| **DenseGRU-TopK8** | 2,592 | 384 (7,680; **-83%**) | 10/10 | 0.27 | **0.995 ± 0.010** | N/A | N/A | N/A | **0.865 ± 0.069** | 0.773 (+0.092) | 0.000 |
| GeoNet-Base (ref) | 165 | 2,256 (45,120) | 10/10 | 1.07 | **0.831 ± 0.210** | 0.757 ± 0.219 | 0.830 ± 0.189 | 0.436 ± 0.186 | **0.618 ± 0.165** | 0.503 (+0.115) | 0.000 |
| LowRankGRU-Matched (ref) | 168 | 2,256 (45,120) | 10/10 | 0.16 | **0.819 ± 0.288** | 0.895 ± 0.201 | 0.896 ± 0.201 | 0.338 ± 0.278 | **0.578 ± 0.211** | 0.399 (+0.179) | 0.005 |
| DenseGRU-2592 (ref) | 2,592 | 2,256 (45,120) | 10/10 | 0.27 | **0.998 ± 0.003** | N/A | N/A | N/A | **0.824 ± 0.059** | 0.737 (+0.086) | 0.000 |

### Stage 1 Paired Wilcoxon Tests (`n = 10`)

| Comparison | `func_cka_auto` IIA (`Δ, p`) | `voronoi` IIA (`Δ, p`) | `ARI(F,V)` (`Δ, p`) | Transplant Main (`Δ, p`) | Donor Spec. Gap (`Δ, p`) |
|---|---|---|---|---|---|
| `GeoNet-TopK8` vs `GeoNet-Base` (-83% MACs) | +0.057 (`p=0.5566`) | +0.140 (`p=0.0840`) | +0.113 (`p=0.2754`) | +0.084 (`p=0.1309`) | +0.013 (`p=0.7695`) |
| `GeoNet-TopK8` vs `DenseGRU-TopK8` (Iso-MAC 384) | -0.107 (`p=0.0039`) | — | — | -0.164 (`p=0.0098`) | +0.036 (`p=0.4922`) |
| `GeoNet-TopK8` vs `LowRankGRU-Matched` (165p vs 168p) | +0.070 (`p=0.7695`) | +0.003 (`p=0.7344`) | +0.212 (`p=0.0273`) | +0.124 (`p=0.1602`) | -0.051 (`p=0.3223`) |
| `DenseGRU-TopK8` vs `DenseGRU-2592` | -0.002 (`p=0.9219`) | — | — | +0.042 (`p=0.3223`) | +0.006 (`p=0.8457`) |

## Stage 2: Post-Hoc Module Grafting (`18 Frozen A + 18 Frozen B + 12 Trainable C`, `yC`-Only Loss, `n = 10`)

### 2.1 Pre-Trained 18-Element Specialist Quality (20 per family = 10 A + 10 B, `steps=2500`, `IN=2.0 / OUT=3.0`)

| Family | Specialists `>=0.95` | Accuracy (`Mean ± SD`) | `K/N` (`Mean ± SD`) |
|---|:---:|---:|---:|
| `geonet` | 20/20 | 1.000 ± 0.000 | 0.091 ± 0.012 |
| `geonet_topk` | 20/20 | 1.000 ± 0.000 | 0.093 ± 0.015 |
| `lowrank` | 20/20 | 1.000 ± 0.000 | 0.069 ± 0.011 |
| `dense` | 20/20 | 1.000 ± 0.000 | 0.088 ± 0.013 |

### 2.2 Regime Full-625 (All 625 Inputs, Learning Speed, Non-Forgetting & Causal Purity)

| Model | Trainable Coupling Params | Step-0 Coexist `accAB` | Final Retain `accAB` | **Final `accC`** | Reached `>=0.95` (`Step` mean) | `accC` Curve AUC | **Graft IIA (`AB`)** | **Bridge Ret. (`Kin[C]=0`)** |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|
| **GeoNet-Graft-SE3** | 39 | 0.313 ± 0.150 | 0.549 ± 0.239 | **1.000 ± 0.000** | 10/10 (325) | 0.896 ± 0.019 | **0.188 ± 0.219** | **0.166 ± 0.143** |
| **GeoNet-Graft-TransOnly** | 39 | 0.880 ± 0.160 | 0.903 ± 0.089 | **0.814 ± 0.331** | 6/10 (458) | 0.614 ± 0.287 | **0.333 ± 0.204** | **0.101 ± 0.134** |
| **GeoNet-TopK8-Graft-SE3** | 39 | 0.372 ± 0.147 | 0.528 ± 0.179 | **1.000 ± 0.000** | 10/10 (385) | 0.860 ± 0.046 | **0.131 ± 0.127** | **0.132 ± 0.138** |
| **LowRankGRU-Native-Graft** | 42 | 0.548 ± 0.137 | 0.399 ± 0.102 | **0.999 ± 0.001** | 10/10 (615) | 0.855 ± 0.038 | **0.046 ± 0.023** | **0.064 ± 0.052** |
| **DenseGRU-Native-Graft** | 1092 | 0.316 ± 0.052 | 0.282 ± 0.054 | **0.979 ± 0.031** | 9/10 (989) | 0.755 ± 0.063 | **0.019 ± 0.006** | **0.101 ± 0.040** |
| **DenseGRU-Surgery-Graft** | 660 | 0.988 ± 0.021 | 1.000 ± 0.000 | **1.000 ± 0.000** | 10/10 (150) | 0.956 ± 0.004 | **0.951 ± 0.022** | **0.933 ± 0.021** |
| **GeoNet-Scratch-yC** | 165 | 0.201 ± 0.009 | 0.192 ± 0.031 | **0.372 ± 0.331** | 2/10 (1225) | 0.256 ± 0.112 | **N/A** | **N/A** |
| **GeoNet-Scratch-ABC** | 165 | 0.201 ± 0.009 | 1.000 ± 0.000 | **0.965 ± 0.111** | 9/10 (556) | 0.705 ± 0.196 | **N/A** | **N/A** |
| **DenseGRU-Scratch-yC** | 2592 | 0.204 ± 0.029 | 0.194 ± 0.026 | **0.361 ± 0.336** | 2/10 (975) | 0.289 ± 0.185 | **N/A** | **N/A** |
| **DenseGRU-Scratch-ABC** | 2592 | 0.204 ± 0.029 | 1.000 ± 0.000 | **1.000 ± 0.000** | 10/10 (315) | 0.893 ± 0.004 | **N/A** | **N/A** |

**Paired Wilcoxon Tests (2.2 Regime Full-625 (All 625 Inputs, Learning Speed, Non-Forgetting & Causal Purity), `n = 10`):**

| Comparison | Step-0 `accAB` (`Δ, p`) | Final Retain `accAB` (`Δ, p`) | Final `accC` (`Δ, p`) | Curve AUC (`Δ, p`) | Graft IIA (`Δ, p`) | Bridge Ret. (`Δ, p`) |
|---|---|---|---|---|---|---|
| `GeoNet-Graft-SE3 vs GeoNet-Graft-TransOnly` | -0.567 (`p=0.0020`) | -0.354 (`p=0.0039`) | +0.186 (`p=0.1250`) | +0.282 (`p=0.0020`) | -0.145 (`p=0.1934`) | +0.065 (`p=0.1953`) |
| `GeoNet-Graft-SE3 vs GeoNet-TopK8-Graft-SE3` | -0.060 (`p=0.2031`) | +0.020 (`p=0.6953`) | +0.000 (`p=1.0000`) | +0.036 (`p=0.0273`) | +0.057 (`p=0.4316`) | +0.034 (`p=0.3750`) |
| `GeoNet-Graft-SE3 vs LowRankGRU-Native-Graft` | -0.235 (`p=0.0039`) | +0.149 (`p=0.1055`) | +0.001 (`p=0.5000`) | +0.041 (`p=0.0039`) | +0.142 (`p=0.0645`) | +0.102 (`p=0.1055`) |
| `GeoNet-Graft-SE3 vs DenseGRU-Native-Graft` | -0.003 (`p=0.6250`) | +0.267 (`p=0.0098`) | +0.021 (`p=0.0039`) | +0.141 (`p=0.0020`) | +0.168 (`p=0.0137`) | +0.065 (`p=0.3750`) |
| `GeoNet-Graft-SE3 vs DenseGRU-Surgery-Graft` | -0.675 (`p=0.0020`) | -0.451 (`p=0.0020`) | +0.000 (`p=1.0000`) | -0.060 (`p=0.0020`) | -0.764 (`p=0.0020`) | -0.767 (`p=0.0020`) |
| `GeoNet-Graft-SE3 vs GeoNet-Scratch-yC` | +0.112 (`p=0.0195`) | +0.357 (`p=0.0020`) | +0.628 (`p=0.0039`) | +0.640 (`p=0.0020`) | — | — |
| `GeoNet-Graft-SE3 vs GeoNet-Scratch-ABC` | +0.112 (`p=0.0195`) | -0.451 (`p=0.0020`) | +0.035 (`p=1.0000`) | +0.191 (`p=0.0020`) | — | — |
| `GeoNet-Graft-SE3 vs DenseGRU-Scratch-ABC` | +0.109 (`p=0.0098`) | -0.451 (`p=0.0020`) | +0.000 (`p=1.0000`) | +0.003 (`p=0.6953`) | — | — |
| `GeoNet-TopK8-Graft-SE3 vs DenseGRU-Native-Graft` | +0.056 (`p=0.3223`) | +0.247 (`p=0.0039`) | +0.021 (`p=0.0039`) | +0.106 (`p=0.0039`) | +0.111 (`p=0.0273`) | +0.031 (`p=0.7695`) |
| `GeoNet-TopK8-Graft-SE3 vs DenseGRU-Surgery-Graft` | -0.616 (`p=0.0020`) | -0.472 (`p=0.0020`) | +0.000 (`p=1.0000`) | -0.096 (`p=0.0020`) | -0.821 (`p=0.0020`) | -0.801 (`p=0.0020`) |
| `DenseGRU-Surgery-Graft vs DenseGRU-Native-Graft` | +0.672 (`p=0.0020`) | +0.718 (`p=0.0020`) | +0.021 (`p=0.0039`) | +0.202 (`p=0.0020`) | +0.932 (`p=0.0020`) | +0.831 (`p=0.0020`) |

### 2.3 Regime Few-Shot Compositional (125 Latin-Stratified Train → 500 Unseen OOD Test Pairs)

| Model | Trainable Coupling Params | Step-0 Coexist `accAB` | Final Retain `accAB` | **Final `accC`** | Reached `>=0.95` (`Step` mean) | `accC` Curve AUC | **Graft IIA (`AB`)** | **Bridge Ret. (`Kin[C]=0`)** |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|
| **GeoNet-Graft-SE3** | 39 | 0.314 ± 0.148 | 0.627 ± 0.195 | **0.181 ± 0.022** | 0/10 (>1500) | 0.185 ± 0.023 | **0.105 ± 0.070** | **0.014 ± 0.020** |
| **GeoNet-Graft-TransOnly** | 39 | 0.880 ± 0.159 | 0.927 ± 0.088 | **0.186 ± 0.041** | 0/10 (>1500) | 0.184 ± 0.032 | **0.221 ± 0.058** | **0.005 ± 0.008** |
| **GeoNet-TopK8-Graft-SE3** | 39 | 0.370 ± 0.146 | 0.575 ± 0.186 | **0.172 ± 0.031** | 0/10 (>1500) | 0.172 ± 0.029 | **0.086 ± 0.060** | **0.013 ± 0.025** |
| **LowRankGRU-Native-Graft** | 42 | 0.548 ± 0.136 | 0.524 ± 0.083 | **0.201 ± 0.034** | 0/10 (>1500) | 0.207 ± 0.030 | **0.061 ± 0.012** | **0.011 ± 0.016** |
| **DenseGRU-Native-Graft** | 1092 | 0.315 ± 0.053 | 0.280 ± 0.036 | **0.200 ± 0.033** | 0/10 (>1500) | 0.206 ± 0.029 | **0.016 ± 0.005** | **0.017 ± 0.016** |
| **DenseGRU-Surgery-Graft** | 660 | 0.988 ± 0.021 | 0.994 ± 0.013 | **0.294 ± 0.047** | 0/10 (>1500) | 0.346 ± 0.045 | **0.331 ± 0.028** | **0.113 ± 0.038** |
| **GeoNet-Scratch-yC** | 165 | 0.200 ± 0.009 | 0.200 ± 0.022 | **0.143 ± 0.020** | 0/10 (>1500) | 0.145 ± 0.019 | **N/A** | **N/A** |
| **GeoNet-Scratch-ABC** | 165 | 0.200 ± 0.009 | 0.867 ± 0.191 | **0.245 ± 0.059** | 0/10 (>1500) | 0.242 ± 0.059 | **N/A** | **N/A** |
| **DenseGRU-Scratch-yC** | 2592 | 0.204 ± 0.031 | 0.191 ± 0.016 | **0.149 ± 0.024** | 0/10 (>1500) | 0.153 ± 0.021 | **N/A** | **N/A** |
| **DenseGRU-Scratch-ABC** | 2592 | 0.204 ± 0.031 | 0.724 ± 0.101 | **0.268 ± 0.061** | 0/10 (>1500) | 0.252 ± 0.048 | **N/A** | **N/A** |

**Paired Wilcoxon Tests (2.3 Regime Few-Shot Compositional (125 Latin-Stratified Train → 500 Unseen OOD Test Pairs), `n = 10`):**

| Comparison | Step-0 `accAB` (`Δ, p`) | Final Retain `accAB` (`Δ, p`) | Final `accC` (`Δ, p`) | Curve AUC (`Δ, p`) | Graft IIA (`Δ, p`) | Bridge Ret. (`Δ, p`) |
|---|---|---|---|---|---|---|
| `GeoNet-Graft-SE3 vs GeoNet-Graft-TransOnly` | -0.566 (`p=0.0020`) | -0.301 (`p=0.0020`) | -0.005 (`p=0.7344`) | +0.001 (`p=0.9219`) | -0.116 (`p=0.0039`) | +0.009 (`p=0.0586`) |
| `GeoNet-Graft-SE3 vs GeoNet-TopK8-Graft-SE3` | -0.057 (`p=0.2324`) | +0.051 (`p=0.3750`) | +0.009 (`p=0.2656`) | +0.013 (`p=0.1934`) | +0.019 (`p=0.4316`) | +0.001 (`p=0.5469`) |
| `GeoNet-Graft-SE3 vs LowRankGRU-Native-Graft` | -0.234 (`p=0.0039`) | +0.103 (`p=0.2871`) | -0.020 (`p=0.0781`) | -0.022 (`p=0.0371`) | +0.044 (`p=0.1309`) | +0.003 (`p=0.6523`) |
| `GeoNet-Graft-SE3 vs DenseGRU-Native-Graft` | -0.001 (`p=0.6953`) | +0.346 (`p=0.0020`) | -0.018 (`p=0.1836`) | -0.020 (`p=0.0840`) | +0.090 (`p=0.0020`) | -0.003 (`p=0.6406`) |
| `GeoNet-Graft-SE3 vs DenseGRU-Surgery-Graft` | -0.674 (`p=0.0020`) | -0.367 (`p=0.0020`) | -0.113 (`p=0.0020`) | -0.160 (`p=0.0020`) | -0.226 (`p=0.0020`) | -0.099 (`p=0.0020`) |
| `GeoNet-Graft-SE3 vs GeoNet-Scratch-yC` | +0.113 (`p=0.0059`) | +0.427 (`p=0.0020`) | +0.039 (`p=0.0020`) | +0.040 (`p=0.0039`) | — | — |
| `GeoNet-Graft-SE3 vs GeoNet-Scratch-ABC` | +0.113 (`p=0.0059`) | -0.241 (`p=0.0488`) | -0.063 (`p=0.0273`) | -0.057 (`p=0.0273`) | — | — |
| `GeoNet-Graft-SE3 vs DenseGRU-Scratch-ABC` | +0.109 (`p=0.0098`) | -0.097 (`p=0.1602`) | -0.086 (`p=0.0020`) | -0.067 (`p=0.0020`) | — | — |
| `GeoNet-TopK8-Graft-SE3 vs DenseGRU-Native-Graft` | +0.055 (`p=0.3223`) | +0.295 (`p=0.0020`) | -0.027 (`p=0.1055`) | -0.033 (`p=0.0273`) | +0.071 (`p=0.0020`) | -0.004 (`p=0.4258`) |
| `GeoNet-TopK8-Graft-SE3 vs DenseGRU-Surgery-Graft` | -0.617 (`p=0.0020`) | -0.419 (`p=0.0020`) | -0.122 (`p=0.0020`) | -0.174 (`p=0.0020`) | -0.245 (`p=0.0020`) | -0.099 (`p=0.0020`) |
| `DenseGRU-Surgery-Graft vs DenseGRU-Native-Graft` | +0.673 (`p=0.0020`) | +0.714 (`p=0.0020`) | +0.095 (`p=0.0020`) | +0.140 (`p=0.0020`) | +0.315 (`p=0.0020`) | +0.096 (`p=0.0020`) |

## Stage 3: ソネット先生・オーパス先生共有用サマリー（日本語）

1. **Stage 0（受け手側対照の出力別スイッチ率）**：
   - 受け手側の書き換え先を正解外（`R_wrong` / `R_disjoint`）へ変えたとき、対象出力スイッチ率（`outA` / `outB`）は `GeoNet`・`DenseGRU` ともに **`0.000`**（Main は `GeoNet 0.921` / `DenseGRU 0.958`, `p = 0.0020`）であり、`R_wrong` では非対象枝の保全率も `0.21–0.28` に低下しました。一方 `R_disjoint` では対象出力は一度も動かず、因果的実行部位が厳密にモジュール内へ局在することが出力別にも裏付けられました。
2. **Stage 1（固定 `sigma=0.6` ＋ Top-8 MAC一致対決, 通信 MAC 83% 削減）**：
   - ハイパラ調整ゼロの **`GeoNet-TopK8`**（165p, 384エッジ）は収束 `10/10`, `func_cka_auto IIA = 0.889 ± 0.137`, `voronoi = 0.897 ± 0.118`, `ARI = 0.550 ± 0.086`, Transplant Main = `0.702 ± 0.115`（`GeoNet-Base` との差：`auto IIA p=0.5566`, `Transplant p=0.1309`）。
   - MAC一致非空間対照 **`DenseGRU-TopK8`**（2,592p, 384エッジ）は収束 `10/10`, `auto IIA = 0.995 ± 0.010`, Transplant Main = `0.865 ± 0.069`（`GeoNet-TopK8` vs `DenseGRU-TopK8`：`auto IIA p=0.0039`, `Transplant p=0.0098`）。
3. **Stage 2（本命：事後モジュール接ぎ木 Post-Hoc Module Grafting, `yC` 単独学習, `n=10`）**：
   - **Regime Full-625（学習速度・非忘却・因果純度）**：
     - `GeoNet-Graft-SE3`（**39結合p**, 手術なし）：Step-0共存 `0.313 ± 0.150` → 学習後保全 `0.549 ± 0.239`, 最終 `accC = 1.000 ± 0.000`（95%到達 `10/10`, AUC `0.896`）, Graft IIA `0.188 ± 0.219`, Bridge Ret. `0.166 ± 0.143`
     - `GeoNet-Graft-TransOnly`（39p）：Step-0 `0.880 ± 0.160` → 保全 `0.903 ± 0.089`, 最終 `accC = 0.814 ± 0.331`, Graft IIA `0.333 ± 0.204`
     - `GeoNet-TopK8-Graft-SE3`（39p, -83% MAC）：Step-0 `0.372 ± 0.147` → 保全 `0.528 ± 0.179`, 最終 `accC = 1.000 ± 0.000`（95%到達 `10/10`, AUC `0.860`）, Graft IIA `0.131 ± 0.127`, Bridge Ret. `0.132 ± 0.138`
     - `LowRankGRU-Native-Graft`（42p, 手術なし）：Step-0 `0.548 ± 0.137` → 保全 `0.399 ± 0.102`, 最終 `accC = 0.999 ± 0.001`（AUC `0.855`）, Graft IIA `0.046 ± 0.023`
     - `DenseGRU-Native-Graft`（1,092p, 手術なし）：Step-0 `0.316 ± 0.052` → 保全 `0.282 ± 0.054`, 最終 `accC = 0.979 ± 0.031`（AUC `0.755`）, Graft IIA `0.019 ± 0.006`
     - `DenseGRU-Surgery-Graft`（660p, 人手完全隔離手術）：Step-0 `0.988 ± 0.021` → 保全 `1.000 ± 0.000`, 最終 `accC = 1.000 ± 0.000`（95%到達 `10/10`, AUC `0.956`）, Graft IIA `0.951 ± 0.022`, Bridge Ret. `0.933 ± 0.021`
     - From-Scratch（`GeoNet-Scratch-ABC` / `DenseGRU-Scratch-ABC`）：最終 `accC = 0.965 ± 0.111` / `1.000 ± 0.000`（AUC `0.705` / `0.893`）
   - **Regime Few-Shot Compositional（125学習 → 未知500 OOD 構成的汎化）**：
     - `GeoNet-Graft-SE3`（39p, 手術なし）OOD `accC = 0.181 ± 0.022`（保全 `0.627`, Graft IIA `0.105`, Bridge Ret. `0.014`） ／ `GeoNet-TopK8-Graft-SE3`（39p）OOD `accC = 0.172 ± 0.031`（保全 `0.575`） ／ `LowRankGRU-Native`（42p）OOD `0.201 ± 0.034`（保全 `0.524`） ／ `DenseGRU-Native`（1,092p）OOD `0.200 ± 0.033`（保全 `0.280`） ／ `DenseGRU-Surgery`（660p, 手術あり）OOD `0.294 ± 0.047`（保全 `0.994`） ／ From-Scratch `GeoNet-ABC` `0.245 ± 0.059`・`DenseGRU-ABC` `0.268 ± 0.061`。
     - Few-Shot OOD `accC` Wilcoxon：`GeoNet-Graft-SE3` vs `LowRankGRU-Native` `p=0.0781`、vs `DenseGRU-Native` `p=0.1836`、vs `DenseGRU-Surgery` `p=0.0020`、vs `GeoNet-Scratch-ABC` `p=0.0273`、vs `DenseGRU-Scratch-ABC` `p=0.0020`。

