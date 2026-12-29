# Unified 4-Stage Verification Report: Dynamic Port-Budget Switchboard (`switch_budget.py`), Developmental Growth Grafting, Relay Socket Few-Shot OOD, and 6-Specialist Cluttered Octahedron

- **Generated**: 2026-12-29 18:01:03
- **Runtime**: CPU-only (`torch 2.11.0+cu128`, `max_workers=2`, `6` threads/worker)
- **Total Compute Time**: Stage 1 `6962.5s` + Stages 2–4 `4233.8s`
- **Sonnet JSONL Output**: `sonnet_geonet/results_dev_grafting_and_switch/switch_results.jsonl` (mirrored to `sonnet_geonet/switch_results.jsonl`, 25 canonical rows)

## Stage 1: Sonnet's `switch_budget.py` Hard Port-Budget Benchmark (10,000 steps × 5 Seeds)

| Condition | `M` | `N` | Mode | Static Ceiling | **Accuracy (`Mean ± SD`, Median)** | Port Coverage (`Mean ± SD`) | Beats Ceiling / `>=0.95` |
|---|---:|---:|---|---:|---|---|---:|
| `M4_N4_dynamic` | 4 | 4 | `dynamic` | 0.60 | **0.719 ± 0.109** (med 0.798) | 0.650 ± 0.136 | 3/5 (>ceil) | 0/5 (>=0.95) |
| `M4_N4_static` | 4 | 4 | `static` | 0.60 | **0.601 ± 0.002** (med 0.601) | 0.501 ± 0.002 | 0/5 (>ceil) | 0/5 (>=0.95) |
| `M4_N8_static` | 4 | 8 | `static` | 1.00 | **1.000 ± 0.000** (med 1.000) | 1.000 ± 0.000 | 0/5 (>ceil) | 5/5 (>=0.95) |
| `M8_N8_dynamic` | 8 | 8 | `dynamic` | 0.60 | **0.271 ± 0.083** (med 0.261) | 0.315 ± 0.270 | 0/5 (>ceil) | 0/5 (>=0.95) |
| `M8_N16_static` | 8 | 16 | `static` | 1.00 | **0.361 ± 0.357** (med 0.207) | 1.000 ± 0.000 | 0/5 (>ceil) | 1/5 (>=0.95) |

- **M=4, N=4 Dynamic vs. Static**: Δ = `+0.119` (4/5 wins, paired Wilcoxon `p = 0.1875`)
- **Positive Control Gates (`acc >= 0.95`)**: `M=4, N=8 static` = **5/5** (mean `1.000`), `M=8, N=16 static` = **1/5** (mean `0.361`).

### 1.1 Per-Seed `switch_results.jsonl` Breakdown

| Condition | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|
| `M4_N4_dynamic` | 0.597 (cov 0.50) | 0.799 (cov 0.75) | 0.800 (cov 0.75) | 0.798 (cov 0.75) | 0.602 (cov 0.51) |
| `M4_N4_static` | 0.601 (cov 0.50) | 0.599 (cov 0.50) | 0.602 (cov 0.50) | 0.602 (cov 0.50) | 0.599 (cov 0.50) |
| `M4_N8_static` | 1.000 (cov 1.00) | 1.000 (cov 1.00) | 1.000 (cov 1.00) | 1.000 (cov 1.00) | 1.000 (cov 1.00) |
| `M8_N8_dynamic` | 0.261 (cov 0.08) | 0.199 (cov 0.63) | 0.395 (cov 0.50) | 0.196 (cov 0.00) | 0.303 (cov 0.37) |
| `M8_N16_static` | 1.000 (cov 1.00) | 0.195 (cov 1.00) | 0.207 (cov 1.00) | 0.196 (cov 1.00) | 0.207 (cov 1.00) |

### 1.2 Read-Only Trajectory Diagnostics (`dynamic` Modes: Port-Pair Distance & Origin-Return Profile)

| Dynamic Model | Spearman `(d_c, acc_c)` | Spearman `(d_c, cov_c)` | Close Pairs (`d<1.2`) acc / cov | Far Pairs (`d>=1.6`) acc / cov | Final Origin Dist (mean / min) |
|---|---|---|---|---|---|
| `M4_N4_dynamic` (`n=20`) | ρ=`-0.061` (`p=0.7975`) | ρ=`-0.137` (`p=0.5640`) | 0.598 ± 0.465 / 0.500 ± 0.577 | 0.679 ± 0.414 / 0.600 ± 0.516 | 3.638 / 3.123 |
| `M8_N8_dynamic` (`n=40`) | ρ=`-0.246` (`p=0.1258`) | ρ=`-0.230` (`p=0.1542`) | 0.380 ± 0.328 / 0.412 ± 0.492 | 0.199 ± 0.011 / 0.235 ± 0.437 | 3.664 / 3.048 |

| Timestep `t` | `M4_N4` Visit Either | `M4_N4` Cum. Both Covered | `M4_N4` Mean/Min `||p_t||` | `M8_N8` Visit Either | `M8_N8` Cum. Both Covered | `M8_N8` Mean/Min `||p_t||` |
|---:|---:|---:|---|---:|---:|---|
| 0 | 0.548 | 0.100 | 0.95 / 0.69 | 0.549 | 0.149 | 0.80 / 0.49 |
| 1 | 0.749 | 0.248 | 1.03 / 0.72 | 0.555 | 0.215 | 0.98 / 0.59 |
| 2 | 0.748 | 0.400 | 1.25 / 0.88 | 0.476 | 0.265 | 1.22 / 0.74 |
| 3 | 0.650 | 0.483 | 1.58 / 1.17 | 0.366 | 0.290 | 1.55 / 1.00 |
| 4 | 0.750 | 0.650 | 1.96 / 1.53 | 0.357 | 0.315 | 1.94 / 1.37 |
| 5 | 0.623 | 0.650 | 2.37 / 1.92 | 0.260 | 0.315 | 2.36 / 1.77 |
| 6 | 0.601 | 0.650 | 2.79 / 2.32 | 0.211 | 0.315 | 2.79 / 2.18 |
| 7 | 0.601 | 0.650 | 3.21 / 2.72 | 0.200 | 0.315 | 3.22 / 2.61 |

## Stage 2: Unidirectional Developmental Growth Rule + Homeostatic Input Gain (Full-625, `n = 10`, `yC`-Only Loss)

| Model | Trainable Coupling Params | Step-0 `accAB` | Final Retain `accAB` | **Final `accC`** | Reached `>=0.95` (Step) | `accC` AUC | **Graft IIA (`AB`)** | **Bridge Ret.** |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|
| **GeoNet-Dev-TransOnly** | 39 | 1.000 ± 0.000 | 1.000 ± 0.000 | **0.203 ± 0.015** | 0/10 (>1500) | 0.200 ± 0.001 | **0.204 ± 0.014** | **0.008 ± 0.015** |
| **GeoNet-Dev-TransOnly-Assoc** | 39 | 1.000 ± 0.000 | 1.000 ± 0.000 | **0.205 ± 0.016** | 0/10 (>1500) | 0.200 ± 0.001 | **0.206 ± 0.017** | **0.010 ± 0.016** |
| **GeoNet-Dev-SE3** | 39 | 0.998 ± 0.006 | 0.998 ± 0.006 | **1.000 ± 0.000** | 10/10 (250) | 0.914 ± 0.021 | **0.542 ± 0.099** | **0.339 ± 0.100** |
| **GeoNet-Dev-SE3-Assoc** | 39 | 0.998 ± 0.006 | 0.998 ± 0.006 | **1.000 ± 0.000** | 10/10 (310) | 0.900 ± 0.029 | **0.985 ± 0.046** | **1.000 ± 0.000** |
| **LowRank-Dev** | 42 | 0.772 ± 0.124 | 0.772 ± 0.124 | **1.000 ± 0.000** | 10/10 (375) | 0.912 ± 0.011 | **0.225 ± 0.115** | **0.242 ± 0.108** |
| **LowRank-Dev-Assoc** | 41 | 0.772 ± 0.124 | 0.772 ± 0.124 | **1.000 ± 0.001** | 10/10 (520) | 0.891 ± 0.019 | **0.315 ± 0.186** | **0.999 ± 0.001** |
| **DenseGRU-Surgery-Homeo** | 660 | 1.000 ± 0.000 | 1.000 ± 0.000 | **1.000 ± 0.000** | 10/10 (125) | 0.964 ± 0.003 | **0.729 ± 0.043** | **0.657 ± 0.078** |
| **DenseGRU-Surgery-Assoc** | 612 | 1.000 ± 0.000 | 1.000 ± 0.000 | **1.000 ± 0.000** | 10/10 (130) | 0.963 ± 0.004 | **1.000 ± 0.000** | **1.000 ± 0.000** |

**Stage 2 Paired Wilcoxon Tests (`n = 10`):**

| Comparison | Retain `accAB` (`Δ, p`) | Final `accC` (`Δ, p`) | AUC (`Δ, p`) | Graft IIA (`Δ, p`) | Bridge Ret. (`Δ, p`) |
|---|---|---|---|---|---|
| `GeoNet-Dev-SE3 vs GeoNet-Dev-TransOnly` | -0.002 (`p=1.0000`) | +0.797 (`p=0.0020`) | +0.714 (`p=0.0020`) | +0.339 (`p=0.0020`) | +0.331 (`p=0.0020`) |
| `GeoNet-Dev-SE3-Assoc vs GeoNet-Dev-TransOnly-Assoc` | -0.002 (`p=1.0000`) | +0.795 (`p=0.0020`) | +0.700 (`p=0.0020`) | +0.779 (`p=0.0020`) | +0.990 (`p=0.0020`) |
| `GeoNet-Dev-SE3 vs LowRank-Dev` | +0.226 (`p=0.0039`) | +0.000 (`p=1.0000`) | +0.002 (`p=0.9219`) | +0.317 (`p=0.0020`) | +0.097 (`p=0.1055`) |
| `GeoNet-Dev-SE3-Assoc vs LowRank-Dev-Assoc` | +0.226 (`p=0.0039`) | +0.000 (`p=0.2500`) | +0.009 (`p=0.5566`) | +0.670 (`p=0.0020`) | +0.001 (`p=0.2500`) |
| `GeoNet-Dev-SE3 vs DenseGRU-Surgery-Homeo` | -0.002 (`p=1.0000`) | +0.000 (`p=1.0000`) | -0.050 (`p=0.0020`) | -0.186 (`p=0.0020`) | -0.318 (`p=0.0020`) |
| `GeoNet-Dev-SE3-Assoc vs DenseGRU-Surgery-Assoc` | -0.002 (`p=1.0000`) | +0.000 (`p=1.0000`) | -0.063 (`p=0.0020`) | -0.015 (`p=0.5000`) | +0.000 (`p=1.0000`) |
| `GeoNet-Dev-TransOnly-Assoc vs DenseGRU-Surgery-Assoc` | +0.000 (`p=1.0000`) | -0.795 (`p=0.0020`) | -0.763 (`p=0.0020`) | -0.794 (`p=0.0020`) | -0.990 (`p=0.0020`) |

## Stage 3: Relay Socket Pins (`Socket-5D` / `Socket-20D`) — Few-Shot Compositional Generalization (`125 → 500 OOD`, `n = 10`)

| Model | Coupling Params (+Proj) | Retain `accAB` | **OOD-500 `accC`** (Median) | Reached `>=0.95` (Step) | OOD AUC | **Graft IIA (`AB`)** |
|---|---:|---:|---|:---:|---:|---:|
| **GeoNet-Socket-5D** | 39 (+100) | 1.000 ± 0.000 | **0.950 ± 0.050** (med 0.953) | 7/10 (264) | 0.897 ± 0.058 | **0.962 ± 0.037** |
| **GeoNet-Socket-20D** | 39 | 1.000 ± 0.000 | **0.583 ± 0.100** (med 0.598) | 0/10 (>1500) | 0.559 ± 0.097 | **0.672 ± 0.080** |
| **LowRank-Socket-5D** | 42 (+100) | 1.000 ± 0.000 | **0.935 ± 0.054** (med 0.949) | 5/10 (530) | 0.872 ± 0.050 | **0.951 ± 0.041** |
| **LowRank-Socket-20D** | 42 | 1.000 ± 0.000 | **0.622 ± 0.073** (med 0.633) | 0/10 (>1500) | 0.592 ± 0.064 | **0.708 ± 0.058** |
| **DenseSurgery-Socket-5D** | 168 (+100) | 1.000 ± 0.000 | **0.954 ± 0.056** (med 0.970) | 8/10 (375) | 0.890 ± 0.053 | **0.962 ± 0.044** |
| **DenseSurgery-Socket-20D** | 168 | 1.000 ± 0.000 | **0.624 ± 0.083** (med 0.658) | 0/10 (>1500) | 0.582 ± 0.072 | **0.703 ± 0.063** |
| **GeoNet-Dev-SE3-Assoc-Full36** | 39 | 0.998 ± 0.006 | **0.424 ± 0.085** (med 0.400) | 0/10 (>1500) | 0.401 ± 0.076 | **0.531 ± 0.083** |
| **DenseGRU-Surgery-Assoc-Full36** | 612 | 1.000 ± 0.000 | **0.475 ± 0.060** (med 0.484) | 0/10 (>1500) | 0.485 ± 0.060 | **0.588 ± 0.047** |

**Stage 3 Paired Wilcoxon Tests (`n = 10`, OOD-500):**

| Comparison | OOD `accC` (`Δ, p`) | OOD AUC (`Δ, p`) | Graft IIA (`Δ, p`) |
|---|---|---|---|
| `GeoNet-Socket-5D vs GeoNet-Socket-20D` | +0.367 (`p=0.0020`) | +0.338 (`p=0.0020`) | +0.290 (`p=0.0020`) |
| `GeoNet-Socket-5D vs GeoNet-Dev-SE3-Assoc-Full36` | +0.527 (`p=0.0020`) | +0.497 (`p=0.0020`) | +0.431 (`p=0.0020`) |
| `GeoNet-Socket-5D vs LowRank-Socket-5D` | +0.015 (`p=0.3828`) | +0.025 (`p=0.0840`) | +0.011 (`p=0.4316`) |
| `GeoNet-Socket-5D vs DenseSurgery-Socket-5D` | -0.004 (`p=0.9219`) | +0.007 (`p=0.3223`) | -0.000 (`p=1.0000`) |
| `GeoNet-Socket-20D vs DenseSurgery-Socket-20D` | -0.041 (`p=0.6953`) | -0.023 (`p=1.0000`) | -0.031 (`p=0.7695`) |
| `DenseSurgery-Socket-5D vs DenseGRU-Surgery-Assoc-Full36` | +0.479 (`p=0.0020`) | +0.405 (`p=0.0020`) | +0.374 (`p=0.0020`) |

## Stage 4: 6-Specialist Cluttered Octahedron Grafting (2 Targets + 4 Active Distractors, `n = 10`)

### 4A: Few-Shot `125 → 500 OOD`, FullState-108 (108 Frozen Elements)

| Model | Coupling Params | **Test `accC`** (Median) | Perturbed `accC` | **Distractor Invariance** | **Target Coupling Share** (Iso=0.333) | Reached `>=0.95` (Step) | AUC |
|---|---:|---|---:|---:|---:|:---:|---:|
| **geonet** | 39 | **0.233 ± 0.053** (med 0.233) | 0.220 ± 0.041 | **0.311 ± 0.088** | **0.365 ± 0.066** | 0/10 (>1500) | 0.229 ± 0.048 |
| **lowrank** | 42 | **0.212 ± 0.024** (med 0.223) | 0.200 ± 0.021 | **0.271 ± 0.051** | **0.329 ± 0.028** | 0/10 (>1500) | 0.216 ± 0.022 |
| **dense_surgery** | 1440 | **0.225 ± 0.036** (med 0.217) | 0.215 ± 0.023 | **0.283 ± 0.028** | **0.358 ± 0.032** | 0/10 (>1500) | 0.222 ± 0.026 |

**Paired Wilcoxon (4A_FewShot_FullState108, `n = 10`):**

| Comparison | Test `accC` (`Δ, p`) | Perturbed `accC` (`Δ, p`) | Distractor Inv. (`Δ, p`) | Target Share (`Δ, p`) | AUC (`Δ, p`) |
|---|---|---|---|---|---|
| `geonet vs lowrank` | +0.021 (`p=0.3105`) | +0.020 (`p=0.1309`) | +0.041 (`p=0.0469`) | +0.036 (`p=0.1602`) | +0.013 (`p=0.5566`) |
| `geonet vs dense_surgery` | +0.008 (`p=0.8652`) | +0.005 (`p=0.9043`) | +0.028 (`p=0.6523`) | +0.007 (`p=0.8457`) | +0.007 (`p=1.0000`) |
| `lowrank vs dense_surgery` | -0.013 (`p=0.4316`) | -0.014 (`p=0.3105`) | -0.012 (`p=0.5566`) | -0.028 (`p=0.1055`) | -0.006 (`p=0.6953`) |

### 4B: Few-Shot `125 → 500 OOD`, Socket-5D (6 Octahedral Pins)

| Model | Coupling Params | **Test `accC`** (Median) | Perturbed `accC` | **Distractor Invariance** | **Target Coupling Share** (Iso=0.333) | Reached `>=0.95` (Step) | AUC |
|---|---:|---|---:|---:|---:|:---:|---:|
| **geonet** | 39 | **0.377 ± 0.272** (med 0.223) | 0.381 ± 0.275 | **0.395 ± 0.269** | **0.417 ± 0.235** | 0/10 (>1500) | 0.353 ± 0.232 |
| **lowrank** | 42 | **0.413 ± 0.327** (med 0.224) | 0.413 ± 0.323 | **0.448 ± 0.353** | **0.421 ± 0.178** | 0/10 (>1500) | 0.385 ± 0.283 |
| **dense_surgery** | 216 | **0.460 ± 0.286** (med 0.343) | 0.457 ± 0.288 | **0.480 ± 0.303** | **0.511 ± 0.195** | 0/10 (>1500) | 0.422 ± 0.246 |

**Paired Wilcoxon (4B_FewShot_Socket5D, `n = 10`):**

| Comparison | Test `accC` (`Δ, p`) | Perturbed `accC` (`Δ, p`) | Distractor Inv. (`Δ, p`) | Target Share (`Δ, p`) | AUC (`Δ, p`) |
|---|---|---|---|---|---|
| `geonet vs lowrank` | -0.036 (`p=0.6250`) | -0.032 (`p=0.7949`) | -0.053 (`p=0.6250`) | -0.004 (`p=0.9219`) | -0.032 (`p=0.6250`) |
| `geonet vs dense_surgery` | -0.083 (`p=0.2754`) | -0.075 (`p=0.3750`) | -0.085 (`p=0.1934`) | -0.094 (`p=0.1934`) | -0.069 (`p=0.3750`) |
| `lowrank vs dense_surgery` | -0.046 (`p=0.5566`) | -0.043 (`p=0.5566`) | -0.032 (`p=0.5078`) | -0.090 (`p=0.2754`) | -0.037 (`p=0.5566`) |

### 4C: Full-625, Socket-5D (6 Octahedral Pins)

| Model | Coupling Params | **Test `accC`** (Median) | Perturbed `accC` | **Distractor Invariance** | **Target Coupling Share** (Iso=0.333) | Reached `>=0.95` (Step) | AUC |
|---|---:|---|---:|---:|---:|:---:|---:|
| **geonet** | 39 | **0.990 ± 0.033** (med 1.000) | 0.688 ± 0.401 | **0.687 ± 0.401** | **0.478 ± 0.257** | 9/10 (550) | 0.763 ± 0.137 |
| **lowrank** | 42 | **1.000 ± 0.000** (med 1.000) | 1.000 ± 0.000 | **1.000 ± 0.000** | **0.612 ± 0.072** | 10/10 (270) | 0.884 ± 0.041 |
| **dense_surgery** | 216 | **1.000 ± 0.000** (med 1.000) | 1.000 ± 0.001 | **1.000 ± 0.001** | **0.764 ± 0.100** | 10/10 (270) | 0.874 ± 0.034 |

**Paired Wilcoxon (4C_Full625_Socket5D, `n = 10`):**

| Comparison | Test `accC` (`Δ, p`) | Perturbed `accC` (`Δ, p`) | Distractor Inv. (`Δ, p`) | Target Share (`Δ, p`) | AUC (`Δ, p`) |
|---|---|---|---|---|---|
| `geonet vs lowrank` | -0.010 (`p=1.0000`) | -0.312 (`p=0.0156`) | -0.313 (`p=0.0156`) | -0.134 (`p=0.3750`) | -0.121 (`p=0.0195`) |
| `geonet vs dense_surgery` | -0.010 (`p=1.0000`) | -0.312 (`p=0.0156`) | -0.313 (`p=0.0156`) | -0.286 (`p=0.0098`) | -0.112 (`p=0.0488`) |
| `lowrank vs dense_surgery` | +0.000 (`p=1.0000`) | +0.000 (`p=1.0000`) | +0.000 (`p=1.0000`) | -0.152 (`p=0.0020`) | +0.009 (`p=0.5566`) |

## Stage 5: エグゼクティブサマリー（ソネット先生・オーパス先生共有用・日本語）

### A. ソネット先生への報告（Stage 1: `switch_budget.py` 10,000 steps × 5 seeds）
- **`M=4, N=4`（静的理論上限 `0.60`）**：`dynamic` = **`0.719 ± 0.109`**（カバー率 `0.650 ± 0.136`、上限突破 `3/5`） vs `static` = `0.601 ± 0.002`（Δ=`+0.119`, Wilcoxon `p=0.1875`）。
- **`M=8, N=8`（静的理論上限 `0.60`）**：`dynamic` = **`0.271 ± 0.083`**（カバー率 `0.315 ± 0.270`、上限突破 `0/5`）。
- **Positive Control Gate（`acc >= 0.95`）**：`M=4, N=8 static` = **`1.000 ± 0.000`**（`5/5`）、`M=8, N=16 static` = **`0.361 ± 0.357`**（`1/5`）。
- **軌跡診断**：`M=4, N=4 dynamic` の `(d_c, acc_c)` Spearman `ρ=-0.061`（`p=0.7975`）、`M=8, N=8 dynamic` の `(d_c, acc_c)` Spearman `ρ=-0.246`（`p=0.1258`）。近接ポート対（`d<1.2`）vs 遠方ポート対（`d>=1.6`）の正解率は `M4`: `0.598` vs `0.679`、`M8`: `0.380` vs `0.199`。

### B. オーパス先生への報告（Stage 2–4: 一方向発達成長・ソケットFew-Shot・6専門家雑踏シート）
- **Stage 2（案1：一方向発達成長ルール, Full-625）**：`GeoNet-Dev-TransOnly*`（39結合p）は Step-0 共存・学習後保全 **`1.000 ± 0.000`**、`GeoNet-Dev-SE3*`（39結合p）も **`0.998 ± 0.006`** とほぼ完全保全を達成（一方、同じ一方向ルール下の `LowRank-Dev-Assoc` は A–B 空間隔離ができず保全 `0.772` 止まり）。`GeoNet-Dev-SE3-Assoc`（39p）は最終 `accC=1.000 ± 0.000`, Graft IIA=**`0.985 ± 0.046`**, Bridge Ret.=**`1.000 ± 0.000`** を達成し、16倍結合パラメータの PNN（`DenseGRU-Surgery-Assoc`, 612p: `accC=1.000 ± 0.000`, IIA=`1.000 ± 0.000`）と真正面から比較可能になりました（`GeoNet-Dev-SE3-Assoc` vs `LowRank-Dev-Assoc` 保全 `p=0.0039`、IIA `p=0.0020`；`GeoNet-Dev-TransOnly-Assoc` は `accC=0.205 ± 0.016`）。
- **Stage 3（案2：出力口ソケット Few-Shot 125→500 OOD）**：フル36素子公開（`0.424 ± 0.085`）から **`Socket-5D`** へボトルネック化することで、`GeoNet-Socket-5D`（39p）は OOD **`0.950 ± 0.050`**（`>=0.95` が `7/10`、vs Full36 `p=0.0020`）へ劇的向上。`GeoNet-Socket-20D` は `0.583 ± 0.100`、`LowRank-Socket-5D` は `0.935 ± 0.054`、`DenseSurgery-Socket-5D` は `0.954 ± 0.056`。
- **Stage 4A (Few-Shot FullState-108)**：`GeoNet`（39p）OOD/Test `accC=0.233 ± 0.053`（外乱不変率 `0.311`, Target Share `0.365`） vs `LowRank`（42p）`0.212 ± 0.024`（Share `0.329`, `p=0.3105`） vs `DenseSurgery`（1440p）`0.225 ± 0.036`（不変率 `0.283`, Share `0.358`, `accC p=0.8652`, Share `p=0.8457`）。
- **Stage 4B (Few-Shot Socket-5D)**：`GeoNet`（39p）OOD/Test `accC=0.377 ± 0.272`（外乱不変率 `0.395`, Target Share `0.417`） vs `LowRank`（42p）`0.413 ± 0.327`（Share `0.421`, `p=0.6250`） vs `DenseSurgery`（216p）`0.460 ± 0.286`（不変率 `0.480`, Share `0.511`, `accC p=0.2754`, Share `p=0.1934`）。
- **Stage 4C (Full-625 Socket-5D)**：`GeoNet`（39p）OOD/Test `accC=0.990 ± 0.033`（外乱不変率 `0.687`, Target Share `0.478`） vs `LowRank`（42p）`1.000 ± 0.000`（Share `0.612`, `p=1.0000`） vs `DenseSurgery`（216p）`1.000 ± 0.000`（不変率 `1.000`, Share `0.764`, `accC p=1.0000`, Share `p=0.0098`）。

