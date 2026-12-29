# Plan 1 & Plan 2 Report: Recipient Causal Localization, Diffusion Dynamics, and Fair Coupling-Budget Showdown

- **Generated**: 2026-12-28 21:58:33
- **Device / Runtime**: CPU-only (`torch 2.11.0+cu128`, `threads=12`, `N=48, D=20, T_MP=6, steps=3500`, `task_seed=2026`)
- **Phase 1 Scope**: Symmetric Donor × Recipient Localization Matrix (`n=10` ring pairs, 0%-overlap disjoint controls + Rank-5 RRR / Time-Shared bottlenecks), `t=0..5` per-module linear decoding trajectories (`n=10`), and Stage 1 continuous Redundant Dual-Pathway metrics (`seeds 110–119`).
- **Phase 2 Scope**: Dev-10 screening (`dev_init_seeds=220..229`) of 3 task-agnostic sparse GeoNet candidates → frozen **`GeoNet-Sparse*` = `S1_Wide_LearnSigma`** → Test-10 (`test_init_seeds=200..209`) 4-model showdown (`GeoNet-Base [165, box=1.5]`, `GeoNet-Sparse*`, `LowRankGRU-Matched [168]`, `DenseGRU-2592 [2,592 active / 2,640 raw]`).

## Phase 1: Symmetric Donor × Recipient Causal Localization & Diffusion Dynamics (Zero Retraining)

### 1.1 Symmetric Donor vs. Recipient Localization Matrix (Held-Out Unseen Test Pairs, `n = 10` Ring Pairs)

| Condition (Donor → Recipient) | Overlap w/ Target | `GeoNet` AB-Mean (`p` vs Main) | `DenseGRU` AB-Mean (`p` vs Main) |
|---|:---:|---|---|
| **`D_corr → R_corr` (Main)** | 100% / 100% | 0.618 ± 0.165 (—) | 0.824 ± 0.059 (—) |
| Donor: `D_wrong → R_corr` | 0% / 100% | 0.440 ± 0.123 (`p=0.0020`) | 0.561 ± 0.088 (`p=0.0020`) |
| Donor: `D_disjoint_rand → R_corr` | **0%** / 100% | 0.507 ± 0.142 (`p=0.0039`) | 0.704 ± 0.078 (`p=0.0059`) |
| Donor: `D_any_rand → R_corr` (old Ctrl 3b) | ~35–45% / 100% | 0.589 ± 0.165 (`p=0.0645`) | 0.810 ± 0.044 (`p=0.1055`) |
| **Recipient: `D_corr → R_wrong`** | 100% / **0%** | 0.000 ± 0.000 (`p=0.0020`) | 0.000 ± 0.000 (`p=0.0020`) |
| **Recipient: `D_corr → R_disjoint_rand`** | 100% / **0%** | 0.000 ± 0.000 (`p=0.0020`) | 0.000 ± 0.000 (`p=0.0020`) |
| **Recipient: `D_corr → R_any_rand`** | 100% / ~35–45% | 0.102 ± 0.055 (`p=0.0020`) | 0.007 ± 0.011 (`p=0.0020`) |

**Direct Donor-vs-Recipient Asymmetry Tests (Paired Wilcoxon, `n = 10`):**
- `GeoNet`: `D_disjoint` vs `R_disjoint` Δ=`+0.507` (`p=0.0020`); `D_wrong` vs `R_wrong` Δ=`+0.440` (`p=0.0020`); `D_any` vs `R_any` Δ=`+0.487` (`p=0.0020`)
- `DenseGRU`: `D_disjoint` vs `R_disjoint` Δ=`+0.704` (`p=0.0020`); `D_wrong` vs `R_wrong` Δ=`+0.561` (`p=0.0020`); `D_any` vs `R_any` Δ=`+0.803` (`p=0.0020`)

### 1.2 DOF-Restricted Linear Mapping Diagnostics (Rank-5 RRR & Time-Shared Ridge, Held-Out Test AB-Mean)

| Architecture & Map | `D_corr → R_corr` | `D_wrong → R_corr` (`p`) | `D_disjoint_rand → R_corr` (`p`) |
|---|---:|---|---|
| GeoNet: Full Per-Step Ridge | **0.618 ± 0.165** | 0.440 ± 0.123 (`p=0.0020`) | 0.507 ± 0.142 (`p=0.0039`) |
| GeoNet: Rank-5 RRR Bottleneck | **0.612 ± 0.158** | 0.438 ± 0.119 (`p=0.0020`) | 0.505 ± 0.144 (`p=0.0039`) |
| GeoNet: Time-Shared Single W | **0.565 ± 0.159** | 0.391 ± 0.126 (`p=0.0020`) | 0.455 ± 0.147 (`p=0.0039`) |
| DenseGRU: Full Per-Step Ridge | **0.824 ± 0.059** | 0.561 ± 0.088 (`p=0.0020`) | 0.704 ± 0.078 (`p=0.0059`) |
| DenseGRU: Rank-5 RRR Bottleneck | **0.797 ± 0.069** | 0.558 ± 0.086 (`p=0.0020`) | 0.688 ± 0.082 (`p=0.0098`) |
| DenseGRU: Time-Shared Single W | **0.730 ± 0.084** | 0.377 ± 0.074 (`p=0.0020`) | 0.527 ± 0.080 (`p=0.0020`) |

### 1.3 Message-Passing Timestep (`t = 0..5`) Linear Probe Accuracy (Held-Out Unseen Pairs, Chance = `0.200`, `n = 10`)

| Arch & Target | Source Module | `t = 0` | `t = 1` | `t = 2` | `t = 3` | `t = 4` | `t = 5` |
|---|---|---:|---:|---:|---:|---:|---:|
| GeoNet `yA` | Module `A` | 0.490 | 0.629 | 0.754 | 0.870 | 0.936 | 0.932 |
| GeoNet `yA` | Module `B` | 0.307 | 0.561 | 0.656 | 0.778 | 0.850 | 0.888 |
| GeoNet `yA` | Module `C` | 0.333 | 0.528 | 0.691 | 0.812 | 0.902 | 0.906 |
| GeoNet `yB` | Module `A` | 0.314 | 0.590 | 0.776 | 0.850 | 0.933 | 0.967 |
| GeoNet `yB` | Module `B` | 0.630 | 0.773 | 0.942 | 0.990 | 1.000 | 1.000 |
| GeoNet `yB` | Module `C` | 0.333 | 0.686 | 0.865 | 0.954 | 0.984 | 0.989 |
| DenseGRU `yA` | Module `A` | 0.553 | 0.713 | 0.870 | 0.878 | 0.870 | 0.882 |
| DenseGRU `yA` | Module `B` | 0.293 | 0.512 | 0.637 | 0.746 | 0.794 | 0.818 |
| DenseGRU `yA` | Module `C` | 0.361 | 0.620 | 0.730 | 0.833 | 0.870 | 0.896 |
| DenseGRU `yB` | Module `A` | 0.379 | 0.547 | 0.696 | 0.779 | 0.815 | 0.829 |
| DenseGRU `yB` | Module `B` | 0.520 | 0.763 | 0.876 | 0.932 | 0.941 | 0.933 |
| DenseGRU `yB` | Module `C` | 0.400 | 0.642 | 0.818 | 0.908 | 0.933 | 0.942 |

### 1.4 Stage 1 (`seeds 110–119`) Refined Continuous Dual-Pathway Re-Aggregation

Replacing the over-strong `NoBridge` label with continuous `Bridge_Retention = max(0, (cut_acc_C - 0.20) / 0.80)` and `Bypass_Drop = intact_acc_C - cut_acc_C`:

| Partition | Group | `Bypass_Drop` (`Mean ± SD`) | `Bridge_Retention` (`Mean ± SD`) | `IIA_Recovery` (`Mean ± SD`) | Refined Class Counts |
|---|---|---:|---:|---:|---|
| `voronoi` | Failed 6 Branches | 0.506 ± 0.230 | 0.367 ± 0.287 | 0.371 ± 0.075 | `Bypass_Dominated`:1, `Bypass_Masked_Bridge`:1, `Clean_Bridge`:13, `Redundant_Dual_Pathway`:5 |
| `voronoi` | Succeeded 14 Branches | 0.004 ± 0.011 | 0.995 ± 0.014 | 0.032 ± 0.062 | — |
| `func_cka_auto` | Failed 6 Branches | 0.409 ± 0.268 | 0.489 ± 0.335 | 0.295 ± 0.160 | `Bypass_Dominated`:1, `Clean_Bridge`:15, `Redundant_Dual_Pathway`:4 |
| `func_cka_auto` | Succeeded 14 Branches | 0.002 ± 0.004 | 0.998 ± 0.006 | 0.016 ± 0.034 | — |

| Failed Branch (`voronoi`) | Leak | Cut `acc_C` | `Bypass_Drop` | `Bridge_Retention` | IIA (`intact → cut`) | Refined Taxonomy |
|---|---:|---:|---:|---:|---|---|
| `s110-B` | 0.42 | 0.614 | 0.386 | 0.518 | 0.20 → 0.59 (+0.39) | `Redundant_Dual_Pathway` |
| `s112-A` | 0.26 | 0.430 | 0.570 | 0.288 | 0.00 → 0.43 (+0.42) | `Redundant_Dual_Pathway` |
| `s117-A` | 0.33 | 0.344 | 0.656 | 0.180 | 0.01 → 0.34 (+0.33) | `Redundant_Dual_Pathway` |
| `s118-A` | 0.22 | 0.264 | 0.736 | 0.080 | 0.00 → 0.26 (+0.26) | `Bypass_Dominated` |
| `s118-B` | 0.27 | 0.413 | 0.587 | 0.266 | 0.05 → 0.40 (+0.35) | `Redundant_Dual_Pathway` |
| `s119-A` | 0.23 | 0.898 | 0.102 | 0.872 | 0.44 → 0.91 (+0.47) | `Redundant_Dual_Pathway` |

## Phase 2: Fair Coupling-Budget & Sparsity Showdown (`Dev-10 → Test-10`)

### 2.1 Dev-10 Screening (`dev_init_seeds = 220..229`, `task_seed = 2026`, Zero Test-Seed Leakage)

- **Frozen Winner (`GeoNet-Sparse*`)**: **`S1_Wide_LearnSigma`** (Highest 0.5*(vor+auto) among >=9/10 solved candidates (['S1_Wide_LearnSigma']))

| Candidate | Coupling Params | Solved (`>=0.95`) | `voronoi` Macro IIA | `allport` Macro IIA | `func_cka_auto` IIA | **Selection Score `0.5*(vor+auto)`** | `ARI(F,V)` | `K/N` (`zero%`) | `leakC_max` |
|---|---:|:---:|---:|---:|---:|---:|---:|---|---:|
| `S1_Wide_LearnSigma` **(WINNER)** | 168 | 9/10 | 0.513 ± 0.280 | 0.700 ± 0.292 | 0.739 ± 0.335 | **0.626 ± 0.228** | 0.187 ± 0.080 | 0.08 (20%) | 0.365 ± 0.264 |
| `S2_Wide_Cutoff_LearnSigma` | 168 | 0/10 | 0.008 ± 0.010 | 0.008 ± 0.010 | 0.008 ± 0.010 | **0.008 ± 0.010** | -0.003 ± 0.008 | 0.00 (100%) | 0.000 ± 0.000 |
| `S3_Wide_Cutoff_Fixed045` | 165 | 3/10 | 0.290 ± 0.381 | 0.306 ± 0.372 | 0.275 ± 0.385 | **0.283 ± 0.382** | 0.003 ± 0.062 | 0.06 (99%) | 0.356 ± 0.475 |

### 2.2 Test-10 Four-Model Fair Showdown (`test_init_seeds = 200..209`, `task_seed = 2026`, `n = 10`)

*Note: `GeoNet-Base` uses the repository's original `GeoNetMultiPort` checkpoints (`box=1.5, sigma=0.6`, 165 coupling params, 5,000 total). For `LowRankGRU-Matched` (non-metric inner product, 168 coupling params), `voronoi`/`allport`/`ARI` are computed formally on its 3D latent vectors `(U, W_in, W_out)` to contrast arbitrary 3D vectors against true Euclidean distance coupling.*

| Model | Coupling Params (Total) | Solved | `K/N` (`zero%`) | `leakC` (`auto`/`vor`) | **`func_cka_auto` Self-IIA** | `voronoi` Macro IIA | `allport` Macro IIA | `ARI(F,V)` | **Transplant Main** | `D_disjoint → R_corr` (Gap) | `D_corr → R_disjoint` (Gap) |
|---|---:|:---:|---|---|---:|---:|---:|---:|---:|---|---|
| **GeoNet-Base** | 165 (5000) | 10/10 | 1.07 (0%) | 0.15 / 0.18 | **0.831 ± 0.210** | 0.757 ± 0.219 | 0.830 ± 0.189 | 0.436 ± 0.186 | **0.618 ± 0.165** | 0.503 (+0.115) | 0.000 (+0.618) |
| **GeoNet-Sparse*** | 168 (5003) | 7/10 | 0.04 (27%) | 0.23 / 0.34 | **0.571 ± 0.383** | 0.507 ± 0.297 | 0.653 ± 0.360 | 0.274 ± 0.180 | **0.462 ± 0.238** | 0.257 (+0.205) | 0.003 (+0.459) |
| **LowRankGRU-Matched** | 168 (5003) | 10/10 | 0.16 (0%) | 0.29 / 0.09 | **0.819 ± 0.288** | 0.895 ± 0.201 | 0.896 ± 0.201 | 0.338 ± 0.278 | **0.578 ± 0.211** | 0.399 (+0.179) | 0.005 (+0.573) |
| **DenseGRU-2592** | 2592 (7475) | 10/10 | 0.27 (0%) | 0.07 / — | **0.998 ± 0.003** | N/A | N/A | N/A | **0.824 ± 0.059** | 0.737 (+0.086) | 0.000 (+0.824) |

### 2.3 Key Pairwise Paired Wilcoxon Signed-Rank Tests (Test-10, `n = 10`, Two-Sided)

| Comparison (`X vs Y`) | `func_cka_auto` IIA (`Δ, p`) | `voronoi` IIA (`Δ, p`) | `ARI(F,V)` (`Δ, p`) | `K/N` (`Δ, p`) | Transplant Main (`Δ, p`) | Donor Spec. Gap (`Δ, p`) |
|---|---|---|---|---|---|---|
| `GeoNet-Sparse*` vs `GeoNet-Base` | -0.261 (`p=0.0488`) | -0.250 (`p=0.0840`) | -0.163 (`p=0.1055`) | -1.029 (`p=0.0020`) | -0.156 (`p=0.0488`) | +0.090 (`p=0.2324`) |
| `GeoNet-Sparse*` vs `LowRankGRU-Matched` (168p fair) | -0.248 (`p=0.2324`) | -0.388 (`p=0.0273`) | -0.064 (`p=0.6250`) | -0.116 (`p=0.0020`) | -0.116 (`p=0.2324`) | +0.026 (`p=0.7695`) |
| `GeoNet-Sparse*` vs `DenseGRU-2592` (16x budget) | -0.427 (`p=0.0840`) | — | — | -0.229 (`p=0.0020`) | -0.362 (`p=0.0039`) | +0.118 (`p=0.3223`) |
| `GeoNet-Base` vs `LowRankGRU-Matched` | +0.013 (`p=1.0000`) | -0.138 (`p=0.1309`) | +0.098 (`p=0.4316`) | +0.913 (`p=0.0020`) | +0.040 (`p=0.6953`) | -0.064 (`p=0.3223`) |
| `LowRankGRU-Matched` vs `DenseGRU-2592` | -0.179 (`p=0.0273`) | — | — | -0.113 (`p=0.0098`) | -0.246 (`p=0.0039`) | +0.092 (`p=0.1309`) |

## Phase 3: ソネット先生・オーパス先生共有用サマリー（日本語）

1. **案1（受け手側の因果局在性 vs ドナー側の情報拡散）**：
   - **重複 0% の厳密な対称比較**で、ドナー側を正解外ランダムへ変えても（`D_disjoint_rand → R_corr`）`GeoNet` `0.507 ± 0.142` / `DenseGRU` `0.704 ± 0.078` と相当残る一方、**レシピエント（書き換え先）を正解外ランダムへ変えると（`D_corr → R_disjoint_rand`）** `GeoNet` **`0.000 ± 0.000`**（`R_wrong`: `0.000 ± 0.000`） / `DenseGRU` **`0.000 ± 0.000`**（`R_wrong`: `0.000 ± 0.000`）へ劇的に崩壊しました（`D_disjoint` vs `R_disjoint` の非対称性検定：`GeoNet p=0.0020`, `DenseGRU p=0.0020`）。
   - **時刻別線形デコード（`t=0..5`）**：`t=0` では `yA` は主に Module A に局在（`GeoNet` A:`0.49` vs B:`0.31` / C:`0.33`；`DenseGRU` A:`0.55` vs B:`0.29` / C:`0.36`）しつつ、`t=2..5` の内部通信で他モジュールへ拡散（`t=5` 時点で `DenseGRU` B:`0.82`・C:`0.90`）することが可視化されました。これにより**「因果的実行部位（受け手側）は強く局在し、表現情報（ドナー側）は通信で拡散する」**という実体が確定しました。
   - **Stage 1 二重経路の精緻化**：失敗 6 枝（`voronoi`）は `Bypass_Drop = 0.506 ± 0.230` である一方、`Bridge_Retention = 0.367 ± 0.287` が残存しており、完全無橋ではなく「冗長な二重経路（`Redundant_Dual_Pathway`）」として記述するのが正確です。
2. **案2（結合パラメータ数・疎結合度を揃えた4モデル公平対決, Dev-10 `220..229` → Test-10 `200..209`）**：
   - Dev-10 自動選定で **`S1_Wide_LearnSigma`** が凍結され（Dev-10 収束 `9/10`, `vor=0.513`, `auto=0.739`）、テスト用 10 seed (`200..209`) で4モデルを直接比較しました。
   - **`GeoNet-Base`（165p）**：`K/N=1.07`, `auto IIA=0.831 ± 0.210`, `voronoi=0.757 ± 0.219`, `ARI=0.436 ± 0.186`, Transplant Main=`0.618 ± 0.165`
   - **`GeoNet-Sparse*`（168p）**：収束 `7/10`, `K/N=0.04`（厳密ゼロ率 `27%`）, `auto IIA=0.571 ± 0.383`, `voronoi=0.507 ± 0.297`, `ARI=0.274 ± 0.180`, Transplant Main=`0.462 ± 0.238`（ドナー特異性ギャップ `+0.205`）
   - **`LowRankGRU-Matched`（168p, 非空間同予算）**：収束 `10/10`, `K/N=0.16`, `auto IIA=0.819 ± 0.288`, 形式 `voronoi(U,W_out)=0.895 ± 0.201`, `ARI=0.338 ± 0.278`, Transplant Main=`0.578 ± 0.211`
   - **`DenseGRU-2592`（2,592p, 16倍予算上限）**：収束 `10/10`, `K/N=0.27`, `auto IIA=0.998 ± 0.003`, Transplant Main=`0.824 ± 0.059`
   - **主要検定（Test-10）**：`GeoNet-Sparse*` vs `GeoNet-Base`（`auto IIA p=0.0488`, `voronoi p=0.0840`, `K/N p=0.0020`, `Transplant p=0.0488`）；`GeoNet-Sparse*` vs `LowRankGRU-Matched`（168p 公平対決：`auto IIA p=0.2324`, `voronoi p=0.0273`, `Transplant p=0.2324`）；`GeoNet-Sparse*` vs `DenseGRU-2592`（`auto IIA p=0.0840`, `Transplant p=0.0039`）。

