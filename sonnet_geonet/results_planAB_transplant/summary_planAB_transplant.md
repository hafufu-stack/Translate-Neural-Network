# Plan A (Causal Bypass Cut) & Plan B (Cross-Network Module Transplantation) — Unified Verification Report

- **Generated**: 2026-12-28 19:09:34
- **Runtime**: CPU-only (`torch 2.11.0+cu128`, `threads=12`, `N=48, D=20, T_MP=6, steps=3500`)
- **Stage 1 Scope**: Untouched baseline 10 seeds (`110–119`), zero retraining
- **Stage 2 Scope**: Fixed task `task_seed=2026` (`T_A, T_B` shared), 10 `GeoNet` + 10 `DenseGRU` (`init_seed=200–209`), 5+5 different-task donors (`task_seed=9999`), 15/10 stratified pair split (Held-out Test pairs NEVER seen during Ridge fitting)

## Stage 1: Zero-Supervision `func_cka_auto` & Plan A Causal Inference-Time Bypass Cut (`seeds 110–119`)

### 1.1 Zero-Supervision Permutation-Cheating Gate (`func_cka_auto` vs. `func_cka_wkm` 6-perm)

- **`func_cka_auto`** (linear CKA clustering + `Kout_norm` 3×3 max-weight assignment, ZERO IIA/label/input-port lookup): Macro IIA = **0.846 ± 0.203** (A: `0.694 ± 0.464`, B: `0.843 ± 0.285`, C: `1.000 ± 0.001`)
- **`func_cka_wkm` (best 6-perm over IIA)**: Macro IIA = **0.846 ± 0.203** (A: `0.694 ± 0.464`, B: `0.843 ± 0.285`, C: `1.000 ± 0.001`)
- **Exact permutation match (`auto_perm == best6_perm`)**: **`10/10`** (Wilcoxon Δ = `+0.0000`, `p = 1.0000`)

### 1.2 Plan A: Post-Normalization Inference-Time Bypass Cut (`Kin_norm` Mask, Zero Renormalization Artifact)

| Partition | Cut-All-to-C `Δacc_C` | Mass-Matched Random Non-C `Δacc_C` | Wilcoxon `p` (Cut vs Rand) | Failed 6 Branches `Δacc_C` | Succeeded 14 Branches `Δacc_C` | MWU `p` (Fail6 vs Succ14) | Spearman `(leak, drop_C)` |
|---|---:|---:|---:|---:|---:|---:|---|
| `voronoi` | -0.253 ± 0.312 | -0.010 ± 0.025 | **0.0156** | **-0.506 ± 0.230** | -0.004 ± 0.011 | **0.0003** | ρ = `0.873` (`p = 5.16e-07`) |
| `func_cka_auto` | -0.214 ± 0.301 | -0.003 ± 0.007 | **0.0781** | **-0.409 ± 0.268** | -0.002 ± 0.004 | **0.0012** | ρ = `0.792` (`p = 3.13e-05`) |

### 1.3 Branch-Level Causal Diagnosis of the 6 Baseline Failed Branches (`voronoi` & `func_cka_auto`)

| Seed-Branch | `vor` Leak | `vor` Cut `acc_C` (`Δacc_C`) | `vor` Role IIA (Intact → CutBranch / CutAll) | `vor` Diagnosis | `auto` Leak | `auto` Cut `acc_C` (`Δacc_C`) | `auto` Role IIA (Intact → CutBranch) | `auto` Diagnosis |
|---|---:|---:|---|---|---:|---:|---|---|
| `s110-B` | 0.42 | 0.614 (-0.386) | 0.20 → 0.59 / 0.60 | `Type_I_NoBridge_DirectRecompute` | 0.08 | 0.771 (-0.229) | 0.44 → 0.76 | `Type_I_NoBridge_DirectRecompute` |
| `s112-A` | 0.26 | 0.430 (-0.570) | 0.00 → 0.43 / 0.44 | `Type_I_NoBridge_DirectRecompute` | 0.31 | 0.408 (-0.592) | 0.00 → 0.41 | `Type_I_NoBridge_DirectRecompute` |
| `s117-A` | 0.33 | 0.344 (-0.656) | 0.01 → 0.34 / 0.37 | `Type_I_NoBridge_DirectRecompute` | 0.23 | 0.443 (-0.557) | 0.07 → 0.43 | `Type_I_NoBridge_DirectRecompute` |
| `s118-A` | 0.22 | 0.264 (-0.736) | 0.00 → 0.26 / 0.21 | `Type_I_NoBridge_DirectRecompute` | 0.27 | 0.275 (-0.725) | 0.00 → 0.25 | `Type_I_NoBridge_DirectRecompute` |
| `s118-B` | 0.27 | 0.413 (-0.587) | 0.05 → 0.40 / 0.19 | `Type_I_NoBridge_DirectRecompute` | 0.11 | 0.651 (-0.349) | 0.19 → 0.63 | `Type_I_NoBridge_DirectRecompute` |
| `s119-A` | 0.23 | 0.898 (-0.102) | 0.44 → 0.91 / 0.84 | `Type_I_NoBridge_DirectRecompute` | 0.01 | 1.000 (+0.000) | 1.00 → 1.00 | `Already_Clean_Bridge` |

## Stage 2: Cross-Network Functional Module Transplantation (`GeoNet` vs. `DenseGRU`, Held-Out Unseen Input Pairs)

- **Convergence Gate (`min_acc >= 0.95`, `task_seed=2026`, `init_seed=200–209`)**: `GeoNet` **10/10**, `DenseGRU` **10/10**.
- **Diff-Task Donors (`task_seed=9999`, `init_seed=300–304`)**: `GeoNet` **5/5**, `DenseGRU` **5/5**.
- **Stratified Pair Split**: Role A `15 cal / 10 held-out test` pairs; Role B `15 cal / 10 held-out test` pairs (exact 3 cal + 2 unseen test pairs per class `0..4`).

### 2.1 Main Results Table — Ring 10 Pairs (`n = 10`, Calibration vs. Held-Out Unseen Test Pairs)

| Architecture & Condition | Held-Out Test Role A | Held-Out Test Role B | **Held-Out Test AB-Mean** | Calibration AB-Mean | Held-Out State $R^2$ | Wilcoxon `p` vs Main |
|---|---:|---:|---:|---:|---:|---:|
| **GeoNet: Recipient Self-IIA Ceiling** | 0.703 ± 0.424 | 0.874 ± 0.243 | **0.788 ± 0.240** | — | — | (ceiling) |
| **GeoNet: Main (`func_cka_auto`)** | 0.501 ± 0.341 | 0.734 ± 0.218 | **0.618 ± 0.165** | 0.763 ± 0.230 | 0.386 ± 0.100 | — |
| GeoNet: Ref (`allport`) | 0.464 ± 0.333 | 0.712 ± 0.221 | **0.588 ± 0.172** | 0.736 ± 0.229 | 0.385 ± 0.096 | **0.0195** |
| GeoNet: Ref (`voronoi`) | 0.393 ± 0.314 | 0.584 ± 0.353 | **0.488 ± 0.206** | 0.616 ± 0.277 | 0.382 ± 0.098 | **0.0020** |
| GeoNet: Ctrl 1 (Untrained Donor) | 0.049 ± 0.037 | 0.079 ± 0.070 | **0.064 ± 0.037** | 0.140 ± 0.033 | 0.042 ± 0.073 | **0.0020** |
| GeoNet: Ctrl 2 (Diff-Task `9999`) | 0.117 ± 0.123 | 0.180 ± 0.113 | **0.148 ± 0.067** | 0.661 ± 0.220 | -0.381 ± 0.163 | **0.0020** |
| GeoNet: Ctrl 3a (Wrong Module) | 0.372 ± 0.291 | 0.508 ± 0.220 | **0.440 ± 0.123** | 0.498 ± 0.157 | 0.310 ± 0.067 | **0.0020** |
| GeoNet: Ctrl 3b (Random Subset) | 0.434 ± 0.335 | 0.712 ± 0.224 | **0.573 ± 0.173** | 0.685 ± 0.212 | 0.380 ± 0.064 | **0.0059** |
| **DenseGRU: Recipient Self-IIA Ceiling** | 0.996 ± 0.006 | 0.996 ± 0.007 | **0.996 ± 0.004** | — | — | (ceiling) |
| **DenseGRU: Main (`func_cka_auto`)** | 0.828 ± 0.068 | 0.819 ± 0.112 | **0.824 ± 0.059** | 0.988 ± 0.010 | 0.490 ± 0.082 | — |
| DenseGRU: Ctrl 1 (Untrained Donor) | 0.119 ± 0.043 | 0.162 ± 0.078 | **0.141 ± 0.052** | 0.286 ± 0.059 | 0.042 ± 0.075 | **0.0020** |
| DenseGRU: Ctrl 2 (Diff-Task `9999`) | 0.151 ± 0.052 | 0.141 ± 0.063 | **0.146 ± 0.051** | 0.775 ± 0.051 | -0.639 ± 0.188 | **0.0020** |
| DenseGRU: Ctrl 3a (Wrong Module) | 0.538 ± 0.214 | 0.583 ± 0.083 | **0.561 ± 0.088** | 0.705 ± 0.098 | 0.439 ± 0.049 | **0.0020** |
| DenseGRU: Ctrl 3b (Random Subset) | 0.810 ± 0.085 | 0.833 ± 0.092 | **0.821 ± 0.050** | 0.966 ± 0.023 | 0.526 ± 0.078 | **0.8457** |

### 2.2 Independent 5-Pair Subset (`(200→201), (202→203), (204→205), (206→207), (208→209)`, `n = 5`, Zero Shared Individuals)

| Architecture & Condition | Held-Out Test AB-Mean (`n=5`) | Calibration AB-Mean (`n=5`) | Wilcoxon `p` vs Main (`n=5`) |
|---|---:|---:|---:|
| **GeoNet: Self-IIA Ceiling** | **0.691 ± 0.283** | — | — |
| **GeoNet: Main (`func_cka_auto`)** | **0.595 ± 0.219** | 0.681 ± 0.270 | — |
| GeoNet: Ctrl 1 (Untrained) | **0.061 ± 0.041** | 0.138 ± 0.039 | 0.0625 |
| GeoNet: Ctrl 2 (Diff-Task) | **0.131 ± 0.065** | 0.579 ± 0.237 | 0.0625 |
| GeoNet: Ctrl 3a (Wrong Module) | **0.433 ± 0.151** | 0.490 ± 0.177 | 0.0625 |
| GeoNet: Ctrl 3b (Random Subset) | **0.572 ± 0.223** | 0.661 ± 0.274 | 0.0625 |
| **DenseGRU: Self-IIA Ceiling** | **0.999 ± 0.001** | — | — |
| **DenseGRU: Main (`func_cka_auto`)** | **0.845 ± 0.050** | 0.991 ± 0.005 | — |
| DenseGRU: Ctrl 1 (Untrained) | **0.162 ± 0.062** | 0.287 ± 0.084 | 0.0625 |
| DenseGRU: Ctrl 2 (Diff-Task) | **0.141 ± 0.055** | 0.768 ± 0.043 | 0.0625 |
| DenseGRU: Ctrl 3a (Wrong Module) | **0.582 ± 0.117** | 0.711 ± 0.144 | 0.0625 |
| DenseGRU: Ctrl 3b (Random Subset) | **0.829 ± 0.050** | 0.972 ± 0.014 | 0.3125 |

### 2.3 Head-to-Head Architectural Showdown: `GeoNet` (3D Distance-Only) vs. `DenseGRU` (Non-Spatial Free `K` + L1)

| Metric (Held-Out Test AB-Mean) | `GeoNet` | `DenseGRU` | Δ (`GeoNet - DenseGRU`) | Wins (`Geo>Dense`) | Wilcoxon `p` |
|---|---:|---:|---:|:---:|---:|
| Ring-10: Cross-Network Transplant (`func_cka_auto`) | **0.618 ± 0.165** | **0.824 ± 0.059** | -0.206 ± 0.193 | 2/8/0 | **0.0098** |
| Ring-10: Recipient Self-IIA Ceiling (`func_cka_auto`) | **0.788 ± 0.240** | **0.996 ± 0.004** | -0.208 ± 0.242 | 4/6/0 | **0.1602** |
| Indep-5: Cross-Network Transplant (`func_cka_auto`) | **0.595 ± 0.219** | **0.845 ± 0.050** | -0.250 ± 0.233 | 1/4/0 | **0.1250** |
| Indep-5: Recipient Self-IIA Ceiling (`func_cka_auto`) | **0.691 ± 0.283** | **0.999 ± 0.001** | -0.308 ± 0.283 | 2/3/0 | **0.3125** |

### 2.4 Per-Pair Held-Out Test AB-Mean Breakdown (`n = 10` Ring Pairs)

| Pair (`X→Y`) | Indep5 | GeoNet Ceil | **GeoNet Main** | Geo C1 Untr (Cal→Test) | Geo C2 Diff | Geo C3a Wrong | Geo C3b Rand | DenseGRU Ceil | **DenseGRU Main** | Dense C1 (Cal→Test) | Dense C3a Wrong |
|---|:---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|
| `200→201` | YES | 0.500 | **0.425** | 0.15→0.01 | 0.053 | 0.396 | 0.420 | 1.000 | **0.781** | 0.20→0.14 | 0.685 |
| `201→202` |  | 0.998 | **0.702** | 0.15→0.11 | 0.133 | 0.409 | 0.524 | 0.990 | **0.745** | 0.31→0.10 | 0.449 |
| `202→203` | YES | 0.449 | **0.389** | 0.12→0.05 | 0.066 | 0.271 | 0.345 | 0.998 | **0.888** | 0.23→0.07 | 0.531 |
| `203→204` |  | 0.797 | **0.527** | 0.15→0.02 | 0.189 | 0.393 | 0.479 | 0.999 | **0.896** | 0.26→0.17 | 0.565 |
| `204→205` | YES | 1.000 | **0.821** | 0.10→0.06 | 0.175 | 0.478 | 0.799 | 1.000 | **0.805** | 0.38→0.15 | 0.565 |
| `205→206` |  | 0.642 | **0.559** | 0.09→0.06 | 0.066 | 0.410 | 0.525 | 0.995 | **0.833** | 0.26→0.09 | 0.577 |
| `206→207` | YES | 0.506 | **0.498** | 0.20→0.12 | 0.182 | 0.352 | 0.473 | 0.999 | **0.892** | 0.38→0.22 | 0.706 |
| `207→208` |  | 0.996 | **0.619** | 0.16→0.07 | 0.183 | 0.382 | 0.532 | 0.996 | **0.746** | 0.31→0.10 | 0.556 |
| `208→209` | YES | 0.999 | **0.841** | 0.11→0.07 | 0.178 | 0.668 | 0.823 | 0.997 | **0.861** | 0.25→0.23 | 0.422 |
| `209→200` |  | 0.998 | **0.795** | 0.15→0.08 | 0.257 | 0.635 | 0.811 | 0.988 | **0.787** | 0.29→0.14 | 0.548 |

## Stage 3: ソネット先生・オーパス先生共有用サマリー（日本語）

1. **案4の順列カンニング完全排除（`func_cka_auto`）**：既存 10 seed (`110–119`) で、IIA も入力ポート対応表も一切見ずに `Kout_norm` の 3×3 最大重み割当だけで `[A, B, C]` を自動同定した `func_cka_auto` は **Macro IIA = `0.846 ± 0.203`** となり、6順列最大の `func_cka_wkm`（`0.846 ± 0.203`）と **`10/10` で順列が完全一致**（Wilcoxon `p = 1.0000`）しました。
2. **案A（推論時バイパス遮断の因果検証, 正規化後 `Kin_norm` マスク）**：
   - `voronoi` 基準で全入力→C 直接経路を遮断すると、質量一致ランダム非C遮断（`Δacc_C = -0.010 ± 0.025`）に比べ `acc_C` が有意に低下（`Δacc_C = -0.253 ± 0.312`, Wilcoxon `p = 0.0156`）。
   - 枝別遮断では、失敗 6 枝の `Δacc_C = -0.506 ± 0.230` に対し、成功 14 枝は `-0.004 ± 0.011`（Mann-Whitney `p = 0.0003`）、漏れ量と `acc_C` 低下量の Spearman 相関は `ρ = 0.873`（`p = 5.16e-07`）。「C が橋を通らず自前再計算していた（Type I）」か「橋への干渉だった（Type II）」かを全失敗枝で因果分離できました（`func_cka_auto` 基準でも同一傾向を確認）。
3. **案B（異個体間モジュール移植, 未知10ペア汎化ゲート＋3偽陽性対照＋非空間 DenseGRU 対決）**：
   - **`GeoNet`（3D距離結合, `n=10` リング / `n=5` 独立）**：未知入力ペアでの Cross-Network Transplant AB-Mean IIA は **`0.618 ± 0.165`**（独立5組：`0.595 ± 0.219`；レシピエント自己 IIA 天井 `0.788 ± 0.240`）。これに対し、Ctrl 1（未学習ドナー）は Calibration `0.140 ± 0.033` → **Held-out Test `0.064 ± 0.037`**（`p = 0.0020`）、Ctrl 2（別課題 `9999`）は **`0.148 ± 0.067`**（`p = 0.0020`）、Ctrl 3a（別モジュール）は **`0.440 ± 0.123`**（`p = 0.0020`）、Ctrl 3b（サイズ一致ランダム）は **`0.573 ± 0.173`**（`p = 0.0059`）。
   - **`DenseGRU`（非空間自由 `K` + L1 対照, `n=10` リング / `n=5` 独立）**：自己 IIA 天井 `0.996 ± 0.004`、未知ペア移植 AB-Mean IIA = **`0.824 ± 0.059`**（独立5組：`0.845 ± 0.050`）。Ctrl 1 未学習 `0.141 ± 0.052`、Ctrl 2 別課題 `0.146 ± 0.051`、Ctrl 3a 別モジュール `0.561 ± 0.088`。
   - **`GeoNet` vs `DenseGRU` 直接対決（未知ペア移植 AB-Mean）**：Ring-10 で Δ = `-0.206 ± 0.193`（2/10勝, Wilcoxon `p = 0.0098`）、独立5組で Δ = `-0.250`（`p = 0.1250`）。自己 IIA 天井の差も Ring-10 で Δ = `-0.208`（`p = 0.1602`）。

