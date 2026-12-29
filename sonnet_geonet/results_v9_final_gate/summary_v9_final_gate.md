# V9 Final Gate Verification & Claims Audit Report

- **Generated**: 2026-12-30 04:37:49
- **Runtime**: CPU-only (`torch 2.11.0+cu128`, `max_workers=2`, `6` threads/worker)
- **Compute Time**: Stage A `13397.9s` + Stage B `5185.7s`
- **Figures**: `figures/fig_v9_switch_budget.{pdf,png}`, `figures/fig_v9_dev_grafting_and_sockets.{pdf,png}`, `figures/fig_v9_cortical_coexistence_and_grid.{pdf,png}`
- **Carbon High Workflow**: `.agent/workflows/v9-paper-carbon.md`

## Stage A: Dynamic Port-Budget Switchboard (10-Seed Statistical Gate & Unit-Ball Confined M=8 Scaling)

| Condition | `M` | `N` | `T` | `n` | Static Ceil | **Accuracy (`Mean ± SD`, Med)** | Coverage (`Mean ± SD`) | `>Ceil` / `>=0.95` | Final `||p_T||` |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| `A1_M4_N4_dynamic` | 4 | 4 | 8 | 10 | 0.60 | **0.660 ± 0.136** (med 0.602) | 0.600 ± 0.130 | 4/10 / 0/10 | 3.649 |
| `A1_M4_N4_static` | 4 | 4 | 8 | 10 | 0.60 | **0.601 ± 0.002** (med 0.602) | 0.502 ± 0.002 | 0/10 / 0/10 | 0.000 |
| `A2_M4_N4_dynamic_confined_T8` | 4 | 4 | 8 | 10 | 0.60 | **0.801 ± 0.096** (med 0.801) | 0.751 ± 0.119 | 9/10 / 1/10 | 1.000 |
| `A2_M4_N4_static_norm_T8` | 4 | 4 | 8 | 10 | 0.60 | **0.601 ± 0.002** (med 0.601) | 0.502 ± 0.002 | 0/10 / 0/10 | 0.000 |
| `A2_M8_N16_static_norm_T8` | 8 | 16 | 8 | 5 | 1.00 | **1.000 ± 0.000** (med 1.000) | 1.000 ± 0.000 | 0/5 / 5/5 | 0.000 |
| `A2_M8_N8_static_norm_T8` | 8 | 8 | 8 | 5 | 0.60 | **0.599 ± 0.003** (med 0.599) | 0.501 ± 0.002 | 0/5 / 0/5 | 0.000 |
| `A2_M8_N8_dynamic_confined_T8` | 8 | 8 | 8 | 5 | 0.60 | **0.500 ± 0.283** (med 0.398) | 0.550 ± 0.288 | 1/5 / 1/5 | 1.000 |
| `A2_M8_N8_dynamic_confined_T12` | 8 | 8 | 12 | 5 | 0.60 | **0.566 ± 0.259** (med 0.602) | 0.626 ± 0.266 | 2/5 / 0/5 | 1.000 |

**Stage A Paired Wilcoxon Tests:**

| Comparison | `n` | Accuracy (`Δ, wins, p`) | Coverage (`Δ, p`) |
|---|---:|---|---|
| `A1_M4N4_dynamic_vs_static_n10` | 10 | +0.059 (6/10 wins, `p=0.4316`) | +0.099 (`p=0.1934`) |
| `A2_M4N4_confined_vs_static_norm_n10` | 10 | +0.200 (9/10 wins, `p=0.0039`) | +0.249 (`p=0.0039`) |
| `A2_M4N4_confined_vs_A1_unconfined_n10` | 10 | +0.140 (8/10 wins, `p=0.0977`) | +0.150 (`p=0.1211`) |
| `A2_M8N8_confinedT8_vs_static_norm_n5` | 5 | -0.100 (1/5 wins, `p=0.6250`) | +0.049 (`p=1.0000`) |
| `A2_M8N8_confinedT12_vs_static_norm_n5` | 5 | -0.033 (3/5 wins, `p=1.0000`) | +0.126 (`p=0.3125`) |
| `A2_M8N8_confinedT12_vs_confinedT8_n5` | 5 | +0.066 (3/5 wins, `p=0.8125`) | +0.076 (`p=1.0000`) |

- **Late-Phase Coverage Gain (`t=4 -> end`, `M=4, N=4`, `n=10`)**: A1 Unconfined = `0.000 ± 0.000` (final `||p_T|| = 3.649 ± 0.163`) vs. A2 Confined = `0.000 ± 0.000` (final `||p_T|| = 1.000 ± 0.000`, gain Wilcoxon `p=1.0000`).

## Stage B1: Unmasked Single-Sheet Multi-Specialist Coexistence & Grafting (`M = 2, 4, 6`, Online Distractors, `n = 10`)

- Fixed physical scale across all `M`: Octahedral radius `R = 3.5`, frozen specialist `sigma_old = 0.6`, developmental Bridge C `sigma_c = 1.0`, blind C origin `U(-0.4, 0.4)^3`.

| `M` | Model | Coupling p | **All-M Coex (`Mean ± SD`)** | **Final `accC`** (5 Online Draws) | **Distractor Inv.** | **Graft IIA (`S0, S1`)** | Target Share |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | **GeoNet-Sheet** | 39 | **1.000 ± 0.000** | **1.000 ± 0.000** | 1.000 ± 0.000 | **1.000 ± 0.000** | 1.000 ± 0.000 |
| 2 | **LowRank-Sheet** | 41 | **0.764 ± 0.146** | **0.997 ± 0.005** | 1.000 ± 0.000 | **0.347 ± 0.279** | 1.000 ± 0.000 |
| 2 | **Dense-OracleSurgery** | 612 | **1.000 ± 0.000** | **1.000 ± 0.000** | 1.000 ± 0.000 | **1.000 ± 0.000** | 1.000 ± 0.000 |
| 4 | **GeoNet-Sheet** | 39 | **0.999 ± 0.003** | **1.000 ± 0.000** | 1.000 ± 0.000 | **0.996 ± 0.012** | 0.877 ± 0.044 |
| 4 | **LowRank-Sheet** | 41 | **0.466 ± 0.074** | **0.402 ± 0.284** | 0.529 ± 0.178 | **0.067 ± 0.038** | 0.520 ± 0.059 |
| 4 | **Dense-OracleSurgery** | 1080 | **1.000 ± 0.000** | **1.000 ± 0.000** | 1.000 ± 0.000 | **1.000 ± 0.000** | 0.904 ± 0.010 |
| 6 | **GeoNet-Sheet** | 39 | **0.996 ± 0.008** | **1.000 ± 0.000** | 1.000 ± 0.000 | **0.988 ± 0.036** | 0.690 ± 0.066 |
| 6 | **LowRank-Sheet** | 41 | **0.341 ± 0.044** | **0.261 ± 0.103** | 0.404 ± 0.101 | **0.025 ± 0.013** | 0.334 ± 0.057 |
| 6 | **Dense-OracleSurgery** | 1548 | **1.000 ± 0.000** | **1.000 ± 0.000** | 1.000 ± 0.000 | **1.000 ± 0.000** | 0.871 ± 0.012 |

**Stage B1 Paired Wilcoxon Tests (`n = 10`):**

| `M` | Comparison | All-M Coex (`Δ, p`) | Final `accC` (`Δ, p`) | Distractor Inv. (`Δ, p`) | Graft IIA (`Δ, p`) |
|---:|---|---|---|---|---|
| 2 | `GeoNet-Sheet vs LowRank-Sheet` | +0.236 (`p=0.0039`) | +0.003 (`p=0.0625`) | +0.000 (`p=1.0000`) | +0.653 (`p=0.0020`) |
| 2 | `GeoNet-Sheet vs Dense-OracleSurgery` | +0.000 (`p=1.0000`) | +0.000 (`p=1.0000`) | +0.000 (`p=1.0000`) | -0.000 (`p=1.0000`) |
| 2 | `LowRank-Sheet vs Dense-OracleSurgery` | -0.236 (`p=0.0039`) | -0.003 (`p=0.0625`) | +0.000 (`p=1.0000`) | -0.653 (`p=0.0020`) |
| 4 | `GeoNet-Sheet vs LowRank-Sheet` | +0.533 (`p=0.0020`) | +0.598 (`p=0.0020`) | +0.471 (`p=0.0020`) | +0.929 (`p=0.0020`) |
| 4 | `GeoNet-Sheet vs Dense-OracleSurgery` | -0.001 (`p=1.0000`) | +0.000 (`p=1.0000`) | +0.000 (`p=1.0000`) | -0.004 (`p=0.5000`) |
| 4 | `LowRank-Sheet vs Dense-OracleSurgery` | -0.534 (`p=0.0020`) | -0.598 (`p=0.0020`) | -0.471 (`p=0.0020`) | -0.933 (`p=0.0020`) |
| 6 | `GeoNet-Sheet vs LowRank-Sheet` | +0.654 (`p=0.0020`) | +0.739 (`p=0.0020`) | +0.596 (`p=0.0020`) | +0.963 (`p=0.0020`) |
| 6 | `GeoNet-Sheet vs Dense-OracleSurgery` | -0.004 (`p=0.2500`) | +0.000 (`p=1.0000`) | +0.000 (`p=1.0000`) | -0.012 (`p=0.2500`) |
| 6 | `LowRank-Sheet vs Dense-OracleSurgery` | -0.659 (`p=0.0020`) | -0.739 (`p=0.0020`) | -0.596 (`p=0.0020`) | -0.975 (`p=0.0020`) |

## Stage B2: 2D Cortical Grid Socket-5D Selectivity (`M = 9 [3×3]`, `M = 16 [4×4]`, Online Stochastic Distractors, `n = 10`)

| Regime | Model | Coupling p | **OOD / Test `accC`** (Med) | `>=0.95` | **Distractor Inv.** | **Target Share** (Iso) | AUC | Final Centroid Dist |
|---|---|---:|---|:---:|---:|---:|---:|---:|
| `M9_FewShot64` | **geonet** | 39 | **0.853 ± 0.061** (med 0.854) | 0/10 | 0.897 ± 0.033 | **0.641 ± 0.019** (0.222) | 0.785 ± 0.061 | 0.677 (init 0.55) |
| `M9_FewShot64` | **lowrank** | 42 | **0.446 ± 0.194** (med 0.371) | 0/10 | 0.507 ± 0.189 | **0.271 ± 0.030** (0.222) | 0.336 ± 0.092 | — |
| `M9_FewShot64` | **dense_surgery** | 252 | **0.835 ± 0.065** (med 0.854) | 0/10 | 0.950 ± 0.021 | **0.798 ± 0.021** (0.222) | 0.769 ± 0.058 | — |
| `M9_FewShot125` | **geonet** | 39 | **0.992 ± 0.009** (med 0.996) | 10/10 | 0.989 ± 0.010 | **0.627 ± 0.016** (0.222) | 0.911 ± 0.015 | 0.764 (init 0.55) |
| `M9_FewShot125` | **lowrank** | 42 | **0.824 ± 0.266** (med 0.983) | 7/10 | 0.807 ± 0.281 | **0.253 ± 0.038** (0.222) | 0.517 ± 0.134 | — |
| `M9_FewShot125` | **dense_surgery** | 252 | **0.968 ± 0.025** (med 0.970) | 8/10 | 0.989 ± 0.008 | **0.807 ± 0.018** (0.222) | 0.889 ± 0.020 | — |
| `M16_FewShot64` | **geonet** | 39 | **0.868 ± 0.052** (med 0.862) | 1/10 | 0.907 ± 0.030 | **0.637 ± 0.017** (0.125) | 0.795 ± 0.058 | 0.891 (init 0.95) |
| `M16_FewShot64` | **lowrank** | 42 | **0.823 ± 0.220** (med 0.907) | 1/10 | 0.846 ± 0.196 | **0.171 ± 0.018** (0.125) | 0.592 ± 0.161 | — |
| `M16_FewShot64` | **dense_surgery** | 336 | **0.843 ± 0.074** (med 0.875) | 0/10 | 0.951 ± 0.021 | **0.693 ± 0.051** (0.125) | 0.774 ± 0.060 | — |
| `M16_FewShot125` | **geonet** | 39 | **0.989 ± 0.011** (med 0.992) | 10/10 | 0.985 ± 0.011 | **0.620 ± 0.038** (0.125) | 0.897 ± 0.027 | 1.055 (init 0.95) |
| `M16_FewShot125` | **lowrank** | 42 | **0.763 ± 0.372** (med 0.992) | 7/10 | 0.808 ± 0.303 | **0.169 ± 0.027** (0.125) | 0.576 ± 0.258 | — |
| `M16_FewShot125` | **dense_surgery** | 336 | **0.972 ± 0.027** (med 0.982) | 9/10 | 0.988 ± 0.008 | **0.712 ± 0.040** (0.125) | 0.884 ± 0.021 | — |
| `M16_Full625` | **geonet** | 39 | **0.520 ± 0.413** (med 0.200) | 4/10 | 1.000 ± 0.001 | **0.331 ± 0.241** (0.125) | 0.477 ± 0.358 | 1.107 (init 0.95) |
| `M16_Full625` | **lowrank** | 42 | **0.292 ± 0.252** (med 0.200) | 1/10 | 0.920 ± 0.245 | **0.147 ± 0.051** (0.125) | 0.271 ± 0.193 | — |
| `M16_Full625` | **dense_surgery** | 336 | **0.680 ± 0.413** (med 1.000) | 6/10 | 0.931 ± 0.146 | **0.453 ± 0.283** (0.125) | 0.586 ± 0.332 | — |

**Stage B2 Paired Wilcoxon Tests (`n = 10`):**

| Regime | Comparison | OOD `accC` (`Δ, p`) | Distractor Inv. (`Δ, p`) | Target Share (`Δ, p`) | AUC (`Δ, p`) |
|---|---|---|---|---|---|
| `M9_FewShot64` | `geonet vs lowrank` | +0.407 (`p=0.0039`) | +0.390 (`p=0.0020`) | +0.370 (`p=0.0020`) | +0.449 (`p=0.0020`) |
| `M9_FewShot64` | `geonet vs dense_surgery` | +0.018 (`p=0.4316`) | -0.053 (`p=0.0020`) | -0.158 (`p=0.0020`) | +0.017 (`p=0.5566`) |
| `M9_FewShot64` | `lowrank vs dense_surgery` | -0.389 (`p=0.0039`) | -0.443 (`p=0.0020`) | -0.528 (`p=0.0020`) | -0.433 (`p=0.0020`) |
| `M9_FewShot125` | `geonet vs lowrank` | +0.169 (`p=0.0137`) | +0.182 (`p=0.0195`) | +0.375 (`p=0.0020`) | +0.395 (`p=0.0020`) |
| `M9_FewShot125` | `geonet vs dense_surgery` | +0.024 (`p=0.0039`) | +0.000 (`p=1.0000`) | -0.180 (`p=0.0020`) | +0.022 (`p=0.0137`) |
| `M9_FewShot125` | `lowrank vs dense_surgery` | -0.144 (`p=0.6250`) | -0.182 (`p=0.0059`) | -0.555 (`p=0.0020`) | -0.373 (`p=0.0020`) |
| `M16_FewShot64` | `geonet vs lowrank` | +0.045 (`p=0.8457`) | +0.061 (`p=0.7695`) | +0.466 (`p=0.0020`) | +0.203 (`p=0.0020`) |
| `M16_FewShot64` | `geonet vs dense_surgery` | +0.025 (`p=0.4922`) | -0.044 (`p=0.0098`) | -0.055 (`p=0.0098`) | +0.020 (`p=0.5566`) |
| `M16_FewShot64` | `lowrank vs dense_surgery` | -0.020 (`p=0.4316`) | -0.105 (`p=0.0098`) | -0.521 (`p=0.0020`) | -0.182 (`p=0.0059`) |
| `M16_FewShot125` | `geonet vs lowrank` | +0.226 (`p=0.9805`) | +0.178 (`p=0.8457`) | +0.451 (`p=0.0020`) | +0.322 (`p=0.0020`) |
| `M16_FewShot125` | `geonet vs dense_surgery` | +0.017 (`p=0.0195`) | -0.002 (`p=0.5566`) | -0.092 (`p=0.0098`) | +0.014 (`p=0.1934`) |
| `M16_FewShot125` | `lowrank vs dense_surgery` | -0.209 (`p=1.0000`) | -0.180 (`p=0.6074`) | -0.543 (`p=0.0020`) | -0.308 (`p=0.0020`) |
| `M16_Full625` | `geonet vs lowrank` | +0.227 (`p=0.4062`) | +0.079 (`p=0.7500`) | +0.184 (`p=0.1055`) | +0.206 (`p=0.3750`) |
| `M16_Full625` | `geonet vs dense_surgery` | -0.160 (`p=0.2383`) | +0.068 (`p=0.7500`) | -0.122 (`p=0.3223`) | -0.110 (`p=0.9219`) |
| `M16_Full625` | `lowrank vs dense_surgery` | -0.387 (`p=0.1953`) | -0.011 (`p=1.0000`) | -0.307 (`p=0.0840`) | -0.315 (`p=0.0273`) |

## Stage C: Paper V9 Claims Audit (Verified Claims vs. Scoped Limitations & Oracle PNN Tradeoffs)

### Table C1: Verified Claims Supported by Statistical / Gate Evidence (Safe to State as Main V9 Results)

| ID | Domain | Verified Claim | Empirical Evidence | `p`-value | Scope Note |
|---|---|---|---|---:|---|
| `A2-M4N4-vs-Static` | Stage A2 (SwitchConfined) | Unit-ball confined + degree-normalized dynamic beats static_norm ceiling at M=4, N=4 (n=10) | Conf 0.801 ± 0.096 (9/10 >0.60) vs StaNorm 0.601 ± 0.002, d=+0.200 | `0.0039` | Hard 1-port budget, V_MAX=0.45, ||p||<=1.0 strictly enforced. |
| `A2-M8N16-PosCtrl` | Stage A2 (M=8 Pos-Ctrl Gate) | Degree-normalized messaging fixes M=8, N=16 static positive control gate (>=0.95) | M8,N16 static_norm = 1.000 ± 0.000 (5/5 >=0.95) vs unnormalized 0.361 (1/5) | `N/A` | Confirms GRU message-sum saturation caused the prior M=8, N=16 failure. |
| `B1-Coex-M2` | Stage B1 (Unmasked Sheet) | GeoNet-Sheet (39p, NO mask) preserves All-2 specialist coexistence far above LowRank-Sheet (41p, NO mask) | GeoNet 1.000 ± 0.000 vs LowRank 0.764 ± 0.146, d=+0.236 (Oracle PNN w/ mask: 1.000) | `0.0039` | Translation-invariant Euclidean RBF yields mask-free block isolation; LowRank collapses as M grows. |
| `B1-GraftAcc-M2` | Stage B1 (Unmasked Sheet Grafting) | GeoNet-Sheet (39p, blind origin) matches or competes with Dense-OracleSurgery (612p) on accC & IIA at M=2 | GeoNet accC=1.000 ± 0.000, IIA=1.000 ± 0.000 vs OraclePNN accC=1.000 ± 0.000, IIA=1.000 ± 0.000 | `1.0000` | Honest comparison vs manual-mask Oracle PNN (accC p=1.0000, IIA p=1.0000). |
| `B1-Coex-M4` | Stage B1 (Unmasked Sheet) | GeoNet-Sheet (39p, NO mask) preserves All-4 specialist coexistence far above LowRank-Sheet (41p, NO mask) | GeoNet 0.999 ± 0.003 vs LowRank 0.466 ± 0.074, d=+0.533 (Oracle PNN w/ mask: 1.000) | `0.0020` | Translation-invariant Euclidean RBF yields mask-free block isolation; LowRank collapses as M grows. |
| `B1-GraftAcc-M4` | Stage B1 (Unmasked Sheet Grafting) | GeoNet-Sheet (39p, blind origin) matches or competes with Dense-OracleSurgery (1080p) on accC & IIA at M=4 | GeoNet accC=1.000 ± 0.000, IIA=0.996 ± 0.012 vs OraclePNN accC=1.000 ± 0.000, IIA=1.000 ± 0.000 | `1.0000` | Honest comparison vs manual-mask Oracle PNN (accC p=1.0000, IIA p=0.5000). |
| `B1-Coex-M6` | Stage B1 (Unmasked Sheet) | GeoNet-Sheet (39p, NO mask) preserves All-6 specialist coexistence far above LowRank-Sheet (41p, NO mask) | GeoNet 0.996 ± 0.008 vs LowRank 0.341 ± 0.044, d=+0.654 (Oracle PNN w/ mask: 1.000) | `0.0020` | Translation-invariant Euclidean RBF yields mask-free block isolation; LowRank collapses as M grows. |
| `B1-GraftAcc-M6` | Stage B1 (Unmasked Sheet Grafting) | GeoNet-Sheet (39p, blind origin) matches or competes with Dense-OracleSurgery (1548p) on accC & IIA at M=6 | GeoNet accC=1.000 ± 0.000, IIA=0.988 ± 0.036 vs OraclePNN accC=1.000 ± 0.000, IIA=1.000 ± 0.000 | `1.0000` | Honest comparison vs manual-mask Oracle PNN (accC p=1.0000, IIA p=0.2500). |
| `B2-M9_FewShot64-vs-LowRank` | Stage B2 (Cortical Grid) | M9_FewShot64: GeoNet-Grid (39p) outperforms LowRank-Grid (42p) on interior-pin OOD accC & selectivity | Geo 0.853 ± 0.061 (share 0.641) vs LR 0.446 ± 0.194 (share 0.271), d=+0.407 | `0.0039` | Share delta=+0.370 (p=0.0020). |
| `B2-M9_FewShot125-vs-LowRank` | Stage B2 (Cortical Grid) | M9_FewShot125: GeoNet-Grid (39p) outperforms LowRank-Grid (42p) on interior-pin OOD accC & selectivity | Geo 0.992 ± 0.009 (share 0.627) vs LR 0.824 ± 0.266 (share 0.253), d=+0.169 | `0.0137` | Share delta=+0.375 (p=0.0020). |
| `B2-M9_FewShot125-vs-DensePNN` | Stage B2 (Cortical Grid) | M9_FewShot125: GeoNet-Grid (39p, O(1)) vs DenseSurgery-Grid (252p, O(M)) under online distractors | Geo 0.992 ± 0.009 (share 0.627, inv 0.989) vs Dense 0.968 ± 0.025 (share 0.807, inv 0.989) | `0.0039` | Share p=0.0020, Inv p=1.0000. |
| `B2-M16_FewShot125-vs-DensePNN` | Stage B2 (Cortical Grid) | M16_FewShot125: GeoNet-Grid (39p, O(1)) vs DenseSurgery-Grid (336p, O(M)) under online distractors | Geo 0.989 ± 0.011 (share 0.620, inv 0.985) vs Dense 0.972 ± 0.027 (share 0.712, inv 0.988) | `0.0195` | Share p=0.0098, Inv p=0.5566. |
| `Prev-S2-SE3` | Prior Stage 2 (Developmental Growth) | SE(3) facing alignment + unidirectional developmental growth unlocks 39p causal grafting (IIA=0.985) vs TransOnly (0.206) & LowRank (0.315) | SE3-Assoc vs TransOnly-Assoc: d_accC=+0.795; vs LowRank-Assoc: d_IIA=+0.670 | `0.0020` | Verified in results_dev_grafting_and_switch/summary_dev_grafting_and_switch.json. |
| `Prev-S3-Socket5D` | Prior Stage 3 (Symbolic Socket) | Socket-5D bottleneck raises Few-Shot (125->500 OOD) compositional accuracy from 0.424 (Full36) / 0.583 (Socket-20D) to 0.950 | GeoNet Socket-5D vs Full36: d=+0.527; vs Socket-20D: d=+0.367 | `0.0020` | Architecture-general bottleneck effect (DenseSurgery also jumps 0.475 -> 0.954, p=0.0020). |

### Table C2: Scoped Limitations, Non-Significant Differences (`p >= 0.05`), and Oracle PNN Tradeoffs (Must Report Honestly in V9)

| ID | Domain | Boundary / Null Finding | Empirical Evidence | `p`-value | Honest Framing |
|---|---|---|---|---:|---|
| `A1-M4N4` | Stage A1 (Switchboard) | Unmodified dynamic switch_budget beats static 0.60 ceiling at M=4, N=4 (n=10) | Dyn 0.660 ± 0.136 (4/10 >0.60) vs Sta 0.601 ± 0.002, d=+0.059 | `0.4316` | Unmodified sonnet_geonet/switch_budget.py; 10-seed paired Wilcoxon. |
| `A2-Confined-vs-Unconfined` | Stage A2 (SwitchConfined) | Unit-ball confinement improves M=4, N=4 dynamic accuracy over unconstrained A1 (n=10) | Conf 0.801 ± 0.096 vs Unconf 0.660 ± 0.136, d=+0.140, ||p_T||=1.00 vs 3.65 | `0.0977` | Directly tests radial drift hypothesis from Stage 1 diagnostics. |
| `A2-M8N8-T=8` | Stage A2 (M=8 Scaling) | M=8, N=8 dynamic_confined (T=8) exceeds static 0.60 oracle ceiling (n=5) | Dyn 0.500 ± 0.283 (1/5 >0.60) vs StaNorm 0.599 ± 0.003, d=-0.100 | `0.6250` | Note: n=5 paired Wilcoxon minimum two-sided p is 0.0625; report exact p and ceiling-beat rate. |
| `A2-M8N8-T=12` | Stage A2 (M=8 Scaling) | M=8, N=8 dynamic_confined (T=12) exceeds static 0.60 oracle ceiling (n=5) | Dyn 0.566 ± 0.259 (2/5 >0.60) vs StaNorm 0.599 ± 0.003, d=-0.033 | `1.0000` | Note: n=5 paired Wilcoxon minimum two-sided p is 0.0625; report exact p and ceiling-beat rate. |
| `B2-M9_FewShot64-vs-DensePNN` | Stage B2 (Cortical Grid) | M9_FewShot64: GeoNet-Grid (39p, O(1)) vs DenseSurgery-Grid (252p, O(M)) under online distractors | Geo 0.853 ± 0.061 (share 0.641, inv 0.897) vs Dense 0.835 ± 0.065 (share 0.798, inv 0.950) | `0.4316` | Share p=0.0020, Inv p=0.0020. |
| `B2-M16_FewShot64-vs-LowRank` | Stage B2 (Cortical Grid) | M16_FewShot64: GeoNet-Grid (39p) outperforms LowRank-Grid (42p) on interior-pin OOD accC & selectivity | Geo 0.868 ± 0.052 (share 0.637) vs LR 0.823 ± 0.220 (share 0.171), d=+0.045 | `0.8457` | Share delta=+0.466 (p=0.0020). |
| `B2-M16_FewShot64-vs-DensePNN` | Stage B2 (Cortical Grid) | M16_FewShot64: GeoNet-Grid (39p, O(1)) vs DenseSurgery-Grid (336p, O(M)) under online distractors | Geo 0.868 ± 0.052 (share 0.637, inv 0.907) vs Dense 0.843 ± 0.074 (share 0.693, inv 0.951) | `0.4922` | Share p=0.0098, Inv p=0.0098. |
| `B2-M16_FewShot125-vs-LowRank` | Stage B2 (Cortical Grid) | M16_FewShot125: GeoNet-Grid (39p) outperforms LowRank-Grid (42p) on interior-pin OOD accC & selectivity | Geo 0.989 ± 0.011 (share 0.620) vs LR 0.763 ± 0.372 (share 0.169), d=+0.226 | `0.9805` | Share delta=+0.451 (p=0.0020). |
| `B2-M16_Full625-vs-LowRank` | Stage B2 (Cortical Grid) | M16_Full625: GeoNet-Grid (39p) outperforms LowRank-Grid (42p) on interior-pin OOD accC & selectivity | Geo 0.520 ± 0.413 (share 0.331) vs LR 0.292 ± 0.252 (share 0.147), d=+0.227 | `0.4062` | Share delta=+0.184 (p=0.1055). |
| `B2-M16_Full625-vs-DensePNN` | Stage B2 (Cortical Grid) | M16_Full625: GeoNet-Grid (39p, O(1)) vs DenseSurgery-Grid (336p, O(M)) under online distractors | Geo 0.520 ± 0.413 (share 0.331, inv 1.000) vs Dense 0.680 ± 0.413 (share 0.453, inv 0.931) | `0.2383` | Share p=0.3223, Inv p=0.7500. |

