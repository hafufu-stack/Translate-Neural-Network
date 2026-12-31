# TNN Version 10 Research Suite — Master Statistical Audit (`Exp 92–96`)

Generated offline by `audit_v10_suite.py` with zero `NaN/Inf`, Three-Gate Sanity verification, and SHA-256 immutability checks on V8/V9 manuscripts and `packages/tnn_toolkit/pyproject.toml`.

## 1. Protected Assets Immutability Check
- All 5 protected files (`Translate_Neural_Network_v8.{tex,pdf}`, `Translate_Neural_Network_v9.{tex,pdf}`, `packages/tnn_toolkit/pyproject.toml`): **SHA-256 EXACT MATCH (100% unmodified)**.

## 2. Verified Claims Summary (Table C1)
| ID | Finding & Exact Statistical Grounding |
|---|---|
| `C1_Exp92A_Decompiler` | Zero-weight morphological decompilation extracts Pure-Python Z_5 circuits from GeoNet 3D geometry with strong isolated causal fidelity and counterfactual agreement vs FrozenBridge and zero-weight DenseGRU splits. **Evidence:** GeoNet-Bridge iso_625=0.752, cf_agree=0.842 vs FrozenBridge (0.113, 0.111, p=0.001953); GeoNet-T2026 iso_625=0.712, cf_agree=0.802 vs DenseGRU-IndexSplit (0.331, p=0.027344; cf_agree=0.235, p=0.001953). |
| `C2_Exp92B_DynamicDecompiler` | Pure-geometry trajectory conductance decompiles dynamic polymorphic GeoNets from 50/1,250 probes to bit-exact Pure-Python programs across all 1,250 unseen inputs. **Evidence:** M1 exact1250=0.960 (9/10 100%, p=0.003906), M2 exact1250=1.000 (10/10 100%, p=0.001953) vs M3_Static (0.600, 0/10 100%, swap_agree=0.200). |
| `C3_Exp93A_Critique1_SE3_vs_OR_ReLU` | Even after replacing sigmoid with native exact-zero-cutoff ReLU (Bilinear 41p & SphereCone 43p) trained to 1.0000 and aligned under full O(r), unmasked M=2..16 continual coexistence fails on compact O(r) (and FixedBox R=3.5) due to isotropic sphere crowding, whereas non-compact SE(3) translation (GeoNet-Sheet-Expand) sustains near-perfect coexistence with O(1) 39p bridges. **Evidence:** At M=16: GeoNet-Expand coex=1.000 vs GeoNet-FixedBox=0.627 (p=0.001953), LowRank-ReLU-Bilin=0.226 (p=0.001953), LowRank-ReLU-Cone=0.237 (p=0.001953); even SphereCone r=16 (212p) yields coex=0.277. |
| `C4_Exp93B_Grid_ReLU_Showdown` | On 2D cortical grids (Socket-5D FewShot-125), ReLU-SphereCone improves over LowRank-ReLU-Bilinear, yet 39p GeoNet retains a large, statistically significant selectivity advantage over both ReLU low-rank baselines and matches O(M) Dense-OracleSurgery. **Evidence:** 93B M9_FewShot125: GeoNet=0.986 vs ReLU-Bilin=0.382 (p=0.001953), ReLU-Cone=0.736 (p=0.001953), Dense=0.969. 93B M16_FewShot125: GeoNet=0.983 vs ReLU-Bilin=0.566 (p=0.009766), ReLU-Cone=0.683 (p=0.001953), Dense=0.970. |
| `C5_Exp94_EmbodiedSoftBody` | Co-locating GeoNet elements on 3D Hookean mass-spring body nodes enables context-bit-free posture switching, zero-weight pure-geometry a-priori lesion localization, and zero-retraining cohesive elastic self-healing. **Evidence:** 94A: Embodied-GeoNet acc=1.000 (10/10, flip=1.000) vs Dense/ReLU 0.600 (0/10, p=0.001953). 94B: LimbAB=0.875, Region12=0.917, rho=0.757, AUC25=0.798, bisect->reattach C=0.200->1.000 (+0.800, p=0.001953). |

## 3. Scoped Limitations, Nulls & Tradeoffs (Table C2)
| ID | Honest Boundary / Null Finding |
|---|---|
| `L1_Exp92A_OracleWeightRead_and_Intact25` | In Exp 92A, intact 25-probing alone gives 1.000 even on DenseGRU-RandomSplit (redundant intact readout artifact); only isolated-boundary probing (iso_625) and counterfactual agreement (cf_agree) separate GeoNet from zero-weight DenseGRU. Moreover, if reading neural weights is permitted (DenseGRU-KoutArgmax), weight-based partitioning reaches 1.000/0.999 and exceeds GeoNet-Bridge's 0.752/0.842 because ~half of GeoNet seeds retain residual input-to-C bypass. |
| `L2_Exp93_Rules13_and_SE3_Docking` | As noted in Critique 2, Rules 1-3 structurally prevent retrograde backflow (K[old,new]=0), so sheet retention measures cross-specialist sheet interference rather than retrograde plasticity, and SE(3) inward output-port alignment is an explicit docking protocol. Dense-OracleSurgery with manual block-diagonal zero masks trivially maintains 1.000 sheet coexistence at O(M) coupling parameter cost. |
| `L2b_Exp93C_OuterRing_GradientHorizon_Null` | In Exp 93C (M16_Full625), activity-dependent critical-window pruning did NOT produce a statistically significant rescue for blind-origin 39p GeoNet (fixed_step300=0.520 [inner 4/4=1.000, outer 0/6=0.200] -> activity_critwin=0.599 [inner 4/4=1.000, outer 1/6=0.332], p=0.8125). By contrast, activity_critwin significantly helped LowRank-ReLU-Bilinear (0.400 -> 0.518, p=0.0234) and lifted O(M) Dense-OracleSurgery to 1.000 (10/10). This isolates the M16_Full625 outer-ring plateau as an intrinsic Gaussian distance-gradient horizon of blind-origin initialization rather than solely premature Step-300 wiring pruning. |
| `L3_Exp94B_LowRankReLU_UnsolvedSeeds` | In Exp 94B, Body-Unlinked-LowRank-ReLU solved intact accuracy >=0.95 on only 5/10 seeds; evaluated strictly on those 5 solved seeds (Gate 1 isolation), LimbAB=0.075, Region12=0.117, rho=0.168, confirming zero physical localization even on solved seeds. Body-Unlinked-DenseGRU solved 10/10 intact seeds with high redundant robustness (0 cuts > 25% drop), trading off physical legibility for distributed redundancy. |
| `L4_Exp95_M8_Switchboard_HorizonBoundary` | Exp 95 empirical M=8, N=8 boundary: M4,N4 IOR=0.869+/-0.181 (>ceil 8/10, max=1.000, vs noIOR p=0.492188); M8,N8 IOR V0.45 T8=0.436 (>ceil 2/10, vs static p=0.083984); M8,N8 IOR V0.45 T12=0.241 (>ceil 0/10, vs static p=0.001953); M8,N8 IOR V0.75 T12=0.267 (>ceil 0/5, vs static p=0.062500). Non-significant or below-ceiling cells are reported transparently as the empirical horizon boundary of hard 1-port routing under Gumbel-ST. |

## 4. Exp 95 Full 3×3 Space-Time Horizon Phase Diagram (`M=8, N=8`, Ceiling = `0.600`)
| `V_max` \ `T` | `T = 6` | `T = 8` | `T = 12` |
|---|---|---|---|
| `0.25` | acc `0.400 ± 0.144`, cov `0.351`, H=`1.5`, >ceil `0/5` | acc `0.358 ± 0.197`, cov `0.482`, H=`2.0`, >ceil `1/5` | acc `0.337 ± 0.210`, cov `0.512`, H=`3.0`, >ceil `1/5` |
| `0.45` | acc `0.423 ± 0.128`, cov `0.327`, H=`2.7`, >ceil `0/5` | acc `0.436 ± 0.191`, cov `0.505`, H=`3.6`, >ceil `2/10` | acc `0.241 ± 0.046`, cov `0.354`, H=`5.4`, >ceil `0/10` |
| `0.75` | acc `0.420 ± 0.131`, cov `0.476`, H=`4.5`, >ceil `0/5` | acc `0.484 ± 0.227`, cov `0.543`, H=`6.0`, >ceil `2/5` | acc `0.267 ± 0.062`, cov `0.311`, H=`9.0`, >ceil `0/5` |

## 5. Publication Figures (300 DPI PNG + Vector PDF)
- `fig_v10_morphological_decompiler`: `figures/fig_v10_morphological_decompiler.png` / `figures/fig_v10_morphological_decompiler.pdf`
- `fig_v10_relu_lowrank_continual_and_critwin`: `figures/fig_v10_relu_lowrank_continual_and_critwin.png` / `figures/fig_v10_relu_lowrank_continual_and_critwin.pdf`
- `fig_v10_softbody_embodied_geonet`: `figures/fig_v10_softbody_embodied_geonet.png` / `figures/fig_v10_softbody_embodied_geonet.pdf`
- `fig_v10_switchboard_m8_ior_phasediagram`: `figures/fig_v10_switchboard_m8_ior_phasediagram.png` / `figures/fig_v10_switchboard_m8_ior_phasediagram.pdf`
