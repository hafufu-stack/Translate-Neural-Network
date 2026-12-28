# Translate Neural Network (TNN) & Spatiotemporal Elements (SET)

**Liquid-Metal Morphological Computing from Physical Particle Dynamics to Differentiable 3D Neural Architectures**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25128516.svg)](https://doi.org/10.5281/zenodo.25128516)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0004--2517--0177-A6CE39.svg)](https://orcid.org/0009-0004-2517-0177)
[![Sponsor](https://img.shields.io/badge/GitHub-Sponsors-ea4aaa.svg)](https://github.com/sponsors/hafufu-stack)

- **Paper (Zenodo, latest version / Concept DOI):** [https://doi.org/10.5281/zenodo.25128516](https://doi.org/10.5281/zenodo.25128516) (`Translate_Neural_Network_v8.pdf`, Version 8 — Parts I–XIX + Post-Audit Settlement, 86 controlled multi-seed experiments)
- **Reusable Python Toolkit (`tnn-toolkit`, v0.8.1 on PyPI):** [`packages/tnn_toolkit/`](packages/tnn_toolkit/README.md) — standalone PyTorch library & CLI (`pip install tnn-toolkit`, `torch>=2.1`, `numpy`)
- **AI-Agent Specs (Two-Tier):** Root [`AGENTS.md`](AGENTS.md) / [`llms.txt`](llms.txt) + package-level [`packages/tnn_toolkit/AGENTS.md`](packages/tnn_toolkit/AGENTS.md) / [`llms.txt`](packages/tnn_toolkit/llms.txt)
- **Author's Project Note (Japanese / note.com):** [新しいニューラルネットワーク（TNN：Translate Neural Network）を製作開始](https://note.com/cell_activation/n/n3cfcf73ffe71)
- **Author:** Hiroto Funasaki (Independent Researcher, Japan)
- **ORCID:** [0009-0004-2517-0177](https://orcid.org/0009-0004-2517-0177)
- **Email:** `hifunsk@gmail.com`
- **GitHub:** [@hafufu-stack](https://github.com/hafufu-stack)
- **Repository:** https://github.com/hafufu-stack/Translate-Neural-Network

---

## Author's Project Note / 着想・背景ノート (Japanese)

- **note 記事:** [**新しいニューラルネットワーク（TNN：Translate Neural Network）を製作開始**](https://note.com/cell_activation/n/n3cfcf73ffe71)

In this Japanese essay, the author explains the original intuition and motivation behind **Translate Neural Network (TNN)**:
- Rather than competing with the biological brain purely on static neuron/synapse scale, software neural networks can exploit a uniquely computational degree of freedom—**allowing elements themselves to translate in space and reshape topology dynamically**, inspired by liquid-metal morphological adaptation (T-1000).
- Separating **nearly stationary elements** (maintaining long-term memory and issuing top-down structural directives) from **rapidly moving elements** (handling short-term context and feeding surprising errors back to the core), as well as combining **fast ANN "endoskeletons" with adaptive TNN "liquid-metal" layers/sidecars** (T-X / Rev-9 style hybrids), directly motivated the experimental arc from **TNN-I** through **TNN-XIX** in this repository.

（日本語概要：人間の脳のように固定的な配線規模で勝負するのではなく、コンピュータ上ならではの自由度として「素子自体が空間を移動・変形して回路を組み替える液体金属型ニューラルネットワーク（TNN）」を着想した背景、長期記憶を担う安定素子群と短期適応を担う可動素子群の双方向相互作用、そして「ANNの骨格＋TNNの液体金属層」を組み合わせるハイブリッド構想について紹介しています。）

---

## Overview

Conventional digital architectures separate passive memory from fixed arithmetic logic units, while standard artificial neural networks (ANNs) freeze learned computation inside static weight matrices whose nodes remain spatially immobile during inference.

This repository introduces and systematically evaluates two tightly coupled liquid-metal-inspired computing frameworks across **86 reproducible multi-seed experiments** (spanning event-driven physical particle-fluid simulations in Part I, eighteen differentiable PyTorch GPU parts `TNN-I` through `TNN-XIX` across Parts II–XIX, and three-gate post-audit settlement reruns in `Experiment 86`):

1. **Part I — Spatiotemporal Elements (SET, Experiments 01–06, `src/core/`)**: An event-driven physical particle-wave substrate where identical elements store and compute via internal state, Euclidean signal arrival timing, non-commutative routing permutations, opposing-wave polarization shunting, and cohesive fluid hydrodynamics.
2. **Part II — TNN-I: Dual-Class $S \leftrightarrow M$ Architecture (Experiments 07–12 / Phases 1–6, `src/tnn/`)**: A differentiable 3D PyTorch GPU architecture where elements translate across virtual 3D space $[-L, L]^3$, morph across five anisotropic 1/4/8-cell templates via Straight-Through Estimators (STE), coordinate a Stable Backbone ($S$) and Mobile Morphers ($M$) via top-down commands ($S \rightarrow M$) and homeostatic surprise-gated backflow ($M \Rightarrow S$), and execute exact $O(kN)$ indexed partial adjacency updates.
3. **Part III — TNN-II: Embodied Continuum Architecture (Experiments 13–16, `src/tnn_v2/`)**: Replaces the hard $S$/$M$ split with a single shared cell whose elements differentiate purely via a learned continuous inertia spectrum $m_i \in (0, 1)$, paired with rank-$r$ mass-asymmetric coupling, multi-timescale reflex microsteps, same-checkpoint inference-time freeze causality tests, and bit-exact `torch.cuda.CUDAGraph` replay.
4. **Part IV — TNN-III: Polychronous Delay-Coupled Architecture (Experiments 17–20, `src/tnn_v3/`)**: Unifies differentiable 3D distance-dependent conduction delays via a fixed-shape zero-parameter ring buffer ($\delta_{ij}(t) = d_{ij}(t)/c_j(t)$), dual-trace SNN coincidence and skew-symmetric arrival-order resonance, concentric radial shells, and true $O(k)$ active-set execution across 5-seed benchmarks with paired Student-$t$ tests.
5. **Part V — TNN-IV & Exo-Liquid Hybrids (Experiments 21–24, `src/tnn_v4/`, 10 Seeds)**: Evaluates myelinated amplitude–delay decoupling (separating distance-independent receptor affinity from 3D conduction delays), compute-aware and weight-shared iterative baselines (`ResMLP`, `Static-GRU`, `Looped-GRU`, `Looped-Transformer`), and 70/30 `GRU + TNN-IV` hybrids (`Hybrid_TX_Always`, `Hybrid_Rev9_Surprise`) vs.\ `Dual_Gated_GRU_Control` and dropout-trained GRU across 10 seeds with 5-point learning-rate bracketing (`{3e-4, 1e-3, 3e-3, 1e-2, 3e-2}`), Holm–Bonferroni and Wilcoxon testing, TOST equivalence bounds ($\pm 1.0$ pt), and an exact same-checkpoint $2\times 2$ lesion decomposition separating dead-sender affinity masking from post-lesion runtime 3D motion.
6. **Part VI — TNN-V & TNN-VI: Spatial Annealing, Quantized Stochastic Resonance, Delay-Phase Wave Interference, Dimensionality, and MAC-Matched Showdown (Experiments 25–30, `src/tnn_v5/` & `src/tnn_v6/`, 10 Seeds across 92 Configurations)**: Evaluates cosine spatial Langevin vs.\ analytic soft-Gaussian multi-tap delay annealing, 9-level inference-time stochastic resonance across 4 regimes (`SR1`–`SR4`), 4-band delay-phase wave interference ($\cos(\omega_b\delta_{ij}+\theta_{i,b}-\theta_{j,b})$), spatial embedding dimensionality ($D \in \{0\text{D}, 1\text{D}, 2\text{D}, 3\text{D}, 6\text{D}, \text{Free-}N{\times}N\}$), and 3-scale (`8K`, `24K`, `64K`) parameter- and MAC-matched comparisons against `MultiTap_Delay_GRU`, `IsoMAC_Dilated_TCN`, `IsoMAC_Causal_Transformer`, and lesion-invariant predicated `Hybrid_Rev9_VI_Predicated` (3 inner validation seeds `VAL_SEEDS = [101, 202, 303]` + 10 held-out test seeds, 60 epochs, parameter deviation $\le 0.325\%$, Pitman–Morgan paired variance tests, and $42/42$ bit-exact CUDA Graphs).
7. **Part VII — TNN-VII & TNN-LLM: Quantum-Inspired Bloch-Spinor Delay Interference, Surprise-Gated Chaotic Phase Transitions, Slot-Factorized Gather Profiling, Digit-Derived Long-Horizon Streams, and Constant-Memory / Sidecar Language Models (Experiments 31–36, `src/tnn_v7/`, 68 Trained Configurations)**: Evaluates classical-GPU quantum-inspired complex Bloch spinors with Born-rule quadratic gating and contextual $\mathrm{SU}(2)$ Pauli rotations (`Exp 31`), SNN-Genesis homeostatic surprise-gated crystal $\leftrightarrow$ coupled-chaos transitions (`Exp 32`), pure-PyTorch slot-factorized 2-tap gather profiling (`Exp 33A`) and `load_digits`-derived long-horizon ($T=128\text{--}196$) 4-bit chaos-dithered streams (`Exp 33B`, 3 validation + 10 test seeds, 60 epochs), 64K scratch autoregressive micro-LLMs + zero-training 256K Idle-GPU $O(1)$ state-memory scaling (`Exp 34`, compute-bounded 5 seeds), frozen Window-32 GPT-2 (124M) paired with 64K LoRA and fault-tolerant auxiliary state sidecars (`Exp 35`, compute-bounded 5 seeds), and a consolidated 20-hypothesis statistical/variance/Pareto audit (`Exp 36`, parameter deviation $\le 0.800\%$, $55$ deterministic CUDA Graphs at `0.0` diff, separated single-process Idle-GPU timing).
8. **Part VIII — TNN-VIII: Practical Morpho-Wave Transformers, Real-Sensor Hardware Fault Tolerance, and Aux-Loss-Free 3D Spatial MoE (Experiments 37–41, `src/tnn_v8/`, 40 Trained Configurations)**: Eliminates sequential delay-ring bottlenecks via time-parallel 4-band 3D delay-phase interference attention (`WaveFormer`, `WF3`) and constant-$O(1)$-memory (`45.375 KB`) chunked delta-rule anti-phase phasor states (`WF4`) across online MQAR-Overwrite, $8\times$ ($T=128\to 1024$) Noisy NIAH length extrapolation, and real `WikiText-2` English prose (`Exp 37`, 128K, $n=8$); benchmarks zero-dropout self-healing `TNN-Guard` (`TG4`) and deterministic 4-bit chaos dithering (`TG5`) on real smartphone 9-axis inertial streams (`UCI-HAR`) and clinical electrocardiogram waveforms (`ECG5000`) across four strictly uniform hardware fault modes (`Exp 38`, 24K, $n=10$); evaluates auxiliary-loss-free 3D steric-repulsion Mixture-of-Experts (`SM5`) with same-checkpoint `HealON` vs.\ `HealOFF` causal isolation (`Exp 39`, 144K, $n=8$); tests the non-oracle intrinsic-health-gated `MorphoWave-Former` (`MW4`) across graded compound hardware fault curves and SRAM SEU bit-flip sweeps (`Exp 40`, 160K, $n=5$); and conducts a 40-configuration integrity, Pitman–Morgan variance, and 20-hypothesis Holm/TOST/Pareto audit (`Exp 41`, parameter deviation $\le 0.767\%$, $14{,}052$ finite floats, $23/23$ bit-exact CUDA Graphs).
9. **Part IX — TNN-IX & TNN-X: Constant-Memory Gated-DeltaNet Verification, Non-Zero Sensor Fault Controls, Index-Free 3D Tile Morphogenesis, and Slow-Coordinate Adaptation (Experiments 42–46, `src/tnn_v9/` & `src/tnn_v10/`, 41 Trained Configurations)**: Combines causal depthwise `ShortConv` ($k=3$) with a chunk-parallel ($C=32$) block-recursive WY exact delta solver (`B6`, `46.500 KB` / `58.88 KB` strict $O(1)$ state) to evaluate standard (`n=16`) and Hard Out-of-Window (`T=256`, all writes $> W=32$, `n=8`) MQAR-Overwrite, $8\times$ NIAH (`T=1024`), and `WikiText-2` (`Exp 42`); conducts a 100-epoch MQAR survival analysis against a byte-for-byte matched strictly real Gated DeltaNet (`C2`, $\phi\equiv 0$) and tests zero-retraining $\ln(1+\Delta t)$ lag clamping (`Exp 43A`, 128K, $n=8$); separates zero-activity rescaling on `stuck_at_zero` from non-zero `stuck_at_rail (+2.0)` and `erratic_noise N(0, 2.5^2)` hardware faults under imbalanced `ECG5000` Macro-F1 (`Exp 43B`, 24K, $n=10$); evaluates single-binary index-free 3D continuous-field mitotic tile fission ($N=4\dots 32$), hemispheric bisection/re-fusion, and NeuOS latency adaptation against a coordinate-free permutation-equivariant Set Attention control (`Exp 44`, 64K, $n=8$); tests `192-byte` slow 3D coordinates across $w=1\dots 20$ windows on drifted unseen `UCI-HAR` subjects against a `0-byte` frozen-reset control and a `192-byte` FiLM `SlowGRU` (`Exp 45`, 24K, $n=10$); and consolidates a 20-hypothesis audit (`Exp 46`, parameter deviation $\le 0.275\%$, $33/33$ bit-exact CUDA Graphs).
10. **Part X — TNN-XI: Universal Plug-In NeuOS Guard v2 vs.\ Ranger and the T-1000 Bullet-Hole Spatial Test (Experiments 47–49, `src/tnn_v11/`, 12 Clean-Trained Backbone Configurations)**: Packages intrinsic multi-symptom health monitoring (`variance collapse + 1st/2nd-order temporal innovation + lag-1..4 stale repeat + sort-median peer MAD`) into a zero-trainable-parameter universal plug-in (`D3_NeuOS_Guard_v2`) calibrated exclusively on clean validation traces, benchmarking it on identical clean-trained checkpoints of `DelayGRU` (24K), `TNN_MorphoCore` (24K), and `RoPE_Transformer` (128K) against `D2_Ranger_Clip` ($0.1\%$–$99.9\%$ quantile clamping) across out-of-range (`OOR50`), strictly in-range stealth (`Stealth50`), and physical IEEE-754 float32 SRAM weight bit flips (`Exp 47`); contrasts a spatial-hint-free 6-key + 3-overwrite crater probe (`Exp 48A`, inconclusive due to a $12.5\%$ 8-class random-chance non-convergence floor across all models) against an embodied 4-zone tetrahedral local-receptive-field bullet-hole test (`Exp 48B`, 64K, $n=8$, isolating zero-retraining inference-time 3D tile migration on identical `HealON` vs.\ `HealOFF` weights alongside cross-hemisphere bisection re-fusion and density-normalized fission); and establishes the objective Three-Pillar Version 6 architectural scope (`Exp 49`, parameter deviation $\le 0.346\%$, $15/15$ bit-exact CUDA Graphs).
11. **Parts XI–XII — TNN-XII: Morpho-Comprypto Security Suite & V6 Peer-Review Settlement Controls (Experiments 50–56, `src/tnn_v12/`, 54 Configurations)**: Couples $O(1)$ arithmetic coding with non-invertible 4-bit chaos, ARX, and `SHAKE-256` keystream hardening (`Exp 50`, `100.00%` lossless roundtrip, `63.05% -> 0.00%` white-box Adam key-inversion suppression), detachable split-tally reconnaissance probes (`Exp 51`), and single-tile narrow-slit packet streaming (`Exp 52`); runs the symmetric `CausalShortConv` ($k=3$) $\times$ LR factorial (where Conv-free `WaveFormer` reaches `93.13%` vs.\ `RoPE+ShortConv` `84.03%` and plain `RoPE` `58.07%`) and fair $O(1)$ Hard Out-of-Window Task A2 control (`Exp 53`), cures intact `WikiText-2` false positives via a 5% layer-anomaly deadband in `HomeoGuard_v3` (`Exp 54`; V7's `UCI-HAR` `DelayGRU` regression traced to a 1-line duplicate-history bug in `Exp 86C`), contrasts discrete 4-zone port rebalancing (`80.68%` vs.\ `80.67%` tie) against a continuous $4\times 4 = 16$-zone physical sensor surface under a beacon-free $2\times 2$ crater (`Exp 55`; `97.56%` `T4_Liquid` vs.\ `72.88%` clean `T2_Static` and `28.03%` same-checkpoint `T3_Static`, with V7's buggy `27.00%` `T2b` corrected to `84.81%` in `Exp 86A`), and audits 26 prior-specified hypotheses (`Exp 56`, parameter deviation $\le 0.4500\%$, $47/47$ bit-exact CUDA Graphs).
12. **Part XIII — TNN-XIII: Do-No-Harm `LiquidRepairGuard (HGv4)`, Full-Tensor `BFP16-TMR` SEU Shield, and Real-World `METR-LA` / 3D `PhysioNet` EEG Sensor Networks (Experiments 57–60, `src/tnn_v13/`, 18 Configurations)**: Upgrades destructive unit zeroing to clean-calibrated Ridge neighbor imputation gated by a Do-No-Harm self-consistency check (`HGv4`, maintaining Gate-2 intact and unseen-fault parity with `D0`/`Ranger` at `87.63%` while exceeding `Ranger` on in-range `Stealth50` by `+5.69 pt` HAR and `-0.4108 BPB` WT2; `Exp 86C` settled V7's `Old HGv3` comparison) alongside 40-byte $100\%$-tensor shared-exponent `Full_BFP16_TMR` (`28.15% -> 91.27%` SRAM SEU Macro-F1, `Exp 57`), and evaluates real 207-sensor Los Angeles GPS highway traffic (`METR-LA`, `Exp 58`; intact `GraphWaveNet` `3.375 mph` below input-blind `DoW x ToD` historical mean `4.182 mph`, while regional blackout claims are retracted in `Exp 86B` against `4.114 mph` `B0`) and real 64-channel 3D International 10–10 scalp EEG (`PhysioNet eegmmidb`, `Exp 59` & 20-hypothesis audit `Exp 60`, parameter deviation $\le 0.9163\%$, $19/19$ bit-exact CUDA Graphs).
13. **Part XIV — TNN-XIV: Modular `Rev-9` Road-Manifold Hybrids, Zero-Shot Cross-Body Transplantation, `GPT-2 124M` `BFP16-TMR` vs.\ `SECDED(72,64)`, and 384-Byte Drift Adaptation (Experiments 61–65, `src/tnn_v14/`, 17 Configurations)**: Preserves `GraphWaveNet` intact highway precision in modular `Rev-9` (`3.460`–`3.531 mph` below `4.182 mph` `B0`, with 30% regional blackout claims retracted in `Exp 86B` against `4.167 mph` `B0`, `Exp 61`), transplants frozen 64K continuous-field checkpoints zero-shot across $64 \to 19 \to 8$-channel wearable EEG (`90.96%` vs.\ `50.23%` fixed `3D-GNN`, trailing static 3D `92.72%` and permutation-invariant `SetAttn` `94.51%`) and across cities (`Los Angeles METR-LA` $\to$ `San Bernardino PeMS08`, `1.648` vs.\ `2.095 mph`, `Exp 62`), benchmarks `Block256-BFP16-TMR` (`238.74 MB`) against Hsiao `SECDED(72,64)` (`267.02 MB`) on pretrained `GPT-2 124M` across single-bit SEUs and spatial `MCU-2`/`MCU-4` bursts (`Exp 63`), tracks multi-week `METR-LA` spatial drift using only `384 bytes` of coordinate state with 100% frozen weights (`Exp 64`), and audits 20 hypotheses (`Exp 65`, parameter deviation $\le 0.1359\%$, $19/19$ bit-exact CUDA Graphs).
14. **Parts XV–XVI — TNN-XV: All-Regime LLM Memory Shield, `Lazy Rev-9`, Rosetta 3D Semantic Atlas & Simplicial Cliques, Aletheia Surgery Limits, `TNN <-> ANN` Phase-Transition Compiler, Inertial-Asymmetry Mitosis, and Hippocampus-VRAM / Cortex-SSD Morton Paging (Experiments 66–72, `src/tnn_v15/`, 12 Configurations)**: Protects `GPT-2 124M` across both single-bit SEUs and spatial MCU bursts in `246.16 MB` via `BFP16-TMR+MSB4` while accelerating intact `Rev-9` up to $7.60\times$ (`3.350 ms` intact fast path, `Exp 66`); evaluates 4-tier `NL <-> Python AST <-> Bytecode <-> VM Trace` translation and directed simplicial cliques (`Exp 67`) alongside naive 3D sphere-clamp / additive-steering failure boundaries (`Exp 68`); introduces the `TNN <-> ANN` Phase-Transition Compiler (`1.24x` solid GEMM speedup + `+11.50 pt` remelted healing, `Exp 69`), parent–daughter inertial-asymmetry mitotic scaling ($N=4\to 24$: `90.06% -> 99.22%`, `Exp 70`), and `0.431 MB` resident VRAM ($148.5\times$ reduction) 3D Morton Z-order real NVMe SSD paging with sleep consolidation (`Exp 71` & 24-hypothesis audit `Exp 72`, $16/16$ bit-exact CUDA Graphs).
15. **Part XVII — TNN-XVII ("Project Mosaic"): Heterogeneous 8-LLM 3D Cognitive Deficit Atlas, Donor-Free Type-2 Self-Rescue, Exact-Delta P209 Subspace Replacement, and Compute-Matched Liquid Symbiosis (Experiments 73–76, `src/tnn_v16_mosaic/`, 19 Configurations)**: Profiles 8 offline cached heterogeneous open-weight LLMs (`gpt2`, `Qwen2.5-0.5B/1.5B`, `TinyLlama-1.1B`, `Llama-3.2-1B/3B`, `gpt2-xl`, `phi-2`) across 6 anchor-aligned reasoning tasks (`Exp 73`), eliminates additive steering's `+36.45` $\Delta\mathrm{PPL}$ collapse via `HGv4`-gated orthonormal Exact-Delta P209 subspace replacement ($\Delta\mathrm{PPL}=+0.0335$, `2.4 KB` $14.88\times$ solid patch) and external-donor-free Type-2 intra-model output unsuppression (`6.67% -> 38.33%`, `Exp 74`), and reaches `82.92%` symbiosis accuracy at `66.50 GFLOPs` (`40.2%` of `Llama-3.2-3B` FLOPs, `+6.25 pt`, `Exp 75` & 22-hypothesis audit `Exp 76`, $7/7$ bit-exact CUDA Graphs).
16. **Part XVIII — TNN-XVIII ("Project Liquid Growth"): Task-ID-Free 10-Stage Continual Nullspace Growth, Zero-Prior Inference-Time Latent State Relay, Autonomous Continuous-Depth Layer Migration, and Algebraic SHA-256 Reversible BFP16 Weight Baking (Experiments 77–81, `src/tnn_v17_liquid_growth/`)**: Evaluates 10-stage Task-ID-free continual nullspace adaptation on frozen `Qwen2.5-0.5B` and `gpt2` (`0.75 pt` forgetting, $\Delta\mathrm{PPL}=-0.0006$, `Exp 77`), evaluates **zero-prior inference-time latent state relay** across unseen fictional facts (`0.00%` base/self-rescue $\to$ `96.67%` same-family free-gen and `71.25%`–`84.17%` cross-family 4-choice where linear `Procrustes` is equal or slightly higher at `86.67%` / `73.33%`, bounded by `7.08%`–`16.67%` cross-tokenizer multi-subword decoding, `Exp 78`), migrates intervention endpoints continuously along the ANN's real residual-stream layer depth $z \in [0, L-1]$ (`91.2%`–`95.0%` of brute-force all-layer Oracle $4.24\times$ faster, `Exp 79`), and bakes 10 patches directly into a shared-exponent `BFP16-Int16` integer ledger achieving algebraic `0.0000%` arbitrary-order un-bake bit corruption via exact Abelian integer-group arithmetic (`SHA-256 MATCH = True` vs.\ `41.60%` corrupted FP16 words, `Exp 80` & 24-hypothesis master audit `Exp 81`, $7/7$ bit-exact CUDA Graphs).
17. **Part XIX — TNN-XIX ("GeoNet Morphological White-Box Suite"): Distance-Only 3D Modular Self-Organization, Voronoi Confluence Bridge Circuits, and Inference-Time Dynamic Morphing With Counterfactual Trajectory Patching (Experiments 82–85, `src/tnn_v18_whitebox/`, 190 Fresh-Seed Runs)**: Removes content-based attention ($q^\top k$) and per-element weight matrices completely—coupling a single shared `GRUCell` solely through isotropic 3D Euclidean Gaussian proximity $K(\mathbf{a}, \mathbf{b}) = \exp(-\|\mathbf{a}-\mathbf{b}\|^2 / (2\sigma^2))$—under three automatic sanity gates (trivial-baseline margin & `<95%` unsolved-seed exclusion, zero-intervention identity `atol=1e-5`, and handicap-free controls). Replicates 2-way (`DDI = 0.724 ± 0.107` vs.\ `0.095` `shared`, $p_{\mathrm{holm}}=0.0004$, `Exp 82`) and 3-way (`DDI_3 = 0.652 ± 0.192` vs.\ `0.058`, $p_{\mathrm{holm}}=0.0018$, `Exp 83A`) functional module separation on unused seeds `100–109`; self-organizes a directed nonlinear confluence bridge circuit $y_C = (y_A + y_B) \bmod 5$ where pure-3D Voronoi C-bridge ablation drops $y_C$ by `76.1 ± 4.8%` with `0.0 ± 0.0%` collateral drop on $y_A, y_B$ (`DBDS = 0.629` vs.\ `0.144` `frozen_bridge`, $p_{\mathrm{holm}}<0.0001$, `Exp 83B`); and extends static Brain-Inspired Modular Training (BIMT; Liu et al., 2023/2024; Nainani, 2024) into live inference-time dynamic 3D morphing where swapping only the 3D coordinate trajectory $\mathbf{P}(t)$ flips the computed nonlinear function at `100.0%` (`M1` pure-geometric) and `88.8%`–`92.0%` (`M2` dual-channel) vs.\ `20.0%` static `M3` ($p_{\mathrm{holm}}<0.0001$, `Exp 84` & 18-hypothesis audit `Exp 85`).
18. **Post-Audit Settlement Suite — Version 7 Code-Audit Reruns & Three-Gate Settlements (Experiment 86, `src/tnn_v19_v8_settlement/`)**: Executes clean offline reruns resolving three V7 post-publication audit items under all three automatic sanity gates: (**86A**) fixing both the `+10` crater-exclusion offset and 18-step raw-coverage overwrite bugs in `Exp 55B`'s `T2b` control via symmetric self-body baseline-relative coverage-deficit rebalancing (`27.00% -> 84.81 ± 14.97%` vs.\ `T4_Tile3D_Liquid` `97.56 ± 4.26%`, `+12.75 pt`, $p_{\mathrm{holm}}=0.1556$, $3.5\times$ lower SD, $p_{\mathrm{PM}}=0.0040$); (**86B**) evaluating strictly training-only input-blind `B0_Historical_DoW_x_ToD_Mean` on `METR-LA` (`Exp 58/61`), confirming intact neural gains (`3.443`/`3.541` vs.\ `4.182 mph`, $p_{\mathrm{holm}}<0.0001$) while retracting 30% regional blackout claims (`B0 = 4.114` / `4.167 mph` matching fairly imputed neural models); and (**86C**) same-checkpoint forensic proof of the 1-line duplicate-history shift bug at `homeoguard_v3.py:673` (`93.67% -> 9.19% -> 93.67%`) and Do-No-Harm + `Stealth50` boundary isolation for `HGv4`.

> **Package & Guard Naming Note:** Directory suffixes `_v1` (`src/tnn/`) through `_v18_whitebox` (`src/tnn_v18_whitebox/`) and `_v19_v8_settlement` (`src/tnn_v19_v8_settlement/`) correspond to architectural parts **TNN-I** through **TNN-XIX** (noting `TNN-XVI` was skipped so `Part XVII` aligns numerically with `TNN-XVII`) plus **Experiment 86** in the Version 8 monograph. To prevent terminology ambiguity with *NeuOS* (Bateni & Liu, USENIX ATC 2020), the zero-parameter intrinsic activation-health guard introduced in Parts IX–X is renamed **`HomeoGuard_v3`** in Part XII and upgraded to non-destructive **`LiquidRepairGuard (HGv4)`** from Part XIII onward.

---

## Key Empirical Highlights (and Transparent Boundary Conditions)

| Part / Architecture | Experiments | Key Findings | Documented Limits / Tradeoffs |
| :--- | :---: | :--- | :--- |
| **Part I: SET** (`src/core/`) | Exp 01–06 | Controlled 3-mechanism synergy ($6.01$ bits at $M=120$ on 5 identical wires); degree-matched $8.14\times$ joint (shape $\times$ stimulus) state expansion; masked-node recall $r=0.935$ vs.\ $0.116$ untrained; zero-fitting $100\%$ OR/AND/XOR & $98.8\%$ single-cycle half adder; autonomous memory recovery after complete physical bisection ($153 \to 0 \to 146$ cross-links) & $83.3\%$ recall after squeezing through a $1.1$-unit slit. | Event-driven CPU particle simulation; not end-to-end differentiable. Exp 03 uses morphology as an external context label (fixed-label lookup is bounded in Part V Exp 22A). |
| **Part II: TNN-I** (`src/tnn/`) | Exp 07–12 (`phase1`–`phase6`) | Exact $0.00$ numerical discrepancy for $O(kN)$ indexed partial updates; $7.08\times$--$18.40\times$ parameter compression on bilinear routing over default-LR 128K Static-GRU / Static-MLP ($87.39\%$ vs.\ $74.06\%$); $58.5\%$--$87.4\%$ geometry MAC savings & $3.19\times$ CUDA speedup at $N=512$; $2.75\times$--$3.32\times$ higher accuracy than unregularized Static-MLP under $30\%$--$50\%$ zero-retraining destruction; $5.0\times$ surprise burst on rule shift; $85.2\%$ Teacher function retention under $16\times$ distillation. | Unfactorized $S \leftrightarrow M$ layers take $\sim 29\%$ of an 8K budget; uncompiled eager GPU launch latency is $38$--$49$ ms at $N=32$; exploratory 3-seed compression & un-decomposed lesion gains are bounded in Part V. |
| **Part III: TNN-II** (`src/tnn_v2/`) | Exp 13–16 | Shared-cell continuum cuts 8K control share to $4.66\%$ and lifts 8.2K routing accuracy to $84.98\% \pm 1.26\%$ ($+6.8$ pts over TNN-I at 32K); bit-exact (`0.0` diff) CUDA Graph replay cuts $N=32$ latency $13.4\times$ ($38.3 \to 2.86$ ms); same-checkpoint inference freeze costs $-14.9$ routing points ($3/3$ seeds). | Does not surpass TNN-I homogeneous at 8K ($85.40\%$); coupled stream reaches $72.81\%$ vs.\ Static-GRU $74.67\%$ at $\sim 60\times$ MACs; at 15K, trained-static coordinates match ON and score higher under random element loss. |
| **Part IV: TNN-III** (`src/tnn_v3/`, 5 seeds) | Exp 17–20 | 8.0K `TNN-III (K=1)` reaches statistical parity with Static-GRU on rule-shift streams ($75.16\%$ vs.\ $75.61\%$, $p=0.717$) and leads GRU on the shift shock ($70.25\%$ vs.\ $68.96\%$, $4/5$ seeds) at $4.16\times$ fewer MACs than TNN-II; `K=4` shields the cerebral core during reflex steps and cuts MACs $2.25\times$; same-checkpoint `Freeze-Motion` ($p=0.0104$, $5/5$) and `Scramble-Delay` ($p=0.0023$, $5/5$) confirm runtime spatial-timing reliance; reverses intact variable-tempo deficit under $30\%$--$50\%$ destruction ($+3.4$ to $+7.0$ pts over GRU); bit-exact CUDA Graph replay ($12.9\times$ stream speedup). | **Distance–Amplitude / Distance–Delay Coupling Paradox** limits intact long-lag ($\Delta T=7$) binding ($40.15\%$ vs.\ GRU $51.23\%$, $p=0.0092$); unfused PyTorch 2-tap `gather` becomes HBM-bandwidth-bound at $N \ge 128$. |
| **Part V: TNN-IV & Hybrids** (`src/tnn_v4/`, 10 seeds, 5-point LR) | Exp 21–24 | Myelinated affinity–delay decoupling raises handwritten-digit scanline accuracy by $+14.83$ to $+22.00$ pt over distance-coupled delays ($p_{\mathrm{holm}} \le 0.0002$, $10/10$ seeds). On composite switching streams at 8.0K and 24.0K, always-coupled `Hybrid_TX_Always` exceeds parameter-matched `Pure_Static_GRU` and `Dual_Gated_GRU_Control` by $+7.85$ to $+16.18$ pt ($p_{\mathrm{holm}} \le 0.0037$, $9/10$--$10/10$ seeds) and cuts standalone TNN seed SD $3\times$. Exact same-checkpoint $2\times 2$ lesion decomposition isolates dead-sender softmax masking (non-significant across all 15 tests, $\le 1.71$ pt, $p_{\mathrm{holm}} \ge 0.24$) from post-lesion runtime 3D coordinate/volume motion, which drives $+5.11$ to $+10.63$ pt of survival gain ($p_{\mathrm{holm}} \le 0.0413$, $9/10$--$10/10$ seeds). | No statistically significant intact gain was detected for runtime 3D motion over static or frozen random 3D coordinates when step sizes are tuned (aligning with Landsmeer et al., 2025). Dense `ResMLP` leads fixed-label lookup ($93.42\%$ vs.\ $52.17\%$) and tuned `Static-GRU` leads intact digit streams ($91.88\%$ stretched, $0.166$ ms Graph). `Hybrid_TX_Always` pays $2.68\times$--$3.33\times$ higher MACs ($327.7\text{K}$ vs.\ $122.1\text{K}$ at 8K) and $14.4\times$ higher CUDA Graph latency ($4.63$ vs.\ $0.32$ ms) than monolithic GRU; `Hybrid_Rev9_Surprise` breaks CUDA Graphs ($118.4$ ms eager) and under-fires under unit loss. |
| **Part VI: TNN-V & TNN-VI** (`src/tnn_v5/`, `src/tnn_v6/`, 3 val + 10 test seeds, 92 configs) | Exp 25–30 | Soft-Gaussian multi-tap annealing (`N6`) cuts Task T1 seed SD $4.5\times$ ($1.70$ vs.\ $7.72$, Pitman–Morgan $p_{\mathrm{PM}}=0.0001$; note T1 LR selection `3e-3` vs.\ `N2`'s `1e-2`). Inference-time stochastic resonance holds strictly under 4-bit quantized delays (`SR3`: $+1.36$ pt at 8K, $p_{\mathrm{holm}}=0.0085$; $+0.75$ pt at 24K, $p_{\mathrm{holm}}=0.0105$, $10/10$ seeds) by halving delay quantization MAE. Static 4-band delay-phase wave interference (`W4`, $+4+4N$ params) leads 5 of 6 wave settings (tying `W3` on 8K parity) and exceeds non-negative routing across all 6 ($+0.91$ to $+12.80$ pt at 24K, $p_{\mathrm{holm}} \le 0.0206$; stale echo $1.86\%$ vs.\ `W3` $16.07\%$). Across $D \in \{0\text{D}..6\text{D}, \text{Free}\}$, 3D records the highest numerical 24K L30/L50 survival ($77.23\%$/$70.61\%$), significantly exceeding 1D/2D/6D/`Free-NxN` ($p_{\mathrm{holm}} \le 0.0039$) and separating 2D/3D/6D lateral bypass ($+6.21$ to $+13.92$ pt) from 1D steric jamming ($+1.51$ to $+1.77$ pt). Across 8K–64K where `M3`/`M4` match hybrid `M7` ($1.0\times$ MACs), standalone `M5_Pure_TNN_VI` ($5.06\times$--$6.05\times$ `M7` MACs) reaches $76.42\%$/$68.74\%$ on 64K L30/L50 ($+6.58$ to $+13.12$ pt from 3D motion), $1.0\times$-MAC `M7` also significantly exceeds `M4` on 64K L30 ($+4.21$ pt, $p_{\mathrm{holm}}=0.0290$), and predicated `M8_Rev9_VI` restores post-lesion waking (`~0.31 -> 0.70–0.81`) inside bit-exact CUDA Graphs ($42.9\%$--$51.2\%$ active intact MAC savings). | Spatial Langevin coordinate noise (`N4`, `N5`) yields no Holm-significant mean accuracy gain ($p_{\mathrm{holm}} \ge 0.1803$), T1's `N6` variance drop is confounded with inner-validation LR (`3e-3` vs.\ `1e-2`), and `SR1`/`SR2`/`SR4` show TOST-verified null SR ($p_{\mathrm{TOST}} \le 0.0005$). On 24K streams, `0D` fixed taps match `3D` intact ($83.76\%$ vs.\ $83.25\%$), and `3D`'s $+4.87$/$+3.75$ pt L30/L50 margin over `0D` yields $p_{\mathrm{holm}}=0.0752$/$0.0738$ (no statistically significant difference detected). Under matched MACs (`1.0x M7`), `M4_IsoMAC_Causal_Transformer` leads intact streams across all scales ($97.71\%$ at 64K, $0.680$ ms vs.\ `M7` $84.03\%$, $8.363$ ms), and non-spatial `M2_MultiTap_Delay_GRU` ($86.76\%$, $0.733$ ms) matches `M7` intact at $\sim 0.28\times$ MACs. Static-shape predication in `M8` still executes dense GPU kernels ($10.267$ ms at 64K) and trades $-4.69$ to $-6.84$ pt intact accuracy vs.\ `M7`. |
| **Part VII: TNN-VII & TNN-LLM** (`src/tnn_v7/`, 10 seeds on Exp 31–33B; 5 seeds on Exp 34–35; 68 configs) | Exp 31–36 | Contextual $\mathrm{SU}(2)$ Pauli spinor rotations (`Q5`) lead 8K multi-lag XOR parity ($69.61\%$, $+5.72$/$+7.31$ pt vs.\ `Q2`/`Q4`, $p_{\mathrm{holm}} \le 0.0464$). Homeostatic surprise-gated chaos (`G5`) wakes selectively at shocks ($g_{\mathrm{liq}}\approx 0.20$, $p_{\mathrm{holm}} \le 0.0012$, zero-RNG $\mathrm{ACF}(1)\approx 0.70$). On `load_digits`-derived long-horizon streams ($T=196$ occluded scanlines `R-A`, $T=128$ Radon/STFT trajectories `R-B`), `R3_TNN_VII` significantly exceeds MAC-comparable `R1_IsoTF` under 30% destruction ($+31.73$/$+47.86$ pt, $p_{\mathrm{holm}} \le 0.0029$). Zero-training 256K Idle-GPU profiling verifies $O(1)$ state memory (`LM5`/`LM6`: $442.20$/$96.69$ KB vs.\ $O(T)$ Full-KV `LM3`: $160 \to 1280$ KB); at 64K `LM-A` ($n=5$), `LM6_ExoCortex` prevents `LM3`'s $T=512$ extrapolation collapse ($3.137$ vs.\ $4.207$ BPB, $p_{\mathrm{holm}}<0.0001$) and exceeds windowed `LM4` on L30 ($5.717$ vs.\ $7.884$ BPB, $p_{\mathrm{holm}}=0.0251$), while `LM5` leads L30 BPB ($3.388$). On frozen $W=32$ GPT-2 (124M, $n=5$), 64K fault-tolerant auxiliary state sidecar `P5` suppresses mid-stream L30/L50 lesion PPL collapse (`L50 PPL 1.87` vs.\ `4.48`–`12.79`, $p_{\mathrm{holm}} \le 0.0193$) and compresses L50 lesion PPL SD $11\times$--$24\times$ vs.\ `P3`/`P4`. Exp 36 20-hypothesis scorecard: `10 TNN-VII` (2 sanity checks `H07`/`H17`, 2 vs.\ Full-KV `LM3` `H12`/`H13`, 6 direct wins over trained baselines `H01`/`H02`/`H09`/`H10`/`H16`/`H20`), `4 competitor`, `6 no sig. diff.` | Born quadratic gating degrades classical CHSH contextual binding (`Q4` vs.\ `Q2`: $-8.89$ to $-20.45$ pt, $p_{\mathrm{holm}} \le 0.0126$), and `G5` chaos yields no significant task accuracy gain ($p_{\mathrm{holm}} \ge 0.25$). Without custom CUDA/Triton kernel compilation on Windows, pure-PyTorch `SlotFactorizedSpinorGather` (`Exp 33A`) increases peak VRAM ($19.5\%$--$183.1\%$). On `Exp 33B`, `R1`/`R2` lead intact accuracy with $20\times$--$98\times$ lower SD, and on L30 vs.\ lower-MAC `R2`, `R3` ties on `R-A` ($53.26\%$ vs.\ $53.24\%$) and leads $9/10$ seeds on `R-B` ($86.79\%$ vs.\ $71.98\%$, med.\ $95.10\%$ vs.\ $73.33\%$) with $p_{\mathrm{holm}}=0.3181$ (1-seed outlier variance). In `Exp 34`, `LM1`/`LM2`/`LM4` also satisfy $O(1)$ at smaller footprints ($1.13$--$40.00$ KB), `LM1_GRU` leads intact BPB ($2.890$), `LM6` matches `LM4` intact (`H14` null), and 64K `LM-B` stays near chance ($2.96\%$--$3.37\%$). In `Exp 35`, `P2`–`P5`'s low PPL ($1.29$--$1.45$) reflects in-domain shared-filler synthetic-narrative adaptation (not open-domain corpus PPL), OOW fact recall remains near chance across all methods ($5.68\%$--$6.51\%$, $p_{\mathrm{holm}}=0.8557$), and `P3`/`P4` achieve lower intact PPL ($1.29$/$1.30$ vs.\ $1.45$) at faster decode ($8.75$--$10.41$ vs.\ $42.09$ ms/tok). |
| **Part VIII: TNN-VIII** (`src/tnn_v8/`, $n=8$ on Exp 37/39, $n=10$ on Exp 38, $n=5$ on Exp 40; 40 configs) | Exp 37–41 | Time-parallel 4-band 3D delay-phase attention (`WF3`, 128K) breaks the $\sim 48\%$--$49\%$ online MQAR-Overwrite plateau (`80.65 ± 24.89%` mean, `96.75%` median vs.\ `WF1_RoPE` `48.10%`, $p_{\mathrm{holm}}=0.0317$), improves `WikiText-2` BPB over Differential Transformer `WF2` (`2.259` vs.\ `2.295`, $p_{\mathrm{holm}}<0.0001$), and matches `WF1_RoPE` (`2.266`) within $\pm 0.02$ BPB TOST ($p_{\mathrm{TOST}}=0.0030$); $O(1)$-memory `WF4` (`45.375 KB` across $T=64\text{--}1024$) sustains `99.06%` at $T=512$ NIAH ($+59.11$ pt over `WF2`, $p_{\mathrm{holm}}=0.0005$, $11.7\times$ tighter SD) and `94.37%` at $T=1024$. On real sensors (`Exp 38`, 24K), fault-untrained `TG4` leads intact `UCI-HAR` (`93.72%` vs.\ `TG3` `92.31%`, $p_{\mathrm{holm}}=0.0181$), compresses uniform 4-bit drift SD $7.3\times$ vs.\ `TG2`, and `TG4` / deterministic 4-bit chaos `TG5` (`0.0` CG diff; $+6.15$ pt over `TG4` on HAR Stuck-50%, $p_{\mathrm{holm}}=0.0040$) match `TG3` on `ECG5000` Mean30 ($p_{\mathrm{holm}}=0.0897$) while sustaining `94.01%`/`94.21%` under 50% `ECG5000` compute-unit sudden death ($+41.34$ pt over `TG2`, $p_{\mathrm{holm}}=10^{-6}$; $+14.11$/$+14.31$ pt over `TG3`). Aux-loss-free 3D steric repulsion (`SM5`, 144K) raises `WikiText-2` routing entropy over `SM2` (`0.902` vs.\ `0.830`, $p_{\mathrm{holm}}=0.0049$; dead experts `20.83% -> 0.52%` vs.\ `SM4`) at `0.572 ms` CG and on Multi-Domain 50% expert crash (`3.227 ± 0.355` BPB; `HealOFF` `3.240`) both improves over static-3D `SM4` (`3.878`, $p_{\mathrm{holm}}=0.0153$) and **matches Switch aux-loss `SM3` (`3.223 ± 0.311` BPB) without auxiliary loss**. Non-oracle `MW4` (160K) retains `83.32%` intact online MQAR (`66.80%` at `BER=1e-3`) and trends $-0.442$ BPB below `MW3_SwitchMoE` on Moderate compound faults (`5.736` vs.\ `6.178`, $4/5$ seeds). Exp 41 audit: param err $\le 0.767\%$, `23/23` bit-exact CGs, 20-hypothesis scorecard `5 TNN-VIII / 4 competitor / 1 TOST equiv. / 10 no sig. diff.` | `WF3`/`MW4` exhibit bimodal MQAR convergence across seeds ($3/8$ `WF3` seeds and $1/5$ `MW4` seeds remain near the $\sim 49\%$ basin), and unfused $(B,H,B_f,T,T)$ 4-band phase attention incurs $6.3\times$--$9.5\times$ higher CG latency (`6.09`–`7.73 ms` vs.\ `0.81`–`0.88 ms` RoPE). On `UCI-HAR` multi-channel sensor blackouts, properly scaled fault-trained `TG3_DropGRU` leads Mean 30%-Fault (`90.77%` vs.\ `TG4` `87.31%`, $p_{\mathrm{holm}}=4\times 10^{-6}$) at `0.251 ms`. In `Exp 39`, Switch aux loss `SM3` achieves lower Multi-Domain Gini (`0.015` vs.\ `0.226`, $p_{\mathrm{holm}}=3\times 10^{-6}$), and same-checkpoint `HealON` vs.\ `HealOFF` isolation reveals that `SM5`'s 50%-crash resilience comes from training-time 3D steric load balancing rather than post-crash 3D expert drift (null at 50%, $p_{\mathrm{holm}}\ge 0.4916$; $+0.086$ to $+0.401$ BPB penalty at 25%). In `Exp 40` ($n=5$, Wilcoxon two-sided floor `0.0625`), unprotected float32 wave-frequency scalars make `MW4` sensitive to `BER=1e-5` bit flips on `WikiText-2` Light faults (`4.283` vs.\ `MW3` `3.534` BPB, $p_{\mathrm{holm}}=0.0375$), and Moderate crossover yields $p_{\mathrm{holm}}=0.1753$. |
| **Part IX: TNN-IX & TNN-X** (`src/tnn_v9/`, `src/tnn_v10/`, $n=16$/$8$/$5$ on Exp 42; $n=8$ on Exp 43A/44; $n=10$ on Exp 43B/45; 41 configs) | Exp 42–46 | Pairing `CausalShortConv` ($k=3$) with a $32\times 32$ block-recursive WY exact delta solver (`B6`, `46.500 KB` / `58.88 KB` strict $O(1)$ state) reaches `78.64 ± 26.94%` (median `95.25%`) on Hard Out-of-Window MQAR (`T=256`, all writes $> W=32$; $+72.72$ pt over `WF4` `5.92%`, $p_{\mathrm{holm}}=0.0008$; $+38.94$ pt over `RoPE` `39.71%`, $p_{\mathrm{holm}}=0.0200$), `100.00 ± 0.00%` across $T=128\dots 1024$ Noisy NIAH ($+10.16$ pt over `RoPE` at $T=1024$, $p_{\mathrm{holm}}=0.0045$), and `2.252` BPB on `WikiText-2` ($p_{\mathrm{TOST}}=0.0105$ vs.\ `RoPE`). Across 100 MQAR epochs (`Exp 43A`), `C1_RoPE` reaches $\ge 90\%$ on `0/8` seeds (`48.41%`), whereas $O(1)$ delta models reach $\ge 90\%$ on `6/8` seeds (log-rank $p=0.0023$). Under 50% non-zero `stuck_at_rail (+2.0)` and `erratic_noise N(0, 2.5^2)` faults (`Exp 43B`), intrinsic variance-and-MAD-gated `G5_TNN_NeuOS_EntropyGuard` preserves `61.50 ± 3.51%` `ECG5000` and `79.65 ± 4.45%` `UCI-HAR` Macro-F1 ($+33.71$ to $+53.65$ pt over zero-detect/dropout controls `G2`–`G4`, $p_{\mathrm{holm}}<0.0001$). Single-binary index-free 3D continuous-field tiles (`F3`, `Exp 44`) scale across $N=4\dots 32$ (`91.54%`–`92.10%`) and gain $+54.39$ pt 30%-fault Macro-F1 over fixed-index `F1` ($p_{\mathrm{holm}}<0.0001$). Exp 46 audit: param err $\le 0.275\%$, `33/33` bit-exact CGs, 20-hypothesis scorecard `8 Supported / 3 TOST Equiv. / 2 Control Leads / 7 Null`. | Byte-for-byte matched **strictly real Gated DeltaNet `C2` (`87.33%` 100-ep MQAR, `100.00%` $T=1024$ NIAH) and complex phasor `C3` (`89.92%`, `98.40%`) are statistically indistinguishable** ($p_{\mathrm{holm}}=1.0000$ and $0.7012$), showing that $O(1)$ associative recall stems from the real Gated DeltaNet mechanism (`ShortConv + local window + exact WY delta erasure`) rather than complex phase rotation. Zero-retraining $\ln(1+\Delta t)$ lag clamping at $T=1024$ (`55.99% -> 56.74%`, $p_{\mathrm{holm}}=0.0653$) falsifies V5's phase-drift hypothesis and isolates full-window softmax denominator dilution. On 50% `stuck_at_zero`, fair zero-detection rescaling on GRU (`G2`/`G3`) closes the gap (`62.09%` vs.\ `61.27%` `ECG5000` Macro-F1). Under global full-sensor observation on `UCI-HAR` (`Exp 44`), coordinate-free `F2_IndexFree_SetAttn_NoCoords` (`92.64%`) matches `F3`, bisection/re-fusion is TOST-invariant ($p_{\mathrm{TOST}}<10^{-9}$), and unnormalized steric repulsion causes a $-0.56$ pt overcrowding dip at $N=32$ ($p_{\mathrm{holm}}=0.0352$). In `Exp 45`, `0-byte` reset `S1` (`+5.56 pt`) shows `S4`'s `+6.00 pt` cross-window rise is a chronological activity-order effect (net $+0.44$ pt, $p_{\mathrm{TOST}}=0.0468$), while `192-byte` FiLM `S2_SlowGRU` (`85.33%`) leads `S4` (`80.03%`) by $+5.30$ pt ($p_{\mathrm{holm}}<0.0001$). |
| **Part X: TNN-XI** (`src/tnn_v11/`, $n=10$ on sensors, $n=8$ on RoPE & Exp 48; 12 clean-trained configs) | Exp 47–49 | Zero-parameter clean-calibrated plug-in `D3_NeuOS_Guard_v2` evaluated on the **exact same clean-trained checkpoints** exceeds `D2_Ranger_Clip` ($0.1\%$–$99.9\%$ quantile clamp) on **5 of 6 in-range Stealth50 benchmarks** (`ECG5000_DelayGRU`: `23.01% -> 41.49%` F1, $+18.48$ pt, $p_{\mathrm{holm}}=0.0003$; `ECG5000_TNN`: `50.96% -> 59.88%`, $+8.91$ pt, $p_{\mathrm{holm}}=0.0072$; `UCIHAR_DelayGRU`: `68.39% -> 75.90%`, $+7.51$ pt, $p_{\mathrm{holm}}=0.0004$; `UCIHAR_TNN`: `70.20% -> 81.17%`, $+10.97$ pt, $p_{\mathrm{holm}}=0.0009$; `RoPE` MQAR: `33.67% -> 36.32%`, $+2.66$ pt, $p_{\mathrm{holm}}=0.0148$), on **OOR50** (`UCIHAR_DelayGRU`: `40.05% -> 72.97%`, $+32.92$ pt, $p_{\mathrm{holm}}<0.0001$; `UCIHAR_TNN`: `43.96% -> 80.39%`), and on **2 of 2 physical IEEE-754 SRAM weight bit-flip SEU tests** (`UCIHAR_DelayGRU`: `70.28% -> 75.27%`, $p_{\mathrm{holm}}=0.0010$; `RoPE` `WikiText-2` SEU: `8.000 [D0] -> 5.453 [D2] -> 5.236 [D3]` BPB, $p_{\mathrm{holm}}=0.0305$; MQAR SEU `0.25% -> 31.87% -> 38.02%`), while under identical `D3`, `TNN_MorphoCore` exceeds `DelayGRU` by $+5.27$ pt on `UCI-HAR` Stealth50 ($p_{\mathrm{holm}}=0.0108$). In **Exp 48B** (embodied 4-zone tetrahedral local Gaussian receptive fields, 64K), non-oracle 3D port-coverage migration (`T4_HealON`) recovers **`75.13 ± 9.90%`** after a 1-zone direct bullet-hole hit vs.\ **`25.57 ± 0.63%`** on the exact same checkpoint with coordinates frozen (`T3_HealOFF`, **`+49.56 pt`**, $p_{\mathrm{holm}}<0.0001$, $8/8$ seeds) and vs.\ `50.98 ± 17.41%` on coordinate-free `T2_SetNo3D` (**`+24.15 pt`**, $p_{\mathrm{holm}}=0.0209$); cross-hemisphere re-fusion recovers **`+54.88 pt`** (`42.62% -> 97.50%`, $p_{\mathrm{holm}}<0.0001$); and $1/\max(1, N/12)$ density normalization eliminates `Exp 44`'s high-$N$ overcrowding (`47.87%` at $N=4$ vs.\ `47.79%` at $N=24$). Exp 49 audit: param err $\le 0.346\%$, `15/15` bit-exact CGs, 20-hypothesis scorecard `13 Supported / 1 TOST (at floor) / 1 Non-Inferior / 1 Intact LM Regression / 1 Control Leads / 3 Null`. | On intact `RoPE_Transformer` `WikiText-2`, always-on per-unit `D3` triggers false-positive isolation on heavy-tailed bursty sparse SwiGLU channels, **degrading intact BPB from `2.298` (`D0`) / `2.306` (`D2`) to `4.735 ± 0.133`** (`H09` regression, $p_{\mathrm{holm}}<0.0001$) and trailing `D2_Ranger` on `WikiText-2` Stealth50 (`5.821` vs.\ `4.557` BPB, `H10`)—demonstrating that sparse language models require a layer-level anomaly circuit-breaker deadband ($\tau_{\mathrm{trip}}\approx 5\%$). Pure-PyTorch per-step sort-median and 4-lag checks also raise CG latency (`0.182 -> 20.541 ms` GRU, `2.592 -> 7.115 ms` TNN, `1.158 -> 9.054 ms` RoPE), motivating a fused Triton/CUDA ring-statistics kernel. In **Exp 48A** (spatial-hint-free 6-key + 3-overwrite modular sum), all four models remain at `12.50%`–`12.87%` even when intact (= 8-class random chance `12.5%`), rendering `Exp 48A` **inconclusive due to excessive single-stream task difficulty (non-convergence floor effect)**; and in `Exp 48B`, density-normalized fission holds flat rather than increasing capacity from $N=4 \to 24$ (`-0.08 pt`, $p_{\mathrm{holm}}=0.8995$, `H20` null). |
| **Parts XI–XII: TNN-XII** (`src/tnn_v12/`, $n=8$–$10$, 54 configs) | Exp 50–56 | $100.00\%$ bit-exact $O(1)$ Morpho-Comprypto (`1.371` BPB on long-range logs vs.\ `5.516` `zlib`; `2.439` BPB on `WikiText-2`); non-invertible 4-bit chaos + ARX + `SHAKE-256` eliminates white-box Adam key inversion (`63.05% -> 0.00%`, $p_{\mathrm{holm}}<0.0001$). Split-tally probes yield `80.87 pt` (`P2`) / `63.35 pt` (`P3`) secrecy margins; narrow-slit streaming recovers `+35.85 pt` on 1-zone burst drops (`60.48%` vs.\ `24.62%` `HealOFF`). Conv-free `WaveFormer` reaches **`93.13%`** vs.\ `RoPE+ShortConv` `84.03%` and plain `RoPE` `58.07%`, and under strict $O(1)$ memory on Hard Out-of-Window Task A2 ($>W=32$), `Real Gated DeltaNet` leads symmetric `WinRoPE+ShortConv` by **`+34.25 pt`** (`54.74%` vs.\ `20.49%`, $p_{\mathrm{holm}}=0.0098$). `HomeoGuard_v3` 5% layer deadband cures V6's intact `WikiText-2` false positives (`3.3566 -> 2.3375` BPB, TOST $p<0.0001$ vs.\ `2.3289` `D0`). On a continuous $4\times 4 = 16$-zone sensor surface under a $2\times 2$ crater (`Exp 55B`), spatial migration reaches **`97.56 ± 4.26%`** vs.\ `72.88%` clean `T2_Static` and `28.03%` same-checkpoint `T3_Static` (`+69.52 pt`, $p_{\mathrm{holm}}<0.0001$). `47/47` bit-exact CGs. | Adding symmetric `ShortConv(k=3)` at `lr=3e-3` enables short-horizon $T=128$ `RoPE` escape (`58.07% -> 84.03%`). Coordinate-free `P2` leads `P3` on abstract probe margins (`80.87` vs.\ `63.35 pt`), and symmetric port rebalancing produces an exact tie on discrete 4-zone ports (`80.68%` vs.\ `80.67%`, `Exp 55A`). **Version 8 Post-Audit Settlements (`Exp 86A/86C`):** V7's `27.00%` `T2b` score in `Exp 55B` stemmed from a `+10` crater-exclusion offset and 18-step raw-coverage overwrite bug (`T2b_Fixed` reaches **`84.81 ± 14.97%`**, narrowing `T4`'s lead to `+12.75 pt`, $p_{\mathrm{holm}}=0.1556$, with $3.5\times$ lower SD, $p_{\mathrm{PM}}=0.0040$; V7's `+70.55 pt` claim is retracted), and V7's `HomeoGuard_v3` `DelayGRU` drop (`18.20%` intact / `20.08%` unseen) was a 1-line duplicate-history bug at `homeoguard_v3.py:673`. `<1%` scalar `int16` SEU hardening is insufficient (`+1.17 pt`, null), and window shuffling removes apparent `192B` slow-state slopes (`Exp 55C`). |
| **Part XIII: TNN-XIII** (`src/tnn_v13/`, $n=8$–$10$, 18 configs) | Exp 57–60 | Non-destructive Ridge neighbor imputation + Do-No-Harm gate (**`LiquidRepairGuard HGv4`**) maintains Gate-2 intact (`92.34%` vs.\ `92.37%` `D0`) and unseen-fault parity (`87.63%` vs.\ `87.71%` `D0` / `87.63%` `Ranger`, TOST $p<0.0001$) while exceeding `Ranger` on in-range **`Stealth50`**: **`+5.69 pt`** on `UCI-HAR` (`77.81%` vs.\ `72.12%`, $p_{\mathrm{holm}}=0.0001$) and **`-0.4108 BPB`** on `WikiText-2` (`4.2836` vs.\ `4.6944` BPB, $p_{\mathrm{holm}}<0.0001$). `40`-byte $100\%$-tensor **`Full_BFP16_TMR`** lifts SRAM SEU Macro-F1 from `28.15%` to **`91.27%`** (`UCI-HAR`) and `31.37% -> 61.49%` (`ECG5000`). On intact 207-sensor `METR-LA`, `GraphWaveNet` (`3.375 mph`) significantly improves upon input-blind `DoW x ToD` historical mean `B0` (`4.182 mph`). On real 64ch 3D `PhysioNet` scalp EEG, 3D fields + `HGv4` hold **`37.60%`** Macro-F1 on unlabeled stealth craters vs.\ `22.19%` `3D-GNN` ($p_{\mathrm{holm}}<0.0001$). `19/19` bit-exact CGs (`8` effective Supported hypotheses after V8 supersessions). | **Version 8 Post-Audit Settlements (`Exp 86B/86C`):** V7's `Old HGv3` `20.58%` baseline inherited `Exp 54`'s duplicate-history bug (`HGv4` provides Do-No-Harm parity rather than unseen-fault rescue); and on `METR-LA` 30% regional blackouts (`Exp 58`), input-blind `B0_Historical_DoW_x_ToD_Mean` achieves **`4.114 mph`**—lower than every raw V7 model (`G3_SetRebal` `5.26 mph`, `G5_LiquidTNN` `8.10 mph`, raw `z=-4.57` `GraphWaveNet` `39.98 mph`)—so V7's `METR-LA` regional blackout-resilience claim is cleanly retracted. On 64ch 3D scalp EEG, skull/scalp volume conduction makes same-checkpoint `HealON` vs.\ `HealOFF` TOST-equivalent (`37.60%` vs.\ `37.73%`, $p_{\mathrm{TOST}}=0.0311$). |
| **Part XIV: TNN-XIV** (`src/tnn_v14/`, $n=8$, 17 configs) | Exp 61–65 | Modular **`Rev-9`** hybrids match `GraphWaveNet` intact highway accuracy (`3.460`–`3.531` vs.\ `3.421 mph`, TOST non-regression $p<0.0001$, significantly below `4.182 mph` `B0`). Continuous-field TNNs transplant zero-shot from 64ch EEG to 8ch wearables (**`90.96%`** vs.\ `50.23%` fixed `3D-GNN`, $+40.73$ pt, $p_{\mathrm{holm}}=0.0009$) and across cities from `Los Angeles METR-LA (207)` to `San Bernardino PeMS08 (170)` (**`1.648`** vs.\ `2.095 mph`, $p_{\mathrm{holm}}<0.0001$). On `GPT-2 124M`, `Block256-BFP16-TMR` (`238.74 MB`, `+0.59%`, intact $\Delta\mathrm{PPL}=-0.0018$) exceeds Hsiao `SECDED(72,64)` (`267.02 MB`, `+12.50%`) on spatial **`MCU-2` (`13.59%` vs.\ `3.70%`)** and **`MCU-4` (`7.98%` vs.\ `0.03%`)** bursts. Frozen-weight `384-byte` coordinate tracking lowers multi-week `METR-LA` late-drift MAE from `6.806` to **`5.622 mph`** ($p_{\mathrm{holm}}\le 0.0003$, also improving over `384B` FiLM `6.092` and shuffled `5.718 mph`, $p_{\mathrm{holm}}=0.0308$). `19/19` bit-exact CGs (`10` effective Supported after V8 supersessions). | **Version 8 Post-Audit Clarifications (`Exp 86B` & `Exp 62A`):** Under 30% `METR-LA` regional blackouts (`Exp 61`), input-blind `DoW x ToD` historical mean `B0` scores **`4.167 mph`** (below raw `Rev-9` `5.520`–`9.003 mph` and TOST-equivalent to fairly imputed `GraphWaveNet`/`Rev-9` `4.185`/`4.195 mph`), retracting V7's `Rev-9` blackout claim. On zero-shot $64\to 8\text{ch}$ wearable EEG (`Exp 62A`), mobile 3D `X5` (`90.96%`) trails static 3D `X4` (`92.72%`) and permutation-invariant `SetAttn` `X3` (`94.51%`, $-3.56$ pt, $p_{\mathrm{holm}}=0.0596$; `LA -> PeMS08` `SetAttn` `1.621 mph`). Distance-fallback `GraphWaveNet` leads Unseen-30 Kriging (`7.02` vs.\ `8.49 mph`), and `SECDED(72,64)` leads plain `Block256-BFP16-TMR` on isolated low-BER single-bit SEUs (`13.37%` vs.\ `4.60%`). |
| **Parts XV–XVI: TNN-XV** (`src/tnn_v15/`, $n=8$, 12 configs) | Exp 66–72 | Hybrid **`BFP16-TMR+MSB4`** protects `GPT-2 124M` across *both* single-bit SEUs and spatial MCU bursts in **`246.16 MB`** (`20.86 MB` smaller than `267.02 MB` `BF16-SECDED` while lifting all-regime mean accuracy from `11.50%` to **`28.64%`**, $p_{\mathrm{holm}}<0.0001$). **`Lazy Rev-9`** fast-path gating cuts intact `METR-LA` latency up to **`7.60x`** (`25.463 -> 3.350 ms`). `Rosetta3D` doubles 4-tier VM execution match over `RoPE` (`72.09%` vs.\ `35.33%`) with `2,939.5` directed $k\ge 3$ simplicial cliques ($Z=+105.55$). The **`TNN <-> ANN` Phase-Transition Compiler** crystallizes liquid TNNs into `1.24x` faster solid GEMMs and remelts upon 30% damage to recover **`+11.50 pt`** (`78.69% -> 90.19%`). **Inertial-asymmetry mitosis** scales a single checkpoint monotonically from $N=4\to 24$ (**`90.06% -> 99.22%`** vs.\ `92.02%` symmetric, $p_{\mathrm{holm}}<0.0001$). **3D Morton NVMe SSD paging** with velocity prefetch & sleep consolidation cuts resident GPU VRAM **`148.5x`** (`64.01 -> 0.431 MB`) at a **`97.49%`** cache hit rate and **`100.00%`** post-sleep recall. `16/16` bit-exact CGs. | `Exp 66B` `Lazy Rev-9` validates strictly the intact fast-path speedup (`METR-LA` regional blackout claims retracted in `Exp 86B`). Coordinate-free `DeltaSet` reaches `85.12%` on Rosetta VM execution. Single-sphere 3D surgery (`Exp 68A`) preserves `99.48%` syntax validity but achieves only `14.05%` causal edit specificity (due to shared register neighborhoods), and additive residual steering on frozen `GPT-2 124M` (`Exp 68B`) degrades clean `WikiText-2` PPL by `+3.0812`. In `Exp 69B`, an underfit `d=96` Transformer teacher (`25.49%`) bounds cross-architecture cartridge gains (`29.22%` vs.\ `28.61%` standalone GRU). In `Exp 71`, Python `ThreadPoolExecutor` async scheduling adds `+0.046 ms` overhead on sub-millisecond `0.142 ms` steps (`V2_MortSync` leads raw step latency). |
| **Part XVII: TNN-XVII ("Project Mosaic")** (`src/tnn_v16_mosaic/`, $n=8$, 8 cached LLMs, 19 configs) | Exp 73–76 | Profiles 8 offline cached LLMs (`0.12B`–`3.2B`: `gpt2` through `Llama-3.2-3B`) across 6 anchor-aligned tasks (`+7.22 pt` pool Oracle gap `88.33%` vs.\ `81.11%` best single; `0.9686` PCA-free native 3D task silhouette). **External-donor-free Type-2 intra-model self-rescue** bypasses late-layer output suppression to lift accuracy from **`6.67%` to `38.33%`** (`+31.67 pt`, $p_{\mathrm{holm}}<0.0001$). **`HGv4`-gated Exact-Delta P209 orthonormal subspace replacement** lifts pooled recipient accuracy $+7.92$ pt ($p_{\mathrm{holm}}=0.0058$) while curing additive steering's fluency collapse (`WikiText-2` $\Delta\mathrm{PPL}$ **`+36.45 -> +0.0335`**, TOST $p<0.0001$) and compiling into a **`2.4 KB`** BFP16 solid patch (**`14.88x`** faster). **Equal-FLOPs 8-LLM symbiosis** reaches **`82.92%`** at **`66.50 GFLOPs`** (`40.2%` of `Llama-3.2-3B`'s `165.34 GF`, **`+6.25 pt`** above `Llama-3.2-3B` and `+5.28 pt` above confidence cascading, $p_{\mathrm{holm}}<0.0001$). `7/7` bit-exact CGs. | Three of six tasks (`T1`, `T3`, `T5`) show `0.0 pt` Oracle gap beyond the best single model (complementarity concentrates in `T4` Rosetta `40%` small-over-largest inversions and `T6` entity recall). On abstract fixed-layer LLM hidden states, 3D `Mosaic3D` routers and Exact-Delta bridges are **formally TOST-equivalent** to parameter-matched coordinate-free `MLP` routers (`85.56%` vs.\ `85.72%` solvability; `82.92%` vs.\ `83.26%` symbiosis, $p_{\mathrm{TOST}}\le 0.0315$) and linear `P209` projections (`42.36%` vs.\ `41.94%`). |
| **Part XVIII: TNN-XVIII ("Project Liquid Growth")** (`src/tnn_v17_liquid_growth/`, $n=8$) | Exp 77–81 | **Task-ID-free 10-stage continual nullspace growth** (`C5`) on frozen `Qwen2.5-0.5B` & `gpt2` limits backward forgetting to **`0.75 pt`** (`-22.60 pt` vs.\ `SeqLoRA`, `-15.57 pt` vs.\ `EWC`, $p_{\mathrm{holm}}<0.0001$) with clean `WikiText-2` $\Delta\mathrm{PPL} = \mathbf{-0.0006}$ (TOST $p<0.0001$). On **zero-prior inference-time latent state relay** over unseen fictional facts (`0.00%` base & self-rescue free-gen, live donor forward pass at inference), Exact-Delta bridging achieves **`96.67%` free-gen / `100.00%` 4-choice** within family (`78A`) and **`84.17%` (`Llama-3.2-1B`) / `71.25%` (`gpt2`) 4-choice** across foreign model families (`78B`, $p_{\mathrm{holm}}<0.0001$). **Autonomous continuous-depth migration** along the ANN's real layer axis $z \in [0, L-1]$ (`Exp 79`) reaches **`95.0%`** (`D5` `61.02%`) and **`91.2%`** (`D6` wormhole `58.59%`) of brute-force all-layer Oracle accuracy in **`4.24x` less search time**. Direct zero-sidecar 10-patch weight baking into a shared-exponent **`BFP16-Int16` integer ledger** (`Exp 80` `B4`) matches dynamic hooks (`56.51%` vs.\ `56.46%`, TOST $p<0.0001$, `-1.60 ms`), halves ungated $\Delta\mathrm{PPL}$ (`+33.84 -> +16.16`), and achieves algebraic **`0.0000%` permuted un-bake bit corruption (`SHA-256 MATCH = True` across 100% of seeds)** via exact non-overflowing Abelian integer-group arithmetic vs.\ `41.60%`–`42.26%` corrupted words in standard FP16 merges. `7/7` bit-exact CGs. | In `Exp 77`, strict nullspace + conservative `HGv4` thresholds trade lower Stage-10 plasticity than an unconstrained coordinate-free adapter bank (`C4`: `55.21%`, `2.49 pt` forgetting, `+0.59` $\Delta\mathrm{PPL}$ vs.\ `C5` `44.22%`). In `Exp 78`, linear `Procrustes` is equal on `78A` (`96.67%` / `100.00%`, TOST) and slightly higher on `78B` 4-choice (`86.67%` / `73.33%`), while cross-family open-ended multi-subword free generation hits a **`7.08%`–`16.67%` single-anchor cross-tokenizer lexical ceiling** due to divergent BPE subword segmentation. In `Exp 80`, removing runtime `HGv4` activation gates during direct weight baking still incurs `+16.16` ungated `WikiText-2` $\Delta\mathrm{PPL}$ (vs.\ `-0.0006` gated dynamic hooks). |
| **Part XIX: TNN-XIX ("GeoNet Morphological White-Box Suite")** (`src/tnn_v18_whitebox/`, $n=10$ fresh seeds `100–109`, 190 runs, 3 sanity gates) | Exp 82–85 | Removing content-based attention ($q^\top k$) and per-element weights completely (single shared `GRUCell` + 3D Euclidean Gaussian coupling only) replicates **out-of-sample 2-way (`DDI = 0.724 ± 0.107` vs.\ `0.095` `shared`, $p_{\mathrm{holm}}=0.0004$, `Exp 82`) and 3-way (`DDI_3 = 0.652 ± 0.192` vs.\ `0.058`, $p_{\mathrm{holm}}=0.0018`, `Exp 83A`) functional module separation**. On a hierarchical nonlinear confluence task $y_C = (y_A + y_B) \bmod 5$ (`Exp 83B`), pure-3D Voronoi C-bridge ablation drops $y_C$ accuracy by **`76.1 ± 4.8%`** with **`0.0 ± 0.0%` collateral drop** on $y_A, y_B$ (**`DBDS = 0.629 ± 0.088`** vs.\ `0.144` `frozen_bridge`, $p_{\mathrm{holm}}<0.0001$, and `+0.275` over blind $k$-means `0.354`). Extending static BIMT (Liu et al., 2024; Nainani, 2024) into **inference-time dynamic 3D morphing** (`Exp 84`, param-matched $\le 0.0383\%$), counterfactual **3D trajectory swapping** flips the computed nonlinear function at **`100.0%` (`M1` pure-geometric)** and **`88.8%`–`92.0%` (`M2` dual-channel)** vs.\ `20.0%` static `M3` ($p_{\mathrm{holm}}<0.0001$), while `Freeze P(0)` drops `M1` to `54.42%` (vs.\ `98.81%` norm-matched random drift). Exp 85 audit: `11 Supported / 5 TOST Equiv. / 2 Null`. | All `<95%` runs are strictly logged and excluded (`Exp 82` `frozen` `9/10` solved; `Exp 83A` `frozen3` `7/10`; `Exp 83B` `bridge_dag` `9/10`; `Exp 84` `M1` `8/10` at $\lambda=0.03$ and `6/10` at $\lambda=0.12$). Moran's $I$ yields `4/10` false positives on `shared` (`p < 0.05`) and is excluded as primary evidence. In `Exp 82`, wall-eviction (`0.0/32`) and pairwise synergy (`0.146`) are negligible; $71.1\%$ of near-port units are individually redundant parallel relays whose simultaneous cluster ablation drops accuracy by `67.9%`. In `Exp 84`, static `M3` matches `M2` on intact accuracy (`100.0%`) and wiring cost (TOST equivalent, $p_{\mathrm{TOST}}\le 0.0448$, `0/10` unsolved), showing dynamic morphing's advantage on 2-context tasks is white-box trajectory legibility/steerability rather than raw capacity. |
| **Post-Audit Settlement Suite** (`src/tnn_v19_v8_settlement/`, $n=8$–$10$, 3 sanity gates) | Exp 86 (`86A`–`86C`) | **(86A)** Identifies & fixes two compounded bugs in V7's `Exp 55B` `T2b` (`+10` crater-exclusion offset + 18-step raw-coverage overwrites in `spatial_array_controls.py:312-316`): symmetric baseline-relative deficit rebalancing lifts `T2b_Fixed` from `27.00%` to **`84.81 ± 14.97%`** vs.\ `T4_Tile3D_Liquid` **`97.56 ± 4.26%`** (`+12.75 pt`, $p_{\mathrm{holm}}=0.1556$, **`3.5x` lower SD**, Pitman–Morgan $p_{\mathrm{PM}}=0.0040$; `+24.67 pt` over clean `T2_Static` `72.88%`, $p_{\mathrm{holm}}=0.0424$; `+69.52 pt` over same-checkpoint `T3_Static` `28.03%`). **(86B)** Evaluates training-only input-blind `B0_Historical_DoW_x_ToD_Mean` on `METR-LA`, confirming significant intact neural gains (`GraphWaveNet` `3.443`, `Rev-9` `3.541` vs.\ `B0` `4.182 mph`, $p_{\mathrm{holm}}<0.0001$). **(86C)** Live same-checkpoint forensic proof confirms reusing `h_prev_safe` at `homeoguard_v3.py:673` restores `DelayGRU` intact F1 from `9.19%` to **`93.67%`** (matching `D0` across `3/3` seeds), isolating `HGv4`'s verified positive margin strictly to **`Stealth50`** (`+5.69 pt` HAR, `-0.4108 BPB` WT2). | **(86A)** V7's `+70.55 pt` `Exp 55B` `T2b` claim is retracted (mean difference `+12.75 pt` is non-significant at $n=8$, $p_{\mathrm{holm}}=0.1556$, leaving variance compression and same-checkpoint `+69.52 pt` migration). **(86B)** Under 30% `METR-LA` regional blackouts, input-blind `B0` (`4.114 mph` Exp 58 / `4.167 mph` Exp 61) achieves lower MAE than every raw V7 model (`5.26`–`9.00 mph`) and matches fairly imputed `GraphWaveNet`/`Rev-9` (`4.138`–`4.195 mph`, TOST equivalent without improvement), cleanly retracting V7's `METR-LA` regional blackout-resilience claim. **(86C)** V7's framing that `HGv4` solved an intrinsic unseen-fault collapse is retracted (`HGv4` `87.63%` reflects Do-No-Harm parity with `D0` `87.71%` and `Ranger` `87.63%`). |

### Version 8 Architectural Synthesis & Unified Three-Boundary Law of Spatial Coordinates

Across all **19 Parts and 86 controlled multi-seed experiments**, Version 8 consolidates four verified technical pillars and establishes a unified three-boundary law governing spatial coordinates in neural computation:
1. **Hardware & Physical SRAM Resilience (`HGv4` + `BFP16-TMR+MSB4`)**: Zero-parameter clean-calibrated `LiquidRepairGuard (HGv4)` maintains Gate-2 intact and unseen-fault Do-No-Harm parity with undefended `D0` and `Ranger` (`87.63%`, TOST $p<0.0001$) while improving in-range `Stealth50` (`+5.69 pt` `UCI-HAR`, `-0.4108 BPB` `WikiText-2`), and shared-exponent `BFP16-TMR+MSB4` protects `GPT-2 124M` against both single-bit SEUs and spatial multi-cell bursts in `246.16 MB` (`20.86 MB` less SRAM than `BF16-SECDED`, `28.64%` vs.\ `11.50%` all-regime accuracy).
2. **Constant-Memory $O(1)$ Sequence Modeling, Physical Drift Tracking & Hierarchical Morton SSD Memory**: `CausalShortConv` + chunk-parallel WY real Gated DeltaNet (`46.50`–`58.88 KB` strict $O(1)$ state, `+34.25 pt` fair $O(1)$ out-of-window lead, `100.00%` $8\times$ NIAH), `384-byte` frozen-weight physical sensor drift adaptation (`6.806 -> 5.622 mph`), zero-shot $64\to 8\text{ch}$ wearable EEG (`90.96%` vs.\ `50.23%` fixed `3D-GNN`) and cross-city (`LA -> PeMS08`) transplantation, `90.06% -> 99.22%` inertial-asymmetry mitosis, and `0.431 MB` resident VRAM ($148.5\times$ reduction) 3D Morton Z-order NVMe SSD Cortex paging (`97.49%` hit rate, `100.00%` consolidated recall).
3. **White-Box Frozen-LLM Symbiosis, Latent State Relay & Algebraic Reversible Growth**: Donor-free Type-2 self-unsuppression (`6.67% -> 38.33%`), fluency-safe `HGv4`-gated Exact-Delta P209 subspace replacement ($\Delta\mathrm{PPL}=+0.0335$, `2.4 KB` $14.88\times$ solid patch), `82.92%` 8-LLM symbiosis at `40.2%` of `Llama-3.2-3B` FLOPs (`+6.25 pt`), zero-prior inference-time latent state relay (`96.67%` same-family free-gen; `71.25%`–`84.17%` cross-family 4-choice where `Procrustes` is equal or slightly higher), `0.75 pt`-forgetting Task-ID-free 10-stage nullspace growth, and algebraic `0.0000%`-corruption `SHA-256` reversible `BFP16-Int16` weight baking.
4. **Unified Three-Boundary Law of Spatial Coordinates**:
   - **Regime I — Discrete/Fixed-Index Ports, Global Observations, Periodic Blackout Priors & Abstract Fixed-Layer Routing (Equivalence or Control Parity)**: Under global observations (`Exp 44, 62A`), discrete or consistently indexed ports with symmetric deficit rebalancing (`Exp 55A`: `80.68%` vs.\ `80.67%`; `Exp 86A`: fair `T2b_Fixed` `84.81%` vs.\ `T4` `97.56%`, $p_{\mathrm{holm}}=0.1556$), wide-area highway blackouts dominated by periodic `DoW x ToD` historical means (`Exp 86B`: `4.11`–`4.17 mph`), and fixed-layer abstract LLM hidden-state routing/relay (`Exp 51, 73, 75, 78` where `MLP` and `Procrustes` match or slightly lead), artificial 2D/3D Euclidean coordinates yield no reliable mean accuracy gain over coordinate-free sets, MLPs, or linear maps (serving instead for training-time steric load balancing in `Exp 39` and $3.5\times$ variance stabilization in `Exp 86A`).
   - **Regime II — Three Verified Domains Where Continuous Spatial Coordinates Operate Causally**:
     1. **Boundary A — Continuous Physical Spatial Drift Tracking & Variance Stabilization (`Exp 64, 86A`)**: Tracking multi-week physical sensor coordinate drift in `384 bytes` with 100% frozen weights (`-1.185 mph` vs.\ `0B` frozen, `-0.470 mph` vs.\ `SlowFiLM`, $p_{\mathrm{holm}}\le 0.0308$ vs.\ shuffled) and compressing $4\times 4$ crater inter-seed variance $3.5\times$ (`+69.52 pt` same-checkpoint migration over `HealOFF`).
     2. **Boundary B — Autonomous Continuous-Depth & Wormhole Migration Along an ANN's Intrinsic Layer Axis $z \in [0, L-1]$ (`Exp 79`)**: Differentiable migration across an ANN's authentic sequential depth dimension, reaching `91.2%`–`95.0%` of exhaustive all-layer Oracle accuracy $4.24\times$ faster ($p_{\mathrm{holm}}=0.0357$).
     3. **Boundary C — Distance-Only Morphological White-Box Circuits & Inference-Time Trajectory Steering (`Part XIX GeoNet, Exp 82–85`)**: When content-based attention ($q^\top k$) and per-element weights are removed so 3D proximity *is* the sole coupling graph, geometry drives self-organized 2/3-way task modules (`DDI = 0.724`, `DDI_3 = 0.652`), pure-3D Voronoi confluence bridges (`0.761` selectivity, `0.0%` collateral drop), and inference-time counterfactual trajectory steering (`100.0%` / `88.8%`–`92.0%` function flip vs.\ `20.0%` static, extending static BIMT into live dynamic trajectories).

---

## Reusable Python Toolkit: `tnn-toolkit` (Human & AI-Agent Ready)

To let both human researchers and AI coding agents use the verified Version 8 techniques in a few lines of Python or via CLI without importing research-script internals, this repository includes a standalone, self-contained `src`-layout package at **[`packages/tnn_toolkit/`](packages/tnn_toolkit/README.md)** (import name: `tnn_toolkit`, core dependencies: `torch>=2.1` and `numpy>=1.24` only; optional `[hf]` for HuggingFace and `[dev]` for `pytest`).

### Verified Core Modules (`tnn_toolkit`)

| Module | Key Public APIs | Verified V8 Capability & Honest Scope |
| :--- | :--- | :--- |
| **`tnn_toolkit.sanity`** | `check_input_blind_margin`, `check_zero_intervention_identity`, `check_control_solvability` | Enforces all 3 automatic sanity gates (Gate 1 input-blind / periodic `DoW x ToD` historical mean & unsolved-seed separation, Gate 2 `atol<=1e-5` null-intervention identity, Gate 3 control solvability). |
| **`tnn_toolkit.geonet`** | `GeoNet`, `DynamicGeoNet`, `evaluate_dissociation`, `voronoi_pathway_ablation`, `patch_trajectory`, `interchange_intervention`, `export_3d_html` | Strictly distance-only white-box 3D circuits (zero $q^\top k$, single shared `GRUCell`), supporting `boundary="box"|"sphere"|"periodic"`, solved/all-seed DDI reporting (Moran's $I$ isolated as reference-only), MIB cluster swap, and zero-CDN offline HTML5 Canvas 3D viewers. |
| **`tnn_toolkit.ledger`** | `BFP16LinearLedger`, `measure_naive_fp16_merge_drift` | Block-256 shared-exponent `BFP16-Int16` weight baking with orthogonal nullspace projection, strict headroom checks, zero-hook GEMM speed, and algebraic `0.0000%` arbitrary-order un-bake `SHA-256` rollback (documents ungated out-of-domain PPL tradeoff vs. `ExactDeltaHook`). |
| **`tnn_toolkit.rescue`** | `diagnose_layer_deficits`, `ExactDeltaHook`, `ContinuousDepthProbe` | Model-agnostic PyTorch/HF layer hooks for 4-type deficit diagnosis, donor-free Type-2 self-rescue with clean-calibrated `HGv4DomainGate`, and gradient-based continuous-depth / causal wormhole search along $z \in [0, L-1]$. |
| **`tnn_toolkit.shield`** | `LiquidRepairGuard`, `BFP16MemoryShield` | Zero-parameter clean-calibrated `HGv4` Ridge neighbor imputation + Do-No-Harm gate (enforcing the `Exp 86C` history-shift ordering invariant via assertion; positive margin strictly on `Stealth50`), plus `Block256` `BFP16-TMR+MSB4` SRAM SEU & `MCU-2`/`MCU-4` burst protection (`+3.71%` overhead, 0 NaN/Inf). |

### 3-Step Quickstart (PyPI, CLI Introspection & CPU Demo)

```bash
# Step 1: Install from PyPI (recommended)
pip install tnn-toolkit
# Optional extras: pip install "tnn-toolkit[hf]"  /  pip install "tnn-toolkit[dev]"

# Step 2: Inspect all 5 modules, API signatures & Three-Boundary Law as JSON
python -m tnn_toolkit info --json

# Step 3: Run the minimal CPU quickstart demo (~5s; prints JSON + exports offline 3D HTML)
python packages/tnn_toolkit/examples/01_geonet_whitebox_demo.py
```

Additional demos, GitHub/local install options, and offline test suite:

```bash
# Alternative install directly from this GitHub subdirectory or local clone
pip install "git+https://github.com/hafufu-stack/Translate-Neural-Network.git#subdirectory=packages/tnn_toolkit"
python -m pip install --no-build-isolation --no-deps -e "packages/tnn_toolkit[dev]"

# Additional minimal demos & offline CPU pytest suite (14 tests, ~14s)
python packages/tnn_toolkit/examples/02_reversible_bfp16_ledger_demo.py
python packages/tnn_toolkit/examples/03_type2_self_rescue_and_shield_demo.py
python -m pytest packages/tnn_toolkit/tests
```

See [`AGENTS.md`](AGENTS.md) / [`llms.txt`](llms.txt) for root-level agent guidance, [`packages/tnn_toolkit/README.md`](packages/tnn_toolkit/README.md) for 5-line recipes, and [`packages/tnn_toolkit/AGENTS.md`](packages/tnn_toolkit/AGENTS.md) / [`packages/tnn_toolkit/llms.txt`](packages/tnn_toolkit/llms.txt) for complete package API specifications.

---

## Repository Structure

```text
Translate-Neural-Network/
├── LICENSE
├── README.md
├── AGENTS.md & llms.txt                          # Tier-1 root agent overview, PyPI quickstart & negative constraints
├── packages/
│   └── tnn_toolkit/                              # Standalone pip-installable PyTorch toolkit (v0.8.1 on PyPI)
│       ├── pyproject.toml                        # Core deps: torch>=2.1, numpy; optional [hf], [dev]
│       ├── README.md                             # Human quickstart, 5-line recipes & V8 mapping
│       ├── AGENTS.md & llms.txt                  # Tier-2 package API reference & Three-Boundary decision tree
│       ├── src/tnn_toolkit/                      # py.typed modules: sanity, geonet, ledger, rescue, shield, manifest & CLI
│       ├── examples/                             # 3 immediately runnable minimal CPU demo scripts
│       └── tests/                                # Offline CPU-only pytest suite (14 tests)
├── theory/
│   └── THEORY.md                                 # Foundational SET theoretical framework
├── src/
│   ├── core/                                     # Part I: SET event-driven fluid & wave engine
│   ├── tnn/                                      # Part II: TNN-I (Dual-Class S <-> M 3D GPU architecture)
│   ├── tnn_v2/                                   # Part III: TNN-II (Embodied Continuum + CUDA Graphs)
│   ├── tnn_v3/                                   # Part IV: TNN-III (Polychronous Delay-Coupled + O(k) Active-Set)
│   ├── tnn_v4/                                   # Part V: TNN-IV (Myelinated Delay, 2x2 Lesion Toggles, Exo-Liquid Hybrids)
│   │   ├── benchmarks_v4.py ... harness_v4.py
│   ├── tnn_v5/                                   # Part VI: TNN-V (Spatial Langevin / Soft-Gaussian-Tap Annealing, 4 SR Regimes)
│   │   ├── stochastic_core.py
│   │   ├── benchmarks_v5.py
│   │   ├── factory_v5.py
│   │   ├── train_v5.py
│   │   └── stats_v5.py
│   ├── tnn_v6/                                   # Part VI: TNN-VI (4-Band Delay-Phase Wave, 0D-6D/Free, MAC-Matched Baselines, Predicated Rev9)
│   │   ├── wave_core.py
│   │   ├── isomac_baselines.py
│   │   ├── hybrids_v6.py
│   │   ├── benchmarks_v6.py
│   │   ├── factory_v6.py
│   │   └── metrics_v6.py
│   ├── tnn_v7/                                   # Part VII: TNN-VII & TNN-LLM (Bloch Spinors, Surprise Chaos, Gather Profiling, Micro-LLMs, GPT-2 Sidecars)
│   │   ├── spinor_chaos_core.py
│   │   ├── fast_gather.py
│   │   ├── llm_models.py
│   │   ├── benchmarks_v7.py
│   │   ├── factory_v7.py
│   │   ├── metrics_v7.py
│   │   ├── parallel_runner.py
│   │   └── stats_v7.py
│   ├── tnn_v8/                                   # Part VIII: TNN-VIII (WaveFormer, O(1) PhasorState, TNN-Guard, 3D Spatial-MoE, Non-Oracle MorphoWave-Former)
│   │   ├── waveformer.py
│   │   ├── tnn_guard.py
│   │   ├── spatial_moe.py
│   │   ├── morphowave_former.py
│   │   ├── datasets_v8.py
│   │   ├── parallel_runner_v8.py
│   │   └── stats_v8.py
│   ├── tnn_v9/                                   # Part IX-A: TNN-IX (CausalShortConv + 32x32 Block-Recursive WY Exact-Delta O(1) Memory)
│   │   ├── waveformer_v9.py
│   │   └── benchmarks_v9.py
│   ├── tnn_v10/                                  # Part IX-B: TNN-X (Real Gated DeltaNet Control, NeuOS Entropy Guard, Index-Free 3D Tile Fission, 192B Slow State)
│   │   ├── exp43a_models.py
│   │   ├── exp43b_neuos_guard.py
│   │   ├── exp44_tile_morpho.py
│   │   └── exp45_slow_coord_adapt.py
│   ├── tnn_v11/                                  # Part X: TNN-XI (Universal Plug-In NeuOS Guard v2 vs. Ranger & 4-Zone Local-RF Bullet-Hole Self-Healing)
│   │   ├── neuos_guard_v2.py
│   │   └── bullethole_models.py
│   ├── tnn_v12/                                  # Parts XI–XII: TNN-XII (Morpho-Comprypto, Split-Tally Probes, Narrow-Slit Streaming, HomeoGuard_v3 & 4x4 Sensor Array)
│   │   ├── comprypto_core.py ... spatial_array_controls.py
│   ├── tnn_v13/                                  # Part XIII: TNN-XIII (Do-No-Harm LiquidRepairGuard HGv4, Full BFP16-TMR & Real METR-LA / 3D PhysioNet EEG)
│   │   ├── liquid_repair_guard.py ... prepare_real_spatial_datasets.py
│   ├── tnn_v14/                                  # Part XIV: TNN-XIV (Modular Rev-9 Road-Manifold Hybrids, Zero-Shot Transplantation, GPT-2 BFP16-TMR vs. SECDED & 384B Drift)
│   │   ├── rev9_road_manifold.py ... prepare_v14_datasets.py
│   ├── tnn_v15/                                  # Parts XV–XVI: TNN-XV (BFP16-TMR+MSB4, Lazy Rev-9, Rosetta 3D Cliques, Phase Compiler, Inertial Mitosis & Morton SSD Paging)
│   │   ├── allregime_shield_lazy_rev9.py ... hippocampus_cortex_ssd.py
│   ├── tnn_v16_mosaic/                           # Part XVII: TNN-XVII "Project Mosaic" (8-LLM Deficit Atlas, Type-2 Self-Rescue, Exact-Delta P209 & Liquid Symbiosis)
│   │   ├── llm_pool_offline.py ... liquid_symbiosis_router.py
│   ├── tnn_v17_liquid_growth/                    # Part XVIII: TNN-XVIII "Project Liquid Growth" (10-Stage Nullspace Growth, Latent State Relay, Depth Migration & BFP16 Ledger Baking)
│   │   ├── nullspace_liquid_growth.py ... bfp16_ledger_baking.py
│   ├── tnn_v18_whitebox/                         # Part XIX: TNN-XIX "GeoNet Morphological White-Box Suite" (3-Way GeoNet, Voronoi Bridge DAG & Dynamic 3D Trajectory Patching)
│   │   ├── geonet_extended.py
│   │   └── whitebox_utils.py
│   └── tnn_v19_v8_settlement/                    # Post-Audit Settlement (Exp 86: Bug-Fixed Exp 55B T2b, METR-LA DoW x ToD Historical Audit & HGv3/v4 Forensic Proof)
│       └── settlement_core.py
├── experiments/                                  # All 86 reproducible experiment scripts + validation/audit runners
│   ├── exp01_basic_dynamics.py ... exp06_liquid_intelligence.py
│   ├── phase1_sanity.py ... phase6_visualize_3d.py
│   ├── exp13_v2_8k_revenge.py ... exp16_cudagraph_and_3d_body.py
│   ├── exp17_v3_gru_stream_challenge.py ... exp20_v3_cudagraph_and_4d_wave.py
│   ├── pretest_tnn_v4.py ... exp24_statistical_audit_and_synthesis.py
│   ├── revise_v4_bracketing_and_2x2.py
│   ├── pretest_v5_v6.py                          # Part VI: TNN-V & TNN-VI 10-seed benchmark suite (Exp 25–30)
│   ├── exp25_spatial_langevin_annealing.py ... exp30_v5_v6_statistical_audit.py
│   ├── pretest_v7_llm.py                         # Part VII: TNN-VII & TNN-LLM benchmark suite (Exp 31–36)
│   ├── exp31_squbit_spinor_interference.py ... exp36_v7_llm_statistical_audit.py
│   ├── prepare_v5_datasets.py                    # Part VIII–X: Offline dataset downloader & SHA-256 cache verifier (WikiText-2, UCI-HAR, ECG5000)
│   ├── exp37_waveformer_interference.py ... exp41_v8_statistical_audit.py
│   ├── exp42_waveformer_bimodality_cure.py ... exp46_v10_synthesis_audit.py
│   ├── exp47_universal_neuos_guard.py ... exp49_v11_part10_audit.py
│   ├── exp50_o1_comprypto_firewall.py ... exp56_v12_master_audit.py
│   ├── exp57_liquid_repair_guard_bfp16_seu.py ... exp60_v13_master_audit.py
│   ├── exp61_rev9_road_manifold_kriging.py ... exp65_v14_master_audit.py
│   ├── exp66_gpt2_allregime_shield_and_lazy_rev9.py ... exp72_v15_master_audit.py
│   ├── exp73_mosaic_3d_cognitive_deficit_atlas.py ... exp76_v16_mosaic_master_audit.py
│   ├── exp77_continual_10stage_liquid_growth.py ... exp81_v17_liquid_growth_master_audit.py
│   ├── exp82_geonet_fresh_seed_replication.py ... exp85_v18_whitebox_audit.py
│   └── exp86_v7_audit_settlement_reruns.py
├── scripts/
│   ├── audit_v7_manuscript.py                    # Automated PyMuPDF layout, lexical & JSON numerical integrity verifier for Version 7
│   ├── audit_v8_manuscript.py                    # Automated PyMuPDF layout, lexical, retraction & JSON numerical integrity verifier for Version 8
│   └── replot_fig78_v8_title.py                  # Lightweight JSON-only Figure 78 title synchronizer for Version 8
├── figures/                                      # All 86 multi-panel figures (exp01–exp86) + offline zero-CDN 3D GeoNet HTML viewers (exp82–exp84)
├── results/                                      # Quantitative JSON logs across all 86 TNN experiments (incl. v4–v19 multi-seed master audits)
└── data/                                         # Quantitative text summaries for SET Exp 01–06 (and local offline dataset caches built by prepare_* scripts)
```

---

## Quick Start & Reproduction

### Requirements

- Python 3.10+
- `numpy`, `scipy`, `matplotlib`, `scikit-learn`, `adjustText`
- `torch` (PyTorch 2.x with CUDA recommended for Parts II–X TNN experiments)
- `transformers`, `datasets` (for `Exp 35` local GPT-2 cache and one-time `prepare_v5_datasets.py` download of `WikiText-2` / `UCI-HAR` / `ECG5000` prior to offline `--assert-offline` execution in `Exp 37–49`)

```bash
pip install numpy scipy matplotlib scikit-learn adjustText torch transformers datasets
```

### Running Experiments

Run all scripts from the repository root:

```bash
# Part I: Spatiotemporal Elements (SET, CPU)
python experiments/exp01_basic_dynamics.py
python experiments/exp02_capacity_ablation.py
python experiments/exp03_morphological_computing.py
python experiments/exp04_associative_memory.py
python experiments/exp05_polymorphic_logic.py
python experiments/exp06_liquid_intelligence.py

# Part II: TNN-I (Phases 1–6, CUDA GPU recommended)
python experiments/phase1_sanity.py
python experiments/phase2_capacity_sweep.py
python experiments/phase3_partial_efficiency.py
python experiments/phase4_ablation.py
python experiments/phase5_compression_lesion.py
python experiments/phase6_visualize_3d.py

# Part III: TNN-II (Embodied Continuum & CUDA Graphs)
python experiments/exp13_v2_8k_revenge.py
python experiments/exp14_reflex_stream.py
python experiments/exp15_inference_freeze_causality.py
python experiments/exp16_cudagraph_and_3d_body.py

# Part IV: TNN-III (Polychronous Delay-Coupled, 5 seeds)
python experiments/exp17_v3_gru_stream_challenge.py
python experiments/exp18_polychronous_tempo_stream.py
python experiments/exp19_v3_causal_ablation.py
python experiments/exp20_v3_cudagraph_and_4d_wave.py

# Part V: TNN-IV & Exo-Liquid Hybrids (10 seeds, 5-point LR grid, 2x2 lesion factorial)
python experiments/pretest_tnn_v4.py
python experiments/exp21_geometry_delay_disentangle.py --run --plot
python experiments/exp22_tuned_baselines_and_capacity.py --run --plot
python experiments/exp23_exo_liquid_hybrids.py --run --plot
python experiments/revise_v4_bracketing_and_2x2.py
python experiments/exp24_statistical_audit_and_synthesis.py

# Part VI: TNN-V & TNN-VI (3 inner validation + 10 test seeds, 92 configurations)
python experiments/pretest_v5_v6.py
python experiments/exp25_spatial_langevin_annealing.py --run --plot
python experiments/exp26_stochastic_resonance.py --run --plot
python experiments/exp27_delay_phase_wave_interference.py --run --plot
python experiments/exp28_spatial_dimensionality_sweep.py --run --plot
python experiments/exp29_isomac_3scale_showdown.py --run --plot
python experiments/exp30_v5_v6_statistical_audit.py

# Part VII: TNN-VII & TNN-LLM (10 seeds on Exp 31–33B; compute-bounded 5 seeds on Exp 34–35)
python experiments/pretest_v7_llm.py
python experiments/exp31_squbit_spinor_interference.py --run --plot
python experiments/exp32_snn_genesis_chaos_phase.py --run --plot
python experiments/exp33_fast_kernel_and_long_horizon.py --run --plot
python experiments/exp34_autoregressive_micro_llm.py --run --plot
python experiments/exp35_pretrained_gpt2_liquid_sidecar.py --run --plot
python experiments/exp36_v7_llm_statistical_audit.py

# Part VIII: TNN-VIII (Real WikiText-2, UCI-HAR & ECG5000; offline-verified --assert-offline suite)
python experiments/prepare_v5_datasets.py
python experiments/exp37_waveformer_interference.py --run --plot --assert-offline
python experiments/exp38_tnn_guard_sensor_faults.py --run --plot --assert-offline
python experiments/exp39_spatial_moe_self_healing.py --run --plot --assert-offline
python experiments/exp40_morphowave_former.py --run --plot --assert-offline
python experiments/exp41_v8_statistical_audit.py --assert-offline

# Part IX: TNN-IX & TNN-X (Exact-Delta O(1), Real Gated DeltaNet Control, Non-Zero Faults, 3D Tile Fission, 192B Slow State)
python experiments/exp42_waveformer_bimodality_cure.py --run --plot --assert-offline
python experiments/exp43_verification_controls.py --run --plot --assert-offline
python experiments/exp44_tile_fission_fusion_neuos.py --run --plot --assert-offline
python experiments/exp45_slow_coordinate_adaptation.py --run --plot --assert-offline
python experiments/exp46_v10_synthesis_audit.py --assert-offline

# Part X: TNN-XI (Universal Plug-In NeuOS Guard v2 vs. Ranger & T-1000 Bullet-Hole Spatial Test)
python experiments/exp47_universal_neuos_guard.py --run --plot --assert-offline
python experiments/exp48_t1000_bullethole_fission.py --run --plot --assert-offline
python experiments/exp49_v11_part10_audit.py --assert-offline

# Parts XI–XII: TNN-XII (Morpho-Comprypto Security Suite & V6 Peer-Review Settlement Controls)
python experiments/exp50_o1_comprypto_firewall.py --run --plot --assert-offline
python experiments/exp51_detachable_stealth_probe.py --run --plot --assert-offline
python experiments/exp52_slit_streaming_quarantine.py --run --plot --assert-offline
python experiments/exp53_rope_shortconv_dilution_controls.py --run --plot --assert-offline
python experiments/exp54_homeoguard_v3_unseen_seu_hardening.py --run --plot --assert-offline
python experiments/exp55_fair_rebalance_16zone_shuffled_slow.py --run --plot --assert-offline
python experiments/exp56_v12_master_audit.py --assert-offline

# Part XIII: TNN-XIII (LiquidRepairGuard HGv4, Full BFP16-TMR & Real METR-LA / 3D PhysioNet EEG)
python src/tnn_v13/prepare_real_spatial_datasets.py
python experiments/exp57_liquid_repair_guard_bfp16_seu.py --run --plot --assert-offline
python experiments/exp58_real_metrla_liquid_sensor_net.py --run --plot --assert-offline
python experiments/exp59_real_3deeg_spoofed_crater_fusion.py --run --plot --assert-offline
python experiments/exp60_v13_master_audit.py --assert-offline

# Part XIV: TNN-XIV (Modular Rev-9, Cross-Body Transplantation, GPT-2 BFP16-TMR vs. SECDED & 384B Drift)
python src/tnn_v14/prepare_v14_datasets.py
python experiments/exp61_rev9_road_manifold_kriging.py --run --plot --assert-offline
python experiments/exp62_zeroshot_crossbody_transplantation.py --run --plot --assert-offline
python experiments/exp63_gpt2_124m_bfp16_tmr_vs_ecc.py --run --plot --assert-offline
python experiments/exp64_metrla_frozen_coord_online_drift.py --run --plot --assert-offline
python experiments/exp65_v14_master_audit.py --assert-offline

# Parts XV–XVI: TNN-XV (BFP16-TMR+MSB4, Lazy Rev-9, Rosetta 3D Cliques, Phase Compiler, Mitosis & Morton SSD Paging)
python experiments/exp66_gpt2_allregime_shield_and_lazy_rev9.py --run --plot --assert-offline
python experiments/exp67_rosetta_3d_atlas_11d_cliques.py --run --plot --assert-offline
python experiments/exp68_aletheia_3d_causal_surgery.py --run --plot --assert-offline
python experiments/exp69_phase_compiler_and_thought_transfer.py --run --plot --assert-offline
python experiments/exp70_softbody_inertial_asymmetry_fission.py --run --plot --assert-offline
python experiments/exp71_hippocampus_vram_cortex_ssd_paging.py --run --plot --assert-offline
python experiments/exp72_v15_master_audit.py --assert-offline

# Part XVII: TNN-XVII "Project Mosaic" (Heterogeneous 8-LLM Self-Rescue, Exact-Delta P209 & Liquid Symbiosis)
python experiments/exp73_mosaic_3d_cognitive_deficit_atlas.py --run --plot --assert-offline
python experiments/exp74_exact_delta_subspace_transplant_and_self_rescue.py --run --plot --assert-offline
python experiments/exp75_mosaic_liquid_symbiosis_routing.py --run --plot --assert-offline
python experiments/exp76_v16_mosaic_master_audit.py --assert-offline

# Part XVIII: TNN-XVIII "Project Liquid Growth" (10-Stage Nullspace Growth, Latent State Relay, Depth Migration & BFP16 Baking)
python experiments/exp77_continual_10stage_liquid_growth.py --run --plot --assert-offline
python experiments/exp78_fictional_world_knowledge_transfer.py --run --plot --assert-offline
python experiments/exp79_continuous_depth_layer_migration.py --run --plot --assert-offline
python experiments/exp80_reversible_bfp16_weight_baking.py --run --plot --assert-offline
python experiments/exp81_v17_liquid_growth_master_audit.py --assert-offline

# Part XIX: TNN-XIX "GeoNet Morphological White-Box Suite" (Distance-Only 3D Coupling, Bridge DAG & Trajectory Patching; 3 Sanity Gates)
# Note: exp82 loads external reference sonnet_geonet/geonet_whitebox.py if placed locally; exp83–exp86 run standalone.
python experiments/exp82_geonet_fresh_seed_replication.py --run --plot --assert-offline
python experiments/exp83_triple_dissociation_and_bridge_circuit.py --run --plot --assert-offline
python experiments/exp84_dynamic_inference_morphing_whitebox.py --run --plot --assert-offline
python experiments/exp85_v18_whitebox_audit.py --assert-offline

# Post-Audit Settlement Suite (Version 8: Exp 55B T2b Bug Fix, METR-LA DoW x ToD Historical Audit & HGv3/v4 Forensic Proof)
python experiments/exp86_v7_audit_settlement_reruns.py --run --plot --assert-offline
```

---

## Citation

If you build upon this code or monograph, please cite the Concept DOI (always resolves to the latest version):

```bibtex
@misc{funasaki2026tnn,
  author       = {Funasaki, Hiroto},
  title        = {Spatiotemporal Elements (SET) and Translate Neural Networks (TNN): Liquid-Metal Morphological Computing from Physical Particle Dynamics to Differentiable 3D Neural Architectures},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25128516},
  url          = {https://doi.org/10.5281/zenodo.25128516}
}
```

---

## Acknowledgments

This research was conducted entirely independently, without institutional affiliation or corporate funding. The author is actively seeking community sponsorship at https://github.com/sponsors/hafufu-stack.

**AI Collaboration Statement:** This research was conducted as a collaborative effort between the human author and AI research assistants. All experimental decisions, research direction, and final interpretation were made by the human author.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
