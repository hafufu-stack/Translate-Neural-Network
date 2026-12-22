# Translate Neural Network (TNN) & Spatiotemporal Elements (SET)

**Liquid-Metal Morphological Computing from Physical Particle Dynamics to Differentiable 3D Neural Architectures**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25128516.svg)](https://doi.org/10.5281/zenodo.25128516)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0004--2517--0177-A6CE39.svg)](https://orcid.org/0009-0004-2517-0177)
[![Sponsor](https://img.shields.io/badge/GitHub-Sponsors-ea4aaa.svg)](https://github.com/sponsors/hafufu-stack)

- **Paper (Zenodo, latest version / Concept DOI):** [https://doi.org/10.5281/zenodo.25128516](https://doi.org/10.5281/zenodo.25128516) (`Translate_Neural_Network_v5.pdf`, Version 5 — Parts I–VIII, 41 experiments)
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
- Separating **nearly stationary elements** (maintaining long-term memory and issuing top-down structural directives) from **rapidly moving elements** (handling short-term context and feeding surprising errors back to the core), as well as combining **fast ANN "endoskeletons" with adaptive TNN "liquid-metal" layers/sidecars** (T-X / Rev-9 style hybrids), directly motivated the experimental arc from **TNN-I** through **TNN-VIII** in this repository.

（日本語概要：人間の脳のように固定的な配線規模で勝負するのではなく、コンピュータ上ならではの自由度として「素子自体が空間を移動・変形して回路を組み替える液体金属型ニューラルネットワーク（TNN）」を着想した背景、長期記憶を担う安定素子群と短期適応を担う可動素子群の双方向相互作用、そして「ANNの骨格＋TNNの液体金属層」を組み合わせるハイブリッド構想について紹介しています。）

---

## Overview

Conventional digital architectures separate passive memory from fixed arithmetic logic units, while standard artificial neural networks (ANNs) freeze learned computation inside static weight matrices whose nodes remain spatially immobile during inference.

This repository introduces and systematically evaluates two tightly coupled liquid-metal-inspired computing frameworks across **41 reproducible experiments** (spanning event-driven physical particle-fluid simulations and eight generations of differentiable PyTorch CUDA architectures):

1. **Part I — Spatiotemporal Elements (SET, Experiments 01–06, `src/core/`)**: An event-driven physical particle-wave substrate where identical elements store and compute via internal state, Euclidean signal arrival timing, non-commutative routing permutations, opposing-wave polarization shunting, and cohesive fluid hydrodynamics.
2. **Part II — TNN-I: Dual-Class $S \leftrightarrow M$ Architecture (Experiments 07–12 / Phases 1–6, `src/tnn/`)**: A differentiable 3D PyTorch GPU architecture where elements translate across virtual 3D space $[-L, L]^3$, morph across five anisotropic 1/4/8-cell templates via Straight-Through Estimators (STE), coordinate a Stable Backbone ($S$) and Mobile Morphers ($M$) via top-down commands ($S \rightarrow M$) and homeostatic surprise-gated backflow ($M \Rightarrow S$), and execute exact $O(kN)$ indexed partial adjacency updates.
3. **Part III — TNN-II: Embodied Continuum Architecture (Experiments 13–16, `src/tnn_v2/`)**: Replaces the hard $S$/$M$ split with a single shared cell whose elements differentiate purely via a learned continuous inertia spectrum $m_i \in (0, 1)$, paired with rank-$r$ mass-asymmetric coupling, multi-timescale reflex microsteps, same-checkpoint inference-time freeze causality tests, and bit-exact `torch.cuda.CUDAGraph` replay.
4. **Part IV — TNN-III: Polychronous Delay-Coupled Architecture (Experiments 17–20, `src/tnn_v3/`)**: Unifies differentiable 3D distance-dependent conduction delays via a fixed-shape zero-parameter ring buffer ($\delta_{ij}(t) = d_{ij}(t)/c_j(t)$), dual-trace SNN coincidence and skew-symmetric arrival-order resonance, concentric radial shells, and true $O(k)$ active-set execution across 5-seed benchmarks with paired Student-$t$ tests.
5. **Part V — TNN-IV & Exo-Liquid Hybrids (Experiments 21–24, `src/tnn_v4/`, 10 Seeds)**: Evaluates myelinated amplitude–delay decoupling (separating distance-independent receptor affinity from 3D conduction delays), compute-aware and weight-shared iterative baselines (`ResMLP`, `Static-GRU`, `Looped-GRU`, `Looped-Transformer`), and 70/30 `GRU + TNN-IV` hybrids (`Hybrid_TX_Always`, `Hybrid_Rev9_Surprise`) vs.\ `Dual_Gated_GRU_Control` and dropout-trained GRU across 10 seeds with 5-point learning-rate bracketing (`{3e-4, 1e-3, 3e-3, 1e-2, 3e-2}`), Holm–Bonferroni and Wilcoxon testing, TOST equivalence bounds ($\pm 1.0$ pt), and an exact same-checkpoint $2\times 2$ lesion decomposition separating dead-sender affinity masking from post-lesion runtime 3D motion.
6. **Part VI — TNN-V & TNN-VI: Spatial Annealing, Quantized Stochastic Resonance, Delay-Phase Wave Interference, Dimensionality, and MAC-Matched Showdown (Experiments 25–30, `src/tnn_v5/` & `src/tnn_v6/`, 10 Seeds across 92 Configurations)**: Evaluates cosine spatial Langevin vs.\ analytic soft-Gaussian multi-tap delay annealing, 9-level inference-time stochastic resonance across 4 regimes (`SR1`–`SR4`), 4-band delay-phase wave interference ($\cos(\omega_b\delta_{ij}+\theta_{i,b}-\theta_{j,b})$), spatial embedding dimensionality ($D \in \{0\text{D}, 1\text{D}, 2\text{D}, 3\text{D}, 6\text{D}, \text{Free-}N{\times}N\}$), and 3-scale (`8K`, `24K`, `64K`) parameter- and MAC-matched comparisons against `MultiTap_Delay_GRU`, `IsoMAC_Dilated_TCN`, `IsoMAC_Causal_Transformer`, and lesion-invariant predicated `Hybrid_Rev9_VI_Predicated` (3 inner validation seeds `VAL_SEEDS = [101, 202, 303]` + 10 held-out test seeds, 60 epochs, parameter deviation $\le 0.325\%$, Pitman–Morgan paired variance tests, and $42/42$ bit-exact CUDA Graphs).
7. **Part VII — TNN-VII & TNN-LLM: Quantum-Inspired Bloch-Spinor Delay Interference, Surprise-Gated Chaotic Phase Transitions, Slot-Factorized Gather Profiling, Digit-Derived Long-Horizon Streams, and Constant-Memory / Sidecar Language Models (Experiments 31–36, `src/tnn_v7/`, 68 Trained Configurations)**: Evaluates classical-GPU quantum-inspired complex Bloch spinors with Born-rule quadratic gating and contextual $\mathrm{SU}(2)$ Pauli rotations (`Exp 31`), SNN-Genesis homeostatic surprise-gated crystal $\leftrightarrow$ coupled-chaos transitions (`Exp 32`), pure-PyTorch slot-factorized 2-tap gather profiling (`Exp 33A`) and `load_digits`-derived long-horizon ($T=128\text{--}196$) 4-bit chaos-dithered streams (`Exp 33B`, 3 validation + 10 test seeds, 60 epochs), 64K scratch autoregressive micro-LLMs + zero-training 256K Idle-GPU $O(1)$ state-memory scaling (`Exp 34`, compute-bounded 5 seeds), frozen Window-32 GPT-2 (124M) paired with 64K LoRA and fault-tolerant auxiliary state sidecars (`Exp 35`, compute-bounded 5 seeds), and a consolidated 20-hypothesis statistical/variance/Pareto audit (`Exp 36`, parameter deviation $\le 0.800\%$, $55$ deterministic CUDA Graphs at `0.0` diff, separated single-process Idle-GPU timing).
8. **Part VIII — TNN-VIII: Practical Morpho-Wave Transformers, Real-Sensor Hardware Fault Tolerance, and Aux-Loss-Free 3D Spatial MoE (Experiments 37–41, `src/tnn_v8/`, 40 Trained Configurations)**: Eliminates sequential delay-ring bottlenecks via time-parallel 4-band 3D delay-phase interference attention (`WaveFormer`, `WF3`) and constant-$O(1)$-memory (`45.375 KB`) chunked delta-rule anti-phase phasor states (`WF4`) across online MQAR-Overwrite, $8\times$ ($T=128\to 1024$) Noisy NIAH length extrapolation, and real `WikiText-2` English prose (`Exp 37`, 128K, $n=8$); benchmarks zero-dropout self-healing `TNN-Guard` (`TG4`) and deterministic 4-bit chaos dithering (`TG5`) on real smartphone 9-axis inertial streams (`UCI-HAR`) and clinical electrocardiogram waveforms (`ECG5000`) across four strictly uniform hardware fault modes (`Exp 38`, 24K, $n=10$); evaluates auxiliary-loss-free 3D steric-repulsion Mixture-of-Experts (`SM5`) with same-checkpoint `HealON` vs.\ `HealOFF` causal isolation (`Exp 39`, 144K, $n=8$); tests the non-oracle intrinsic-health-gated `MorphoWave-Former` (`MW4`) across graded compound hardware fault curves and SRAM SEU bit-flip sweeps (`Exp 40`, 160K, $n=5$); and conducts a 40-configuration integrity, Pitman–Morgan variance, and 20-hypothesis Holm/TOST/Pareto audit (`Exp 41`, parameter deviation $\le 0.767\%$, $14{,}052$ finite floats, $23/23$ bit-exact CUDA Graphs).

> **Package Naming Note:** Directory/model suffixes `_v1` (`src/tnn/`), `_v2` (`src/tnn_v2/`), `_v3` (`src/tnn_v3/`), `_v4` (`src/tnn_v4/`), `_v5` (`src/tnn_v5/`), `_v6` (`src/tnn_v6/`), `_v7` (`src/tnn_v7/`), and `_v8` (`src/tnn_v8/`) correspond to architectural generations **TNN-I** through **TNN-VIII** in the Version 5 monograph.

---

## Key Empirical Highlights (and Transparent Boundary Conditions)

| Part / Architecture | Experiments | Key Findings | Documented Limits / Tradeoffs |
| :--- | :---: | :--- | :--- |
| **Part I: SET** (`src/core/`) | Exp 01–06 | Controlled 3-mechanism synergy ($6.01$ bits at $M=120$ on 5 identical wires); degree-matched $8.14\times$ joint (shape $\times$ stimulus) state expansion; masked-node recall $r=0.935$ vs.\ $0.116$ untrained; zero-fitting $100\%$ OR/AND/XOR & $98.8\%$ single-cycle half adder; autonomous memory recovery after complete physical bisection ($153 \to 0 \to 146$ cross-links) & $83.3\%$ recall after squeezing through a $1.1$-unit slit. | Event-driven CPU particle simulation; not end-to-end differentiable. Exp 03 uses morphology as an external context label (fixed-label lookup is bounded in Part V Exp 22A). |
| **Part II: TNN-I** (`src/tnn/`) | Exp 07–12 (`phase1`–`phase6`) | Exact $0.00$ numerical discrepancy for $O(kN)$ indexed partial updates; $7.08\times$--$18.40\times$ parameter compression on bilinear routing over default-LR 128K Static-GRU / Static-MLP ($87.39\%$ vs.\ $74.06\%$); $58.5\%$--$87.4\%$ geometry MAC savings & $3.19\times$ CUDA speedup at $N=512$; $2.75\times$--$3.32\times$ higher accuracy than unregularized Static-MLP under $30\%$--$50\%$ zero-retraining destruction; $5.0\times$ surprise burst on rule shift; $85.2\%$ Teacher function retention under $16\times$ distillation. | Unfactorized $S \leftrightarrow M$ layers take $\sim 29\%$ of an 8K budget; uncompiled eager GPU launch latency is $38$--$49$ ms at $N=32$; exploratory 3-seed compression & un-decomposed lesion gains are bounded in Part V. |
| **Part III: TNN-II** (`src/tnn_v2/`) | Exp 13–16 | Shared-cell continuum cuts 8K control share to $4.66\%$ and lifts 8.2K routing accuracy to $84.98\% \pm 1.26\%$ ($+6.8$ pts over TNN-I at 32K); bit-exact (`0.0` diff) CUDA Graph replay cuts $N=32$ latency $13.4\times$ ($38.3 \to 2.86$ ms); same-checkpoint inference freeze costs $-14.9$ routing points ($3/3$ seeds). | Does not surpass TNN-I homogeneous at 8K ($85.40\%$); coupled stream reaches $72.81\%$ vs.\ Static-GRU $74.67\%$ at $\sim 60\times$ MACs; at 15K, trained-static coordinates match ON and score higher under random element loss. |
| **Part IV: TNN-III** (`src/tnn_v3/`, 5 seeds) | Exp 17–20 | 8.0K `TNN-III (K=1)` reaches statistical parity with Static-GRU on rule-shift streams ($75.16\%$ vs.\ $75.61\%$, $p=0.717$) and leads GRU on the shift shock ($70.25\%$ vs.\ $68.96\%$, $4/5$ seeds) at $4.16\times$ fewer MACs than TNN-II; `K=4` shields the cerebral core during reflex steps and cuts MACs $2.25\times$; same-checkpoint `Freeze-Motion` ($p=0.0104$, $5/5$) and `Scramble-Delay` ($p=0.0023$, $5/5$) confirm runtime spatial-timing reliance; reverses intact variable-tempo deficit under $30\%$--$50\%$ destruction ($+3.4$ to $+7.0$ pts over GRU); bit-exact CUDA Graph replay ($12.9\times$ stream speedup). | **Distance–Amplitude / Distance–Delay Coupling Paradox** limits intact long-lag ($\Delta T=7$) binding ($40.15\%$ vs.\ GRU $51.23\%$, $p=0.0092$); unfused PyTorch 2-tap `gather` becomes HBM-bandwidth-bound at $N \ge 128$. |
| **Part V: TNN-IV & Hybrids** (`src/tnn_v4/`, 10 seeds, 5-point LR) | Exp 21–24 | Myelinated affinity–delay decoupling raises handwritten-digit scanline accuracy by $+14.83$ to $+22.00$ pt over distance-coupled delays ($p_{\mathrm{holm}} \le 0.0002$, $10/10$ seeds). On composite switching streams at 8.0K and 24.0K, always-coupled `Hybrid_TX_Always` exceeds parameter-matched `Pure_Static_GRU` and `Dual_Gated_GRU_Control` by $+7.85$ to $+16.18$ pt ($p_{\mathrm{holm}} \le 0.0037$, $9/10$--$10/10$ seeds) and cuts standalone TNN seed SD $3\times$. Exact same-checkpoint $2\times 2$ lesion decomposition isolates dead-sender softmax masking (non-significant across all 15 tests, $\le 1.71$ pt, $p_{\mathrm{holm}} \ge 0.24$) from post-lesion runtime 3D coordinate/volume motion, which drives $+5.11$ to $+10.63$ pt of survival gain ($p_{\mathrm{holm}} \le 0.0413$, $9/10$--$10/10$ seeds). | No statistically significant intact gain was detected for runtime 3D motion over static or frozen random 3D coordinates when step sizes are tuned (aligning with Landsmeer et al., 2025). Dense `ResMLP` leads fixed-label lookup ($93.42\%$ vs.\ $52.17\%$) and tuned `Static-GRU` leads intact digit streams ($91.88\%$ stretched, $0.166$ ms Graph). `Hybrid_TX_Always` pays $2.68\times$--$3.33\times$ higher MACs ($327.7\text{K}$ vs.\ $122.1\text{K}$ at 8K) and $14.4\times$ higher CUDA Graph latency ($4.63$ vs.\ $0.32$ ms) than monolithic GRU; `Hybrid_Rev9_Surprise` breaks CUDA Graphs ($118.4$ ms eager) and under-fires under unit loss. |
| **Part VI: TNN-V & TNN-VI** (`src/tnn_v5/`, `src/tnn_v6/`, 3 val + 10 test seeds, 92 configs) | Exp 25–30 | Soft-Gaussian multi-tap annealing (`N6`) cuts Task T1 seed SD $4.5\times$ ($1.70$ vs.\ $7.72$, Pitman–Morgan $p_{\mathrm{PM}}=0.0001$). Inference-time stochastic resonance holds strictly under 4-bit quantized delays (`SR3`: $+1.36$ pt at 8K, $p_{\mathrm{holm}}=0.0085$; $+0.75$ pt at 24K, $p_{\mathrm{holm}}=0.0105$, $10/10$ seeds) by halving delay quantization MAE. Static 4-band delay-phase wave interference (`W4`, $+4+4N$ params) leads 5 of 6 wave settings (tying `W3` on 8K parity) and exceeds non-negative routing across all 6 ($+0.91$ to $+12.80$ pt at 24K, $p_{\mathrm{holm}} \le 0.0206$; stale echo $1.86\%$ vs.\ `W3` $16.07\%$). Across $D \in \{0\text{D}..6\text{D}, \text{Free}\}$, 3D records the highest numerical 24K L30/L50 survival ($77.23\%$/$70.61\%$), significantly exceeding 1D/2D/6D/`Free-NxN` ($p_{\mathrm{holm}} \le 0.0039$) and separating 2D/3D/6D lateral bypass ($+6.21$ to $+13.92$ pt) from 1D steric jamming ($+1.51$ to $+1.77$ pt). Across 8K–64K where `M3`/`M4` match hybrid `M7` ($1.0\times$ MACs), standalone `M5_Pure_TNN_VI` ($5.06\times$--$6.05\times$ `M7` MACs) reaches $76.42\%$/$68.74\%$ on 64K L30/L50 ($+6.58$ to $+13.12$ pt from 3D motion), $1.0\times$-MAC `M7` also significantly exceeds `M4` on 64K L30 ($+4.21$ pt, $p_{\mathrm{holm}}=0.0290$), and predicated `M8_Rev9_VI` restores post-lesion waking (`~0.31 -> 0.70–0.81`) inside bit-exact CUDA Graphs ($42.9\%$--$51.2\%$ active intact MAC savings). | Spatial Langevin coordinate noise (`N4`, `N5`) yields no Holm-significant mean accuracy gain ($p_{\mathrm{holm}} \ge 0.1803$), and `SR1`/`SR2`/`SR4` show TOST-verified null SR ($p_{\mathrm{TOST}} \le 0.0005$). On 24K streams, `0D` fixed taps match `3D` intact ($83.76\%$ vs.\ $83.25\%$), and `3D`'s $+4.87$/$+3.75$ pt L30/L50 margin over `0D` yields $p_{\mathrm{holm}}=0.0752$/$0.0738$ (no statistically significant difference detected). Under matched MACs (`1.0x M7`), `M4_IsoMAC_Causal_Transformer` leads intact streams across all scales ($97.71\%$ at 64K, $0.680$ ms vs.\ `M7` $84.03\%$, $8.363$ ms), and non-spatial `M2_MultiTap_Delay_GRU` ($86.76\%$, $0.733$ ms) matches `M7` intact at $\sim 0.28\times$ MACs. Static-shape predication in `M8` still executes dense GPU kernels ($10.267$ ms at 64K) and trades $-4.69$ to $-6.84$ pt intact accuracy vs.\ `M7`. |
| **Part VII: TNN-VII & TNN-LLM** (`src/tnn_v7/`, 10 seeds on Exp 31–33B; 5 seeds on Exp 34–35; 68 configs) | Exp 31–36 | Contextual $\mathrm{SU}(2)$ Pauli spinor rotations (`Q5`) lead 8K multi-lag XOR parity ($69.61\%$, $+5.72$/$+7.31$ pt vs.\ `Q2`/`Q4`, $p_{\mathrm{holm}} \le 0.0464$). Homeostatic surprise-gated chaos (`G5`) wakes selectively at shocks ($g_{\mathrm{liq}}\approx 0.20$, $p_{\mathrm{holm}} \le 0.0012$, zero-RNG $\mathrm{ACF}(1)\approx 0.70$). On `load_digits`-derived long-horizon streams ($T=196$ occluded scanlines `R-A`, $T=128$ Radon/STFT trajectories `R-B`), `R3_TNN_VII` significantly exceeds MAC-comparable `R1_IsoTF` under 30% destruction ($+31.73$/$+47.86$ pt, $p_{\mathrm{holm}} \le 0.0029$). Zero-training 256K Idle-GPU profiling verifies $O(1)$ state memory (`LM5`/`LM6`: $442.20$/$96.69$ KB vs.\ $O(T)$ Full-KV `LM3`: $160 \to 1280$ KB); at 64K `LM-A` ($n=5$), `LM6_ExoCortex` prevents `LM3`'s $T=512$ extrapolation collapse ($3.137$ vs.\ $4.207$ BPB, $p_{\mathrm{holm}}<0.0001$) and exceeds windowed `LM4` on L30 ($5.717$ vs.\ $7.884$ BPB, $p_{\mathrm{holm}}=0.0251$), while `LM5` leads L30 BPB ($3.388$). On frozen $W=32$ GPT-2 (124M, $n=5$), 64K fault-tolerant auxiliary state sidecar `P5` suppresses mid-stream L30/L50 lesion PPL collapse (`L50 PPL 1.87` vs.\ `4.48`–`12.79`, $p_{\mathrm{holm}} \le 0.0193$) and compresses L50 lesion PPL SD $11\times$--$24\times$ vs.\ `P3`/`P4`. Exp 36 20-hypothesis scorecard: `10 TNN-VII` (2 sanity checks `H07`/`H17`, 2 vs.\ Full-KV `LM3` `H12`/`H13`, 6 direct wins over trained baselines `H01`/`H02`/`H09`/`H10`/`H16`/`H20`), `4 competitor`, `6 no sig. diff.` | Born quadratic gating degrades classical CHSH contextual binding (`Q4` vs.\ `Q2`: $-8.89$ to $-20.45$ pt, $p_{\mathrm{holm}} \le 0.0126$), and `G5` chaos yields no significant task accuracy gain ($p_{\mathrm{holm}} \ge 0.25$). Without custom CUDA/Triton kernel compilation on Windows, pure-PyTorch `SlotFactorizedSpinorGather` (`Exp 33A`) increases peak VRAM ($19.5\%$--$183.1\%$). On `Exp 33B`, `R1`/`R2` lead intact accuracy with $20\times$--$98\times$ lower SD, and on L30 vs.\ lower-MAC `R2`, `R3` ties on `R-A` ($53.26\%$ vs.\ $53.24\%$) and leads $9/10$ seeds on `R-B` ($86.79\%$ vs.\ $71.98\%$, med.\ $95.10\%$ vs.\ $73.33\%$) with $p_{\mathrm{holm}}=0.3181$ (1-seed outlier variance). In `Exp 34`, `LM1`/`LM2`/`LM4` also satisfy $O(1)$ at smaller footprints ($1.13$--$40.00$ KB), `LM1_GRU` leads intact BPB ($2.890$), `LM6` matches `LM4` intact (`H14` null), and 64K `LM-B` stays near chance ($2.96\%$--$3.37\%$). In `Exp 35`, `P2`–`P5`'s low PPL ($1.29$--$1.45$) reflects in-domain shared-filler synthetic-narrative adaptation (not open-domain corpus PPL), OOW fact recall remains near chance across all methods ($5.68\%$--$6.51\%$, $p_{\mathrm{holm}}=0.8557$), and `P3`/`P4` achieve lower intact PPL ($1.29$/$1.30$ vs.\ $1.45$) at faster decode ($8.75$--$10.41$ vs.\ $42.09$ ms/tok). |
| **Part VIII: TNN-VIII** (`src/tnn_v8/`, $n=8$ on Exp 37/39, $n=10$ on Exp 38, $n=5$ on Exp 40; 40 configs) | Exp 37–41 | Time-parallel 4-band 3D delay-phase attention (`WF3`, 128K) breaks the $\sim 48\%$--$49\%$ online MQAR-Overwrite plateau (`80.65 ± 24.89%` mean, `96.75%` median vs.\ `WF1_RoPE` `48.10%`, $p_{\mathrm{holm}}=0.0317$), improves `WikiText-2` BPB over Differential Transformer `WF2` (`2.259` vs.\ `2.295`, $p_{\mathrm{holm}}<0.0001$), and matches `WF1_RoPE` (`2.266`) within $\pm 0.02$ BPB TOST ($p_{\mathrm{TOST}}=0.0030$); $O(1)$-memory `WF4` (`45.375 KB` across $T=64\text{--}1024$) sustains `99.06%` at $T=512$ NIAH ($+59.11$ pt over `WF2`, $p_{\mathrm{holm}}=0.0005$, $11.7\times$ tighter SD) and `94.37%` at $T=1024$. On real sensors (`Exp 38`, 24K), fault-untrained `TG4` leads intact `UCI-HAR` (`93.72%` vs.\ `TG3` `92.31%`, $p_{\mathrm{holm}}=0.0181$), compresses uniform 4-bit drift SD $7.3\times$ vs.\ `TG2`, and `TG4` / deterministic 4-bit chaos `TG5` (`0.0` CG diff; $+6.15$ pt over `TG4` on HAR Stuck-50%, $p_{\mathrm{holm}}=0.0040$) match `TG3` on `ECG5000` Mean30 ($p_{\mathrm{holm}}=0.0897$) while sustaining `94.01%`/`94.21%` under 50% `ECG5000` compute-unit sudden death ($+41.34$ pt over `TG2`, $p_{\mathrm{holm}}=10^{-6}$; $+14.11$/$+14.31$ pt over `TG3`). Aux-loss-free 3D steric repulsion (`SM5`, 144K) raises `WikiText-2` routing entropy over `SM2` (`0.902` vs.\ `0.830`, $p_{\mathrm{holm}}=0.0049$; dead experts `20.83% -> 0.52%` vs.\ `SM4`) at `0.572 ms` CG. Non-oracle `MW4` (160K) retains `83.32%` intact online MQAR (`66.80%` at `BER=1e-3`) and trends $-0.442$ BPB below `MW3_SwitchMoE` on Moderate compound faults (`5.736` vs.\ `6.178`, $4/5$ seeds). Exp 41 audit: param err $\le 0.767\%$, `23/23` bit-exact CGs, 20-hypothesis scorecard `5 TNN-VIII / 4 competitor / 1 TOST equiv. / 10 no sig. diff.` | `WF3`/`MW4` exhibit bimodal MQAR convergence across seeds ($3/8$ `WF3` seeds and $1/5$ `MW4` seeds remain near the $\sim 49\%$ basin), and unfused $(B,H,B_f,T,T)$ 4-band phase attention incurs $6.3\times$--$9.5\times$ higher CG latency (`6.09`–`7.73 ms` vs.\ `0.81`–`0.88 ms` RoPE). On `UCI-HAR` multi-channel sensor blackouts, properly scaled fault-trained `TG3_DropGRU` leads Mean 30%-Fault (`90.77%` vs.\ `TG4` `87.31%`, $p_{\mathrm{holm}}=4\times 10^{-6}$) at `0.251 ms`. In `Exp 39`, Switch aux loss `SM3` achieves lower Multi-Domain Gini (`0.015` vs.\ `0.226`, $p_{\mathrm{holm}}=3\times 10^{-6}$), and same-checkpoint `HealON` vs.\ `HealOFF` isolation reveals that `SM5`'s 50%-crash resilience comes from training-time 3D steric load balancing rather than post-crash 3D expert drift (null at 50%, $p_{\mathrm{holm}}\ge 0.4916$; $+0.086$ to $+0.401$ BPB penalty at 25%). In `Exp 40` ($n=5$, Wilcoxon two-sided floor `0.0625`), unprotected float32 wave-frequency scalars make `MW4` sensitive to `BER=1e-5` bit flips on `WikiText-2` Light faults (`4.283` vs.\ `MW3` `3.534` BPB, $p_{\mathrm{holm}}=0.0375$), and Moderate crossover yields $p_{\mathrm{holm}}=0.1753$. |

---

## Repository Structure

```text
Translate-Neural-Network/
├── LICENSE
├── README.md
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
│   └── tnn_v8/                                   # Part VIII: TNN-VIII (WaveFormer, O(1) PhasorState, TNN-Guard, 3D Spatial-MoE, Non-Oracle MorphoWave-Former)
│       ├── waveformer.py
│       ├── tnn_guard.py
│       ├── spatial_moe.py
│       ├── morphowave_former.py
│       ├── datasets_v8.py
│       ├── parallel_runner_v8.py
│       └── stats_v8.py
├── experiments/                                  # All 41 reproducible experiment scripts + validation/audit runners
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
│   ├── prepare_v5_datasets.py                    # Part VIII: Offline dataset downloader & SHA-256 cache verifier (WikiText-2, UCI-HAR, ECG5000)
│   ├── exp37_waveformer_interference.py
│   ├── exp38_tnn_guard_sensor_faults.py
│   ├── exp39_spatial_moe_self_healing.py
│   ├── exp40_morphowave_former.py
│   └── exp41_v8_statistical_audit.py
├── workflow_tnn_v5_offline.py                    # Part VIII: Offline-verified batch runner for Exp 37–41
├── figures/                                      # All 41 multi-panel figures (exp01–exp41)
├── results/                                      # Quantitative JSON logs across all TNN experiments (incl. v4–v8 multi-seed audits)
└── data/                                         # Quantitative text summaries for SET Exp 01–06 (and local data/v5_cache/ built by prepare_v5_datasets.py)
```

---

## Quick Start & Reproduction

### Requirements

- Python 3.10+
- `numpy`, `scipy`, `matplotlib`, `scikit-learn`, `adjustText`
- `torch` (PyTorch 2.x with CUDA recommended for Parts II–VIII TNN experiments)
- `transformers`, `datasets` (for `Exp 35` local GPT-2 cache and one-time `prepare_v5_datasets.py` download of `WikiText-2` / `UCI-HAR` / `ECG5000` prior to offline `--assert-offline` execution in `Exp 37–41`)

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
