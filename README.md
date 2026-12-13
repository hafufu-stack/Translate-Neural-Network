# Translate Neural Network (TNN) & Spatiotemporal Elements (SET)

**Liquid-Metal Morphological Computing from Physical Particle Dynamics to Differentiable 3D Neural Architectures**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25128516.svg)](https://doi.org/10.5281/zenodo.25128516)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0004--2517--0177-A6CE39.svg)](https://orcid.org/0009-0004-2517-0177)
[![Sponsor](https://img.shields.io/badge/GitHub-Sponsors-ea4aaa.svg)](https://github.com/sponsors/hafufu-stack)

- **Paper (Zenodo, latest version / Concept DOI):** [https://doi.org/10.5281/zenodo.25128516](https://doi.org/10.5281/zenodo.25128516) (`Translate_Neural_Network_v2.pdf` & companion short study `TNN_IV_Decisive_Study_v2.pdf`)
- **Version 1 Archive DOI:** [https://doi.org/10.5281/zenodo.25128517](https://doi.org/10.5281/zenodo.25128517)
- **Author:** Hiroto Funasaki (Independent Researcher, Japan)
- **ORCID:** [0009-0004-2517-0177](https://orcid.org/0009-0004-2517-0177)
- **Email:** `hifunsk@gmail.com`
- **GitHub:** [@hafufu-stack](https://github.com/hafufu-stack)
- **Repository:** https://github.com/hafufu-stack/Translate-Neural-Network

---

## Overview

Conventional digital architectures separate passive memory from fixed arithmetic logic units, while standard artificial neural networks (ANNs) freeze learned computation inside static weight matrices whose nodes remain spatially immobile during inference.

This repository introduces and systematically evaluates two tightly coupled liquid-metal-inspired computing frameworks across **24 reproducible experiments** (spanning event-driven physical particle-fluid simulations and four generations of differentiable PyTorch CUDA architectures):

1. **Part I — Spatiotemporal Elements (SET, Experiments 01–06, `src/core/`)**: An event-driven physical particle-wave substrate where identical elements store and compute via internal state, Euclidean signal arrival timing, non-commutative routing permutations, opposing-wave polarization shunting, and cohesive fluid hydrodynamics.
2. **Part II — TNN-I: Dual-Class $S \leftrightarrow M$ Architecture (Experiments 07–12 / Phases 1–6, `src/tnn/`)**: A differentiable 3D PyTorch GPU architecture where elements translate across virtual 3D space $[-L, L]^3$, morph across five anisotropic 1/4/8-cell templates via Straight-Through Estimators (STE), coordinate a Stable Backbone ($S$) and Mobile Morphers ($M$) via top-down commands ($S \rightarrow M$) and homeostatic surprise-gated backflow ($M \Rightarrow S$), and execute exact $O(kN)$ indexed partial adjacency updates.
3. **Part III — TNN-II: Embodied Continuum Architecture (Experiments 13–16, `src/tnn_v2/`)**: Replaces the hard $S$/$M$ split with a single shared cell whose elements differentiate purely via a learned continuous inertia spectrum $m_i \in (0, 1)$, paired with rank-$r$ mass-asymmetric coupling, multi-timescale reflex microsteps, same-checkpoint inference-time freeze causality tests, and bit-exact `torch.cuda.CUDAGraph` replay.
4. **Part IV — TNN-III: Polychronous Delay-Coupled Architecture (Experiments 17–20, `src/tnn_v3/`)**: Unifies differentiable 3D distance-dependent conduction delays via a fixed-shape zero-parameter ring buffer ($\delta_{ij}(t) = d_{ij}(t)/c_j(t)$), dual-trace SNN coincidence and skew-symmetric arrival-order resonance, concentric radial shells, and true $O(k)$ active-set execution across 5-seed benchmarks with paired Student-$t$ tests.
5. **Part V — TNN-IV & Exo-Liquid Hybrids (Experiments 21–24, `src/tnn_v4/`, 10 Seeds)**: Evaluates myelinated amplitude–delay decoupling (separating distance-independent receptor affinity from 3D conduction delays), compute-aware and weight-shared iterative baselines (`ResMLP`, `Static-GRU`, `Looped-GRU`, `Looped-Transformer`), and 70/30 `GRU + TNN-IV` hybrids (`Hybrid_TX_Always`, `Hybrid_Rev9_Surprise`) vs.\ `Dual_Gated_GRU_Control` and dropout-trained GRU across 10 seeds with 5-point learning-rate bracketing (`{3e-4, 1e-3, 3e-3, 1e-2, 3e-2}`), Holm–Bonferroni and Wilcoxon testing, TOST equivalence bounds ($\pm 1.0$ pt), and an exact same-checkpoint $2\times 2$ lesion decomposition separating dead-sender affinity masking from post-lesion runtime 3D motion.

> **Package Naming Note:** Directory/model suffixes `_v1` (`src/tnn/`), `_v2` (`src/tnn_v2/`), `_v3` (`src/tnn_v3/`), and `_v4` (`src/tnn_v4/`) correspond to architectural generations **TNN-I**, **TNN-II**, **TNN-III**, and **TNN-IV** in the Version 2 monograph.

---

## Key Empirical Highlights (and Transparent Boundary Conditions)

| Part / Architecture | Experiments | Key Findings | Documented Limits / Tradeoffs |
| :--- | :---: | :--- | :--- |
| **Part I: SET** (`src/core/`) | Exp 01–06 | Controlled 3-mechanism synergy ($6.01$ bits at $M=120$ on 5 identical wires); degree-matched $8.14\times$ joint (shape $\times$ stimulus) state expansion; masked-node recall $r=0.935$ vs.\ $0.116$ untrained; zero-fitting $100\%$ OR/AND/XOR & $98.8\%$ single-cycle half adder; autonomous memory recovery after complete physical bisection ($153 \to 0 \to 146$ cross-links) & $83.3\%$ recall after squeezing through a $1.1$-unit slit. | Event-driven CPU particle simulation; not end-to-end differentiable. Exp 03 uses morphology as an external context label (fixed-label lookup is bounded in Part V Exp 22A). |
| **Part II: TNN-I** (`src/tnn/`) | Exp 07–12 (`phase1`–`phase6`) | Exact $0.00$ numerical discrepancy for $O(kN)$ indexed partial updates; $7.08\times$--$18.40\times$ parameter compression on bilinear routing over default-LR 128K Static-GRU / Static-MLP ($87.39\%$ vs.\ $74.06\%$); $58.5\%$--$87.4\%$ geometry MAC savings & $3.19\times$ CUDA speedup at $N=512$; $2.75\times$--$3.32\times$ higher accuracy than unregularized Static-MLP under $30\%$--$50\%$ zero-retraining destruction; $5.0\times$ surprise burst on rule shift; $85.2\%$ Teacher function retention under $16\times$ distillation. | Unfactorized $S \leftrightarrow M$ layers take $\sim 29\%$ of an 8K budget; uncompiled eager GPU launch latency is $38$--$49$ ms at $N=32$; exploratory 3-seed compression & un-decomposed lesion gains are bounded in Part V. |
| **Part III: TNN-II** (`src/tnn_v2/`) | Exp 13–16 | Shared-cell continuum cuts 8K control share to $4.66\%$ and lifts 8.2K routing accuracy to $84.98\% \pm 1.26\%$ ($+6.8$ pts over TNN-I at 32K); bit-exact (`0.0` diff) CUDA Graph replay cuts $N=32$ latency $13.4\times$ ($38.3 \to 2.86$ ms); same-checkpoint inference freeze costs $-14.9$ routing points ($3/3$ seeds). | Does not surpass TNN-I homogeneous at 8K ($85.40\%$); coupled stream reaches $72.81\%$ vs.\ Static-GRU $74.67\%$ at $\sim 60\times$ MACs; at 15K, trained-static coordinates match ON and score higher under random element loss. |
| **Part IV: TNN-III** (`src/tnn_v3/`, 5 seeds) | Exp 17–20 | 8.0K `TNN-III (K=1)` reaches statistical parity with Static-GRU on rule-shift streams ($75.16\%$ vs.\ $75.61\%$, $p=0.717$) and leads GRU on the shift shock ($70.25\%$ vs.\ $68.96\%$, $4/5$ seeds) at $4.16\times$ fewer MACs than TNN-II; `K=4` shields the cerebral core during reflex steps and cuts MACs $2.25\times$; same-checkpoint `Freeze-Motion` ($p=0.0104$, $5/5$) and `Scramble-Delay` ($p=0.0023$, $5/5$) confirm runtime spatial-timing reliance; reverses intact variable-tempo deficit under $30\%$--$50\%$ destruction ($+3.4$ to $+7.0$ pts over GRU); bit-exact CUDA Graph replay ($12.9\times$ stream speedup). | **Distance–Amplitude / Distance–Delay Coupling Paradox** limits intact long-lag ($\Delta T=7$) binding ($40.15\%$ vs.\ GRU $51.23\%$, $p=0.0092$); unfused PyTorch 2-tap `gather` becomes HBM-bandwidth-bound at $N \ge 128$. |
| **Part V: TNN-IV & Hybrids** (`src/tnn_v4/`, 10 seeds, 5-point LR) | Exp 21–24 | Myelinated affinity–delay decoupling raises handwritten-digit scanline accuracy by $+14.83$ to $+22.00$ pt over distance-coupled delays ($p_{\mathrm{holm}} \le 0.0002$, $10/10$ seeds). On composite switching streams at 8.0K and 24.0K, always-coupled `Hybrid_TX_Always` exceeds parameter-matched `Pure_Static_GRU` and `Dual_Gated_GRU_Control` by $+7.85$ to $+16.18$ pt ($p_{\mathrm{holm}} \le 0.0037$, $9/10$--$10/10$ seeds) and cuts standalone TNN seed SD $3\times$. Exact same-checkpoint $2\times 2$ lesion decomposition isolates dead-sender softmax masking (non-significant across all 15 tests, $\le 1.71$ pt, $p_{\mathrm{holm}} \ge 0.24$) from post-lesion runtime 3D coordinate/volume motion, which drives $+5.11$ to $+10.63$ pt of survival gain ($p_{\mathrm{holm}} \le 0.0413$, $9/10$--$10/10$ seeds). | No statistically significant intact gain was detected for runtime 3D motion over static or frozen random 3D coordinates when step sizes are tuned (aligning with Landsmeer et al., 2025). Dense `ResMLP` leads fixed-label lookup ($93.42\%$ vs.\ $52.17\%$) and tuned `Static-GRU` leads intact digit streams ($91.88\%$ stretched, $0.166$ ms Graph). `Hybrid_TX_Always` pays $2.68\times$--$3.33\times$ higher MACs ($327.7\text{K}$ vs.\ $122.1\text{K}$ at 8K) and $14.4\times$ higher CUDA Graph latency ($4.63$ vs.\ $0.32$ ms) than monolithic GRU; `Hybrid_Rev9_Surprise` breaks CUDA Graphs ($118.4$ ms eager) and under-fires under unit loss. |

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
│   └── tnn_v4/                                   # Part V: TNN-IV (Myelinated Delay, 2x2 Lesion Toggles, Exo-Liquid Hybrids)
│       ├── benchmarks_v4.py
│       ├── models_v4.py
│       ├── baselines_v4.py
│       ├── hybrids_v4.py
│       ├── factory_v4.py
│       ├── train_v4.py
│       ├── stats_v4.py
│       └── harness_v4.py
├── experiments/                                  # All 24 reproducible experiment scripts + V2 revision runner
│   ├── exp01_basic_dynamics.py ... exp06_liquid_intelligence.py
│   ├── phase1_sanity.py ... phase6_visualize_3d.py
│   ├── exp13_v2_8k_revenge.py ... exp16_cudagraph_and_3d_body.py
│   ├── exp17_v3_gru_stream_challenge.py ... exp20_v3_cudagraph_and_4d_wave.py
│   ├── pretest_tnn_v4.py                         # Part V: TNN-IV 10-seed benchmark suite (Exp 21–24)
│   ├── exp21_geometry_delay_disentangle.py
│   ├── exp22_tuned_baselines_and_capacity.py
│   ├── exp23_exo_liquid_hybrids.py
│   ├── exp24_statistical_audit_and_synthesis.py
│   └── revise_v4_bracketing_and_2x2.py           # 5-point LR bracketing + exact 2x2 same-checkpoint lesion factorial
├── figures/                                      # All 24 multi-panel figures (exp01–exp24)
├── results/                                      # Quantitative JSON logs across all TNN experiments (incl. 10-seed v4)
└── data/                                         # Quantitative text summaries for SET Exp 01–06
```

---

## Quick Start & Reproduction

### Requirements

- Python 3.10+
- `numpy`, `scipy`, `matplotlib`, `scikit-learn`, `adjustText`
- `torch` (PyTorch 2.x with CUDA recommended for Parts II–V TNN experiments)

```bash
pip install numpy scipy matplotlib scikit-learn adjustText torch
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
