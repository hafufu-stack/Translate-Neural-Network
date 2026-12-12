# Translate Neural Network (TNN) & Spatiotemporal Elements (SET)

**Liquid-Metal Morphological Computing from Physical Particle Dynamics to Differentiable 3D Neural Architectures**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25128516.svg)](https://doi.org/10.5281/zenodo.25128516)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0004--2517--0177-A6CE39.svg)](https://orcid.org/0009-0004-2517-0177)
[![Sponsor](https://img.shields.io/badge/GitHub-Sponsors-ea4aaa.svg)](https://github.com/sponsors/hafufu-stack)

- **Paper (Zenodo, latest version):** [https://doi.org/10.5281/zenodo.25128516](https://doi.org/10.5281/zenodo.25128516)
- **Author:** Hiroto Funasaki (Independent Researcher, Japan)
- **ORCID:** [0009-0004-2517-0177](https://orcid.org/0009-0004-2517-0177)
- **Email:** `hifunsk@gmail.com`
- **GitHub:** [@hafufu-stack](https://github.com/hafufu-stack)
- **Repository:** https://github.com/hafufu-stack/Translate-Neural-Network

---

## Overview

Conventional digital architectures separate passive memory from fixed arithmetic logic units, while standard artificial neural networks (ANNs) freeze learned computation inside static weight matrices whose nodes remain spatially immobile during inference.

This repository introduces and rigorously evaluates two tightly coupled liquid-metal-inspired computing frameworks across **20 reproducible experiments** (spanning event-driven physical particle-fluid simulations and differentiable PyTorch CUDA architectures):

1. **Part I — Spatiotemporal Elements (SET, Experiments 01–06, `src/core/`)**: An event-driven physical particle-wave substrate where identical elements store and compute via internal state, Euclidean signal arrival timing, non-commutative routing permutations, opposing-wave polarization shunting, and cohesive fluid hydrodynamics.
2. **Part II — TNN-I: Dual-Class $S \leftrightarrow M$ Architecture (Experiments 07–12 / Phases 1–6, `src/tnn/`)**: A differentiable 3D PyTorch GPU architecture where elements translate across virtual 3D space $[-L, L]^3$, morph across five anisotropic 1/4/8-cell templates via Straight-Through Estimators (STE), coordinate a Stable Backbone ($S$) and Mobile Morphers ($M$) via top-down commands ($S \rightarrow M$) and homeostatic surprise-gated backflow ($M \Rightarrow S$), and execute true $O(kN)$ indexed partial adjacency updates.
3. **Part III — TNN-II: Embodied Continuum Architecture (Experiments 13–16, `src/tnn_v2/`)**: Replaces the hard $S$/$M$ split with a single shared cell whose elements differentiate purely via a learned continuous inertia spectrum $m_i \in (0, 1)$, paired with rank-$r$ mass-asymmetric coupling, multi-timescale reflex microsteps, same-checkpoint inference-time freeze causality tests, and bit-exact `torch.cuda.CUDAGraph` replay.
4. **Part IV — TNN-III: Polychronous Delay-Coupled Architecture (Experiments 17–20, `src/tnn_v3/`)**: Unifies differentiable 3D distance-dependent conduction delays via a fixed-shape zero-parameter ring buffer ($\delta_{ij}(t) = d_{ij}(t)/c_j(t)$), dual-trace SNN coincidence and skew-symmetric arrival-order resonance, concentric radial shells, and true $O(k)$ active-set execution across 5-seed benchmarks with paired Student-$t$ tests.

> **Package Naming Note:** In the codebase and experiment logs, directory/model suffixes `_v1` (`src/tnn/`), `_v2` (`src/tnn_v2/`), and `_v3` (`src/tnn_v3/`) correspond to architectural generations **TNN-I**, **TNN-II**, and **TNN-III** in the Version 1 monograph.

---

## Key Empirical Highlights (and Transparent Boundary Conditions)

| Part / Architecture | Experiments | Key Findings | Documented Limits / Tradeoffs |
| :--- | :---: | :--- | :--- |
| **Part I: SET** (`src/core/`) | Exp 01–06 | Confound-free 3-mechanism synergy ($6.01$ bits at $M=120$ on 5 identical wires); degree-matched $8.14\times$ morphological state expansion; masked-node recall $r=0.935$ vs.\ $0.116$ untrained; zero-fitting $100\%$ OR/AND/XOR & $98.8\%$ single-cycle half adder; autonomous memory recovery after complete physical bisection ($153 \to 0 \to 146$ cross-links) & $83.3\%$ recall after squeezing through a $1.1$-unit slit. | Event-driven CPU particle simulation; not end-to-end differentiable. |
| **Part II: TNN-I** (`src/tnn/`) | Exp 07–12 (`phase1`–`phase6`) | Exact $0.00$ numerical discrepancy for $O(kN)$ indexed partial updates; $7.08\times$--$18.40\times$ parameter compression over 128K Static-GRU / Static-MLP ($87.39\%$ vs.\ $74.06\%$ at 128K); $58.5\%$--$87.4\%$ geometry MAC savings & $3.19\times$ CUDA speedup at $N=512$; $2.75\times$--$3.32\times$ higher accuracy than Static-MLP under $30\%$--$50\%$ zero-retraining destruction; $5.0\times$ surprise burst on rule shift; $85.2\%$ Teacher function retention under $16\times$ distillation. | Unfactorized $S \leftrightarrow M$ layers take $\sim 29\%$ of an 8K budget; uncompiled eager GPU launch latency is $38$--$49$ ms at $N=32$; 1-step-per-token streaming trails Static-GRU. |
| **Part III: TNN-II** (`src/tnn_v2/`) | Exp 13–16 | Shared-cell continuum cuts 8K control share to $4.66\%$ and lifts 8.2K routing accuracy to $84.98\% \pm 1.26\%$ ($+6.8$ pts over TNN-I at 32K); bit-exact (`0.0` diff) CUDA Graph replay cuts $N=32$ latency $13.4\times$ ($38.3 \to 2.86$ ms); same-checkpoint inference freeze costs $-14.9$ routing points ($3/3$ seeds). | Does not beat TNN-I homogeneous at 8K ($85.40\%$); coupled stream reaches $72.81\%$ vs.\ Static-GRU $74.67\%$ at $\sim 60\times$ MACs; at 15K, trained-static coordinates match ON and score higher under random element loss. |
| **Part IV: TNN-III** (`src/tnn_v3/`, 5 seeds) | Exp 17–20 | 8.0K `TNN-III (K=1)` reaches statistical parity with Static-GRU on rule-shift streams ($75.16\%$ vs.\ $75.61\%$, $p=0.717$) and beats GRU on the shift shock ($70.25\%$ vs.\ $68.96\%$, $4/5$ seeds) at $4.16\times$ fewer MACs than TNN-II; `K=4` shields the cerebral core during reflex steps and cuts MACs $2.25\times$; same-checkpoint `Freeze-Motion` ($p=0.0104$, $5/5$) and `Scramble-Delay` ($p=0.0023$, $5/5$) confirm causal spatial-timing reliance; reverses intact variable-tempo deficit under $30\%$--$50\%$ destruction to beat Static-GRU by $+3.4$ to $+7.0$ pts; bit-exact (`0.0` diff) CUDA Graph replay ($12.9\times$ stream speedup). | **Distance–Amplitude / Distance–Delay Coupling Paradox** limits intact long-lag ($\Delta T=7$) binding ($40.15\%$ vs.\ GRU $51.23\%$, $p=0.0092$); un-fused PyTorch 2-tap `gather` becomes HBM-bandwidth-bound at $N \ge 128$, motivating a custom fused CUDA/Triton kernel. |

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
│   │   ├── element.py
│   │   ├── signal.py
│   │   ├── network.py
│   │   └── morphable_network.py
│   ├── tnn/                                      # Part II: TNN-I (Dual-Class S <-> M 3D GPU architecture)
│   │   ├── geometry.py
│   │   ├── partial_adj.py
│   │   ├── tnn_cell.py
│   │   ├── models.py
│   │   ├── benchmarks.py
│   │   └── metrics.py
│   ├── tnn_v2/                                   # Part III: TNN-II (Embodied Continuum + CUDA Graphs)
│   │   ├── continuum_cell.py
│   │   ├── models_v2.py
│   │   ├── metrics_v2.py
│   │   └── train_utils.py
│   └── tnn_v3/                                   # Part IV: TNN-III (Polychronous Delay-Coupled + O(k) Active-Set)
│       ├── delay_buffer.py
│       ├── polychronous_cell.py
│       ├── models_v3.py
│       ├── benchmarks_v3.py
│       └── metrics_v3.py
├── experiments/                                  # All 20 reproducible experiment scripts
│   ├── exp01_basic_dynamics.py                   # Part I: SET Exp 01–06
│   ├── exp02_capacity_ablation.py
│   ├── exp03_morphological_computing.py
│   ├── exp04_associative_memory.py
│   ├── exp05_polymorphic_logic.py
│   ├── exp06_liquid_intelligence.py
│   ├── phase1_sanity.py                          # Part II: TNN-I Exp 07–12 (Phases 1–6)
│   ├── phase2_capacity_sweep.py
│   ├── phase3_partial_efficiency.py
│   ├── phase4_ablation.py
│   ├── phase5_compression_lesion.py
│   ├── phase6_visualize_3d.py
│   ├── exp13_v2_8k_revenge.py                    # Part III: TNN-II Exp 13–16
│   ├── exp14_reflex_stream.py
│   ├── exp15_inference_freeze_causality.py
│   ├── exp16_cudagraph_and_3d_body.py
│   ├── exp17_v3_gru_stream_challenge.py          # Part IV: TNN-III Exp 17–20 (5 seeds + paired tests)
│   ├── exp18_polychronous_tempo_stream.py
│   ├── exp19_v3_causal_ablation.py
│   └── exp20_v3_cudagraph_and_4d_wave.py
├── figures/                                      # All 20 publication-grade multi-panel figures (exp01–exp20)
├── results/                                      # Quantitative JSON logs across all TNN phases/experiments
└── data/                                         # Quantitative text summaries for SET Exp 01–06
```

---

## Quick Start & Reproduction

### Requirements

- Python 3.10+
- `numpy`, `scipy`, `matplotlib`, `scikit-learn` (for Part I SET experiments)
- `torch` (PyTorch 2.x with CUDA recommended for Parts II–IV TNN experiments)

```bash
pip install numpy scipy matplotlib scikit-learn torch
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
```

---

## Citation

If you build upon this code or monograph, please cite:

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
