# Translate Neural Network (TNN) & `tnn-toolkit` — Repository Agent Guide

Root-level navigation and constraint specification for AI coding agents inspecting
`https://github.com/hafufu-stack/Translate-Neural-Network` (TNN Monograph Version 9,
Zenodo Concept DOI: `https://doi.org/10.5281/zenodo.25128516`).

---

## 1. Research Overview

This repository investigates **liquid-metal-inspired morphological computing** across **20 Parts and 91 controlled multi-seed experiments** (Parts I–XX + Exp 86 Post-Audit Settlement):
- **3D Morphological Neural Networks (`TNN-I` through `TNN-XX`)**: Learnable 3D element translation, anisotropic 1/4/8-cell morphing, continuous inertia spectra, polychronous conduction delays, delay-phase / Bloch-spinor interference, inertial-asymmetry mitosis, and 3D Morton NVMe SSD paging.
- **`GeoNet` Distance-Only Causal White-Box Circuits & Developmental Modular Grafting (Parts XIX–XX, Exp 82–85 & 87–91)**: Strictly distance-coupled 3D networks with zero content-based attention (`q^T k`) and a single shared `GRUCell`, enabling pure-3D double/triple dissociation (`DDI`), Voronoi confluence bridge ablation, counterfactual 3D trajectory patching, unidirectional `SE(3)` post-hoc specialist grafting (`39p`), `Socket-5D` compositional bottlenecks, unmasked 6-specialist cortical sheet coexistence, $O(1)$ 2D grid clutter rejection under online stochastic distractors, and unit-ball confined hard 1-port dynamic switchboards (`sonnet_geonet/`).
- **Fault-Tolerant Computing & Reversible Weight Baking (Parts XIII–XVIII, Exp 57–81)**: Non-destructive `LiquidRepairGuard (HGv4)`, `Block256` `BFP16-TMR+MSB4` SRAM SEU/MCU burst protection, frozen-model 4-type deficit diagnosis / donor-free Type-2 `Exact-Delta` self-rescue, continuous-depth migration along `z in [0, L-1]`, and algebraic `0.0000%`-corruption `SHA-256` reversible `BFP16-Int16` weight ledgers.

---

## 2. PyPI Package (`tnn-toolkit` v0.8.1) & Self-Describing CLI

Do **not** import internal research scripts from `src/tnn*` for downstream applications. Use the standalone, pip-installable PyTorch package `tnn-toolkit` (`torch>=2.1`, `numpy>=1.24` only):

```bash
# Step 1: Install from PyPI
pip install tnn-toolkit

# Step 2: Inspect full API signatures, shapes, and boundary rules as JSON
python -m tnn_toolkit info --json

# Step 3: Run a minimal CPU quickstart demo (~5s, outputs JSON + offline 3D HTML)
python packages/tnn_toolkit/examples/01_geonet_whitebox_demo.py
```

In Python:
```python
import tnn_toolkit
spec = tnn_toolkit.manifest()
```

---

## 3. Applicability & Negative Constraints (Three-Boundary Law)

### Use `tnn_toolkit` when:
- **Empirical Auditing (`tnn_toolkit.sanity`)**: Always enforce Gate 1 (input-blind / periodic `DoW x ToD` historical mean & unsolved-seed separation), Gate 2 (`atol <= 1e-5` zero-intervention identity), and Gate 3 (control solvability).
- **White-Box Geometric Circuits (`tnn_toolkit.geonet`)**: When you need distance-only mechanistic legibility, pure-3D Voronoi pathway ablation, MIB spatial cluster interchange, or counterfactual 3D trajectory steering (prefer `boundary="sphere"` or `"periodic"` to avoid cube-wall degeneracy).
- **Continuous Physical Drift & Layer-Depth Search (`tnn_toolkit.rescue`)**: Diagnosing Type-2 output suppression, running donor-free `ExactDeltaHook` self-rescue with `HGv4DomainGate`, or gradient-searching continuous layer/wormhole depths `z in [0, L-1]` via `ContinuousDepthProbe` (Boundary B, Exp 79).
- **Auditable Reversible Baking & Hardware Shields (`tnn_toolkit.ledger`, `tnn_toolkit.shield`)**: Zero-hook `BFP16LinearLedger` baking with `0.0000%` arbitrary-order `SHA-256` rollback (Exp 80), in-range `Stealth50` activation repair via `LiquidRepairGuard` (Exp 57, 86C), and all-regime SRAM SEU + `MCU-2`/`MCU-4` weight protection via `BFP16MemoryShield` (`+3.71%`, 0 NaN/Inf; Exp 66A).

### Do NOT use spatial coordinates / TNN mechanisms when (Negative Constraints):
- **Global observations or fixed-index discrete ports (Exp 44, 55A, 62A, 86A)**: Coordinate-free `SetAttn` / `MLP` / symmetric deficit rebalancing match or lead on mean accuracy.
- **Periodic wide-area sensor blackouts (Exp 86B `METR-LA`)**: Benchmark training-set `DoW x ToD` historical means first via `sanity.check_input_blind_margin(..., group_ids=...)`; V7 blackout claims were retracted in V8.
- **Fixed-layer abstract LLM routing or single-anchor latent relay (Exp 73, 75, 78)**: `MLP` routers and linear `Procrustes` maps match or slightly lead 3D coordinates.
- **Ungated multi-domain general chat baking (Exp 80)**: Always-on `BFP16LinearLedger` baking shifts out-of-domain general-prose PPL (`+16.16` across 10 patches); use `rescue.ExactDeltaHook` with calibrated `HGv4DomainGate` instead.
- **Primary modularity evidence from Moran's I (Exp 82)**: Moran's I yields ~40% false positives on shared-input negative controls; rely on `DDI` and `voronoi_pathway_ablation`.
- **Unseen-fault rescue claims for `HGv4` (Exp 86C)**: `LiquidRepairGuard` provides Do-No-Harm parity with `D0`/`Ranger` on intact and unseen faults; its verified gain over `Ranger` is strictly on in-range `Stealth50`.

---

## 4. Detailed Specs & Repository Navigation

- **Detailed Package API Specification (Tier 2)**:
  - [`packages/tnn_toolkit/AGENTS.md`](packages/tnn_toolkit/AGENTS.md)
  - [`packages/tnn_toolkit/llms.txt`](packages/tnn_toolkit/llms.txt)
  - [`packages/tnn_toolkit/README.md`](packages/tnn_toolkit/README.md)
- **Runnable CPU Quickstart Demos**:
  - [`packages/tnn_toolkit/examples/01_geonet_whitebox_demo.py`](packages/tnn_toolkit/examples/01_geonet_whitebox_demo.py)
  - [`packages/tnn_toolkit/examples/02_reversible_bfp16_ledger_demo.py`](packages/tnn_toolkit/examples/02_reversible_bfp16_ledger_demo.py)
  - [`packages/tnn_toolkit/examples/03_type2_self_rescue_and_shield_demo.py`](packages/tnn_toolkit/examples/03_type2_self_rescue_and_shield_demo.py)
- **Research Codebase & Audited Logs (91 Experiments)**:
  - `experiments/`: Parts I–XIX + Exp 86 reproducible experiment scripts (`exp01`–`exp86`)
  - `sonnet_geonet/`: Part XX (`TNN-XX`, `Exp 87–91`) deterministic CPU modular grafting, `Socket-5D`, cortical sheet/grid, and `SwitchConfined` hard-plug switchboard scripts & `fsync` JSON/JSONL summaries (not yet bundled into PyPI `tnn-toolkit` `v0.8.1`)
  - `src/`: Per-part research implementations (`core/`, `tnn/` through `tnn_v19_v8_settlement/`)
  - `results/`: Audited multi-seed JSON logs and statistical master audits
  - `figures/`: Multi-panel figures (`exp01`–`exp86`, `fig_v9_*`) and offline 3D GeoNet HTML viewers
