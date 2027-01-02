# Translate Neural Network (TNN) & `tnn-toolkit` — Repository Agent Guide

Root-level navigation and constraint specification for AI coding agents inspecting
`https://github.com/hafufu-stack/Translate-Neural-Network`:
- **TNN Unified Monograph Version 10** (January 1, 2027 — **22 Parts, 112 controlled multi-seed experiments**, Zenodo Concept DOI: `https://doi.org/10.5281/zenodo.25128516`)
- **Companion White-Box LLM & Agent Security Audit** (January 3, 2027 — *Geometry, Entropy, or Architecture?*, 10 Five-Gate adaptive tracks across `GPT-2`, `Qwen2.5-0.5B-Instruct`, and `Phi-3-mini-4k-instruct`, `tnn_whitebox_security/`, Zenodo Concept DOI: `https://doi.org/10.5281/zenodo.25905993`)
- **PyPI Package**: `tnn-toolkit` **`v0.9.0`** (`pip install tnn-toolkit`)

---

## 1. Research Overview (22 Parts, Experiments 01–112)

This repository investigates **liquid-metal-inspired morphological computing** across **22 Parts and 112 controlled multi-seed experiments** consolidated in Unified Monograph Version 10 (`papers/Translate_Neural_Network_v10.pdf`):
- **3D Morphological Neural Networks (`TNN-I` through `TNN-XX`, Parts I–XX, Exp 01–91)**: Event-driven Spatiotemporal Elements (`SET`), learnable 3D element translation, anisotropic 1/4/8-cell morphing, continuous inertia spectra, polychronous conduction delays, delay-phase / Bloch-spinor interference, inertial-asymmetry mitosis, 3D Morton NVMe SSD paging, distance-only `GeoNet` white-box circuits, unidirectional developmental `SE(3)` module grafting, symbolic `Socket-5D` compositional pins, mask-free multi-specialist sheet coexistence, and unit-ball confined hard 1-port dynamic switchboards.
- **Definitive Five-Gate Audited `GeoNet` Readability, Zero-Gradient Editability, Pareto Trade-Off Law, Blueprint-Free Self-Healing, & Nonlinear Real-Model Concept Erasure (Parts XXI–XXII, Exp 92–112)**: Audited under **Five-Gate Empirical Sanity (Gates 1–5)** with locked pre-registered pass criteria (`Exp 109–112`) and explicit separation of **Architectural Properties by Construction** (`Exp 96C` rigid `SE(3)` distance invariance & `0p` bus; `Exp 97B Edit 1a` context-indexed trajectory invert/lock `1.000`; `0.0000%` frozen-weight SHA-256 invariance) from **Multi-Seed Empirical Findings**:
  - **4%-Probe Decompilation, Zero-Grad Recompilation, Quantized `O(1)` Cartridges & Blueprint-Free CMA-ES Self-Healing (`Exp 92, 97, 102, 110, 111`)**: 3D geometry identifies circuit topology and input routing so querying only ~4% of the input domain (`50/1,250` or `25+25+25` probes) recovers full-domain behavior and enables zero-`backward()` recompilation & `30/30` auto-repair (`Exp 92, 97`); `SE3Int8Cartridge` (`Exp 110`) docks frozen operator tiles in **`O(1)` = `10 B/task` (`1.000, 10/10`)** across both `M=4` and `M=16` specialist sheets vs. `O(M)` Gate-3 solvable `RouteLoRA_Only` (`16 B` on `M=4` -> `32 B` on `M=16`); and `BlueprintFreeCMAESHealer` (`Exp 111`, `0` blueprints, `0` springs, `0 backward()`, `0.0000%` SHA-256 weight drift) recovers **`50/50`** (`10/10 >= 0.95` on 561 unseen tuples across `Bridge48 k=4,8,12` and `HBody24 k=4,6`), outperforming gradient-trained `Adam-WeightLoRA` (`0.376–0.769`, all `p = 0.001953`).
  - **3D Spatial-Bottleneck Nonlinear Concept Erasure on Frozen LLMs & Real Sensors (`Exp 107, 112`)**: While readout-only 3D excision (`Exp 107`) severs output heads (`0.250`, `Ret 0.998`) without purging representation-level linear cross-covariance (`LEACE` leads raw linear re-probing), `SpatialBottleneckEraser` (`Exp 112`, `0 B placed coordinate prior (with geometric steric-repulsion inductive bias)`, `symmetric_rbf_nhsic` + symmetric cross-socket GRL, `0 backward()` & `0.0000%` weight drift at excision, `30/30` 4%-probe localization) crushes **nonlinear 2-layer and 3-layer MLP adversarial re-probes** across ALL three real benchmarks — beating `LEACE` on `gpt2` (`0.281/0.258 vs 0.395`), `Qwen2.5-0.5B` (`0.298/0.278 vs 0.466`), and real `UCI-HAR` (`0.503/0.465 vs 0.813`, `10/10` beat `LEACE` by `> 0.15`, `Ret = 0.993–1.000`, all `p = 0.001953`).
  - **Principled Editability–Noise Pareto Law (`Exp 100B, 106`), Gate-3 Soup Reversal (`Exp 105B`), & C2F Gradient Switchboard Rescue (`Exp 96B, 103, 105A, 109`)**: Distance-only 3D coupling buys readability and zero-gradient surgical editability at the exact Pareto cost of coordinate-noise sensitivity (`Exp 106`: Bridge `NoiseAUC` vs. `SwapEdit` Spearman `rho = -0.854, p = 0.0008`; Posture-Switch `LesionRho` `rho = -0.912, p = 0.000092`). On tabula-rasa 4-task soup (`Exp 105B`), enforcing Gate 3 (`10/10` solved) reveals `BIMT-3D (0.640)`, spectral `Dense-L1 (0.616)`, and `LowRank-SoftCone (0.574)` surpass `GeoNet-C2F (0.423)`. On pigeonhole hard 1-port switchboards (`M=8, N=2, NT < 2M`, `Exp 109B`), `CoarseToFineSchedule` rescues pure gradient training (`0 ES`) on compact `WP48p` (`T=4: 0.443 -> 0.921 [C1=9/10, C2=8/10]`, `T=6: 0.613 -> 0.942 [C1=8/10]`, `p = 0.001953`), while closed-loop velocity MLPs (`Exp 109A: 0.590, C1=3/10`) honestly remain BPTT-bottlenecked.
- **Fault-Tolerant Computing, Frozen-LLM Rescue & Reversible Weight Baking (Parts XIII–XVIII, Exp 57–81)**: Non-destructive `LiquidRepairGuard (HGv4)`, `+3.71%` `Block256` `BFP16-TMR+MSB4` SRAM SEU/MCU shield, frozen-model 4-type deficit diagnosis / donor-free Type-2 `Exact-Delta` self-rescue, continuous-depth migration `z in [0, L-1]`, and algebraic `0.0000%`-corruption `SHA-256` reversible `BFP16-Int16` weight ledgers.

---

## 2. PyPI Package (`tnn-toolkit` v0.9.0) & Self-Describing CLI

Do **not** import internal research scripts from `src/tnn*` or `sonnet_geonet/` for downstream applications. Use the standalone, pip-installable PyTorch package `tnn-toolkit` (`v0.9.0`, `torch>=2.1`, `numpy>=1.24` only):

```bash
# Step 1: Install from PyPI (or offline editable from packages/tnn_toolkit)
pip install tnn-toolkit

# Step 2: Inspect full API signatures, 5-Gate Protocol, and Boundary Law as JSON
python -m tnn_toolkit info --json

# Step 3: Run offline CPU quickstart demo & 27-test regression suite
python packages/tnn_toolkit/examples/01_geonet_whitebox_demo.py
pytest packages/tnn_toolkit/tests -q
```

In Python:
```python
import tnn_toolkit
spec = tnn_toolkit.manifest()
```

---

## 3. Five-Gate Empirical Sanity Protocol & Negative Constraints (Exp 01–112)

### Mandatory Five-Gate Audit (`tnn_toolkit.sanity`)
1. **Gate 1 (`check_input_blind_margin`)**: Beat uniform chance, majority class, global mean, and periodic `DoW x ToD` historical mean; isolate `min_acc < 0.95` unsolved seeds.
2. **Gate 2 (`check_zero_intervention_identity`)**: Null intervention reproduces intact output (`max_abs_diff <= 1e-5`).
3. **Gate 3 (`check_control_solvability`)**: Every compared baseline/control must solve clean tasks (`>= 0.95`) without artificial handicaps (`Exp 105B, 110`).
4. **Gate 4 (`check_perturbation_symmetry`)**: Equal task-necessary observations and shared physical perturbation state across all compared models (`Exp 100B, 102A, 106, 111`).
5. **Gate 5 (`PlacedPriorLedger`, `check_storage_prior_symmetry`)**: Symmetric per-task cartridge storage & Task-ID rules, exact quantized header+payload bytes, and explicit placed-prior vs. inductive-bias disclosure (always write `0 B placed coordinate prior (with geometric steric-repulsion inductive bias)` — never bare `0 B prior`). Pair multi-seed benchmarks with `evaluate_preregistered_criterion`.

### Verified Negative Constraints (When NOT to Use Spatial Coordinates / Frozen-Weight Geometry)
- **Unstructured Non-Spatial Random Truth Tables (`Exp 100A Regime III`)**: `WLCart (0.916)` crushes `GeoPosCart (0.339, p = 0.001953)`.
- **High Shared Physical Coordinate Noise Without Redundant Wires (`Exp 100B, 106`)**: `Body-Dense (0.930–1.000)` leads `Embodied-GeoNet (0.390–0.639)` under `sigma_noise = 0.50` (`NoiseAUC` vs. `SwapEdit` `rho = -0.854`).
- **Tabula-Rasa Multi-Task Soup Modularity (`Exp 105B`)**: Under Gate-3 solvability (`10/10`), `BIMT-3D (0.640)`, spectral `Dense-L1 (0.616)`, and `LowRank-SoftCone (0.574)` exceed `GeoNet-C2F (0.423)`.
- **Small Specialist Sheets (`M <= 4`) With Unconstrained Free Coordinates (`Exp 110B`)**: On `M=4`, `RouteLoRA_r1_Int4 (16 B)` beats free-coord `GeoLoRA6/12_Int4 (19/28 B)` — use rigid `SE3Int8Cartridge (10 B)` or `M >= 16` (`10 B` vs. `32 B`).
- **Linear-Only Raw-Embedding Erasure Without Adapter Training (`Exp 107`)**: Closed-form `LEACE` (`0.203–0.314`) leads raw linear probes; use `SpatialBottleneckEraser` (`Exp 112`) for **nonlinear 2L/3L-MLP re-probe resistance** and `0-backward()` excision.
- **High-Dim Recurrent Velocity MLPs Under Gradient-Only Switchboard Training (`Exp 109A`) & Bridge Zero-Label Phase Ambiguity (`Exp 111A`)**: Closed-loop velocity MLPs fail pre-registered C2F criteria (`0.590, 3/10`, whereas compact `WP48p` passes `0.921–0.942`); unstructured `Bridge48` deletion hits phase permutation ambiguity (`0.246–0.527`) without labeled probes.
- **Global Inputs, Fixed-Index Ports, Periodic Wide-Area Blackouts, & Single-Anchor Latent Relay (`Exp 44, 55A, 62A, 73, 75, 78, 86A–B`)**: Prefer `SetAttn`, `MLP`, `Procrustes`, or `DoW x ToD` historical means.
- **White-Box Security & Agent Guardrail Boundaries (`tnn_whitebox_security/`, Zenodo `10.5281/zenodo.25905993`)**: Do NOT use inter-layer `SE(3)` sandwich locks (100% norm-correlation permutation leak at `N_cal=16`), continuous analog phase locks where `ECC-Fuzzy-Extractor + AES-256` applies (`6.7%` vs. `24.8%` inversion), 3D keys for discrete known-ID revocation (`Block-CryptoSignMask` / `1D-Channel-Mask` match at `0 B` weight edit), external 1D/3D latent probes against white-box adaptive injection (`+98.0 pp` GCG gradient masking; `90.3–100%` worst ASR -> use `CaMeL` privilege masks or symmetric no-bypass `K=16` `TNN-Intent-Phase` circuits at `0.0%` BPDA-PGD & GCG), or pure-3D kinematics for multi-turn JSON Slow-Drift (`HighD-Step1-Anchor` dominates in-horizon `99.1%` vs. `0.2%`, and cumulative anchors must be turn-bounded against OOD benign horizon drift).

---

## 4. Detailed Specs & Repository Navigation

- **Unified Monograph Version 10 (Zenodo Concept DOI: `10.5281/zenodo.25128516`)**: `papers/Translate_Neural_Network_v10.pdf` (22 Parts, 112 Experiments)
- **Companion White-Box Security Paper (Zenodo Concept DOI: `10.5281/zenodo.25905993`)**: [`tnn_whitebox_security/README.md`](tnn_whitebox_security/README.md) (`tnn_whitebox_security/`, 5-seed `GPT-2` / `Qwen2.5-0.5B-Instruct` / `Phi-3-mini-4k-instruct` audits)
- **Detailed Package API Specification (Tier 2, `v0.9.0`)**:
  - [`packages/tnn_toolkit/AGENTS.md`](packages/tnn_toolkit/AGENTS.md)
  - [`packages/tnn_toolkit/llms.txt`](packages/tnn_toolkit/llms.txt)
  - [`packages/tnn_toolkit/README.md`](packages/tnn_toolkit/README.md)
- **Runnable CPU Quickstart Demos & Tests (27 offline tests)**:
  - [`packages/tnn_toolkit/examples/`](packages/tnn_toolkit/examples/) (`01..03_*.py`)
  - [`packages/tnn_toolkit/tests/`](packages/tnn_toolkit/tests/) (`pytest packages/tnn_toolkit/tests -q`)
- **Research Codebase & 5-Gate Audits (112 Experiments)**:
  - `experiments/`: Parts I–XIX + `Exp 86` reproducible scripts (`exp01`–`exp86`)
  - `sonnet_geonet/`: Part XX (`Exp 87–91`) & Parts XXI–XXII Definitive 5-Gate Suite (`results_v10_suite/`, `Exp 92–112`, `summary_v10_definitive_112.{json,md}`, `audit_v10_paper.py`)
  - `src/`, `results/`, `figures/` (`exp01`–`exp86`, `fig_v9_*`, all 15 `fig_v10_*`)
