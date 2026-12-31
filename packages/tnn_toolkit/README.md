# `tnn-toolkit` (`tnn_toolkit`)

Lightweight, self-contained PyTorch toolkit (`v0.9.0`) exposing the empirically verified white-box morphological circuits (`GeoNet`), 5-gate empirical sanity checks, `10 B/task` `O(1)` rigid `SE(3)` docking cartridges, blueprint-free zero-`backward()` CMA-ES self-healing, 3D spatial-bottleneck nonlinear concept erasure, SHA-256 bit-exact reversible `BFP16-Int16` weight ledgers, frozen-model `Exact-Delta` self-rescue / continuous-depth probes, and hardware fault shields from **Translate Neural Network (TNN) Unified Monograph Version 10** (22 Parts, 112 controlled multi-seed experiments; [Zenodo Concept DOI](https://doi.org/10.5281/zenodo.25128516)).

- **Core dependencies:** `torch>=2.1`, `numpy>=1.24` only (`transformers` optional via `[hf]`, `pytest` via `[dev]`).
- **AI-Agent Ready:** Includes [`AGENTS.md`](https://github.com/hafufu-stack/Translate-Neural-Network/blob/main/packages/tnn_toolkit/AGENTS.md), [`llms.txt`](https://github.com/hafufu-stack/Translate-Neural-Network/blob/main/packages/tnn_toolkit/llms.txt), `py.typed`, structured `.to_dict()` / `.to_json()` dataclass reports, `tnn_toolkit.manifest()`, and `python -m tnn_toolkit info --json`.
- **Source & Full 112-Experiment Repository:** [hafufu-stack/Translate-Neural-Network](https://github.com/hafufu-stack/Translate-Neural-Network) ([`packages/tnn_toolkit`](https://github.com/hafufu-stack/Translate-Neural-Network/tree/main/packages/tnn_toolkit))
- **Zero-Hype Policy:** Only audited mechanisms are exposed; every module documents exact empirical failure modes, negative constraints, and boundary conditions across Experiments 01–112.

---

## 3-Step Quickstart (Human & AI-Agent, CPU-Ready)

```bash
# Step 1: Install from PyPI
pip install tnn-toolkit

# Step 2: Inspect all 5 modules, API signatures, 5-Gate Protocol, and Boundary Law as JSON
python -m tnn_toolkit info --json

# Step 3: Run a minimal CPU white-box GeoNet demo (~5s; prints JSON + exports offline 3D HTML)
python -c "import torch; from tnn_toolkit.geonet import GeoNet, evaluate_dissociation; x=torch.cartesian_prod(*[torch.arange(2)]*4); y=torch.stack([x[:,0]^x[:,1], x[:,2]^x[:,3]],1); m=GeoNet(20,14,4,4,2,2,boundary='sphere'); m.fit_task(x,y,steps=450,lr=2e-2,lam=0.04,batch_size=16,seed=101); print(evaluate_dissociation(m,x,y,k=2,n_perm=40).to_json())"
```

From a cloned repository, Step 3 can also be run directly via the bundled demo script:

```bash
python packages/tnn_toolkit/examples/01_geonet_whitebox_demo.py
```

### Alternative Installation Options

```bash
# Optional extras (HuggingFace / pytest)
pip install "tnn-toolkit[hf]"
pip install "tnn-toolkit[dev]"

# Install directly from GitHub subdirectory
pip install "git+https://github.com/hafufu-stack/Translate-Neural-Network.git#subdirectory=packages/tnn_toolkit"

# Local editable offline install from a cloned repository
python -m pip install --no-build-isolation --no-deps -e packages/tnn_toolkit
```

---

## 5-Line Recipes

### 1. Five-Gate Empirical Sanity & Pre-Registered Criteria (`tnn_toolkit.sanity`)
```python
import torch
from tnn_toolkit.sanity import (
    PlacedPriorLedger, check_input_blind_margin, check_zero_intervention_identity,
    check_control_solvability, check_perturbation_symmetry, check_storage_prior_symmetry,
    evaluate_preregistered_criterion,
)

g1 = check_input_blind_margin(preds, targets, train_targets=y_train, min_acc=0.95)
g2 = check_zero_intervention_identity(lambda: model(x), lambda: model(x, alive=torch.ones(model.n_elements)))
g3 = check_control_solvability(control_seed_accs, min_acc=0.95)
g4 = check_perturbation_symmetry({"geo": {"has_task_observation": True, "perturbed_target": "shared_physical_state"}, "ctrl": {"has_task_observation": True, "perturbed_target": "shared_physical_state"}})
g5 = check_storage_prior_symmetry({"geo": PlacedPriorLedger.from_counts("GeoSE3", 6, quantized_bytes=10, n_placed_coords_3d=16), "route": PlacedPriorLedger.from_counts("RouteLoRA", 28, quantized_bytes=32, n_placed_coords_3d=16)})
pr = evaluate_preregistered_criterion(seed_accs, threshold=0.95, min_pass_count=8, criterion_name="C2_Solve")
assert g1.passed and g2.passed and g3.passed and g4.passed and g5.passed and pr.passed
```

### 2. Distance-Only White-Box `GeoNet` & `CoarseToFineSchedule` (`tnn_toolkit.geonet`)
```python
from tnn_toolkit.geonet import CoarseToFineSchedule, GeoNet, evaluate_dissociation, export_3d_html

sched = CoarseToFineSchedule(sigma_start=2.0, sigma_end=0.6, anneal_fraction=0.70)
net = GeoNet(n_elements=32, d_hidden=16, n_inputs=4, n_outputs=2, vocab_size=5, boundary="sphere")
net.fit_task(x_train, y_train, steps=1200, lam=0.03, seed=100)
ddi = evaluate_dissociation(net, x_train, y_train, k=2, min_acc=0.95)
export_3d_html(net, "geonet_circuit.html", cluster_labels=ddi.cluster_labels)
```

### 3. `O(1)` 10-Byte `SE(3)` Cartridges, Blueprint-Free CMA-ES Healing & Nonlinear Erasure (`tnn_toolkit.geonet`)
```python
from tnn_toolkit.geonet import BlueprintFreeCMAESHealer, SE3Int8Cartridge, SpatialBottleneckEraser

cart = SE3Int8Cartridge.from_pose(translation=[1.2, -0.8, 0.4], axis_angle=[0.2, -0.4, 0.7], module=net)
assert len(cart.to_bytes()) == 10 and cart.verify_zero_weight_drift(net)  # 0.0000% SHA-256 weight drift
heal_rep = BlueprintFreeCMAESHealer(generations=35, popsize=24).heal(net, alive_mask, x_probe, y_probe)
eraser = SpatialBottleneckEraser(d_in=768, n_elements=32, d_hidden=32, n_classes=4)
eraser.fit_bottleneck(x_tr, y_erase_tr, y_keep_tr, steps=600, use_hsic=True)
cid, n_p = eraser.localize_concept_4pct(x_val, y_erase_val, y_keep_val)
erase_rep = eraser.excise_concept(cid, x_eval=x_te, y_erase_eval=y_erase_te, y_keep_eval=y_keep_te, probe_count=n_p)
```

### 4. Bit-Exact SHA-256 Reversible `BFP16-Int16` Weight Ledger (`tnn_toolkit.ledger`)
```python
import torch.nn as nn
from tnn_toolkit.ledger import BFP16LinearLedger

ledger = BFP16LinearLedger(nn.Linear(64, 64), block_size=256, headroom_factor=2.0)
ledger.bake_patch("p1", delta_w1, nullspace_basis=u_protected)
ledger.bake_patch("p2", delta_w2, nullspace_basis=u_protected)
ledger.unbake_patch("p1"); ledger.unbake_patch("p2")  # arbitrary order!
assert ledger.verify_rollback_sha256().sha256_match
```

### 5. Frozen-Model Self-Rescue & Do-No-Harm Hardware Shields (`tnn_toolkit.rescue`, `tnn_toolkit.shield`)
```python
from tnn_toolkit.rescue import ContinuousDepthProbe, ExactDeltaHook, diagnose_layer_deficits
from tnn_toolkit.shield import BFP16MemoryShield, LiquidRepairGuard

guard = LiquidRepairGuard(n_units=32)
guard.fit(clean_val_traces)                      # clean-only calibration; enforces Exp 86C shift order
repaired = guard.repair(test_traces)             # Gate-2 diff == 0.0 on clean traces
shield = BFP16MemoryShield.from_module(model, block_size=256, mode="bfp16_tmr_msb4")
report = shield.inject_bit_flips(hazard="mcu4", rate=1e-4, seed=0)
```

---

## Correspondence with TNN Unified Monograph Version 10 (112 Experiments)

| Toolkit Module | Monograph v10 Sections & Experiments | Primary Verified Capability | Documented Engineering Limit / Negative Constraint |
| :--- | :--- | :--- | :--- |
| `tnn_toolkit.sanity` | Parts XIX–XXII (`Exp 82–112`) & `Exp 86` | Automated Gates 1–5 (input-blind margin, `<=1e-5` null identity, control solvability, info/perturbation symmetry, storage & placed-prior symmetry forbidding bare `"0 B prior"`) + pre-registered `>= k/n` evaluator. | Sanity gate only; pair with paired multi-seed Wilcoxon / Holm–Bonferroni / TOST tests. |
| `tnn_toolkit.geonet` | Parts XIX–XXII (`Exp 82–85, 92, 96B, 97, 109–112`) | Distance-only white-box circuits (`DDI=0.724`, `DDI_3=0.652`), C2F schedule (`0.443 -> 0.921` on `WP48p`, `Exp 109B`), `10 B/task` `O(1)` `SE3Int8Cartridge` (`1.000` on `M=4,16`, `Exp 110`), `50/50` zero-`backward()` `BlueprintFreeCMAESHealer` (`Exp 111`), and `SpatialBottleneckEraser` (`symmetric_rbf_nhsic`, beating `LEACE` against 2L/3L-MLP attackers on `gpt2`, `Qwen2.5-0.5B`, and `UCI-HAR`, `Exp 112`). | **Pareto Cost (`Exp 106`):** Zero-grad editability trades off against coordinate-noise sensitivity (`rho = -0.854`). **Regime III (`Exp 100A`):** Random lookup tables favor `Weight-LoRA` (`0.916 vs 0.339`). **Soup (`Exp 105B`):** Tabula-rasa 4-task soup modularity favors `BIMT-3D` / spectral `Dense-L1`. **Small Sheets (`Exp 110`):** On `M=4`, `RouteLoRA` (`16 B`) beats free-coord `GeoLoRA6/12` (`19/28 B`), though `SE3Int8` (`10 B`) still leads. |
| `tnn_toolkit.ledger` | Part XVIII (`Exp 80`) | Block-256 shared-exponent `BFP16-Int16` ledger: zero runtime hook latency and algebraic `0.0000%` arbitrary-order un-bake corruption (`SHA-256 MATCH`). | Always-on ungated baking shifts out-of-domain general-prose PPL (`+16.16` across 10 patches); use `ExactDeltaHook` with `HGv4DomainGate` for multi-domain chat. |
| `tnn_toolkit.rescue` | Parts XVII–XVIII (`Exp 73, 74, 78, 79`) | 4-type deficit diagnosis, donor-free Type-2 self-unsuppression (`6.7% -> 38.3%`), fluency-safe Exact-Delta (`Delta PPL=+0.0335`), and `4.24x` faster continuous-depth migration `z in [0, L-1]`. | On fixed-layer single-anchor relay (`Exp 78`), linear `Procrustes` matches or slightly leads 3D maps; cross-tokenizer multi-subword free-gen has a lexical ceiling. |
| `tnn_toolkit.shield` | Parts XIII, XV & `Exp 86C` (`Exp 57, 63, 66A`) | `LiquidRepairGuard (HGv4)` Do-No-Harm non-regression + in-range `Stealth50` gains (`+5.69 pt` HAR, `-0.4108 BPB` WT2) with `Exp 86C` shift-order guard; `BFP16-TMR+MSB4` (`+3.71%` vs. `16-bit`, `0` NaN on `MCU-2/4`). | On intact/unseen faults, `HGv4` gives Do-No-Harm parity with `D0`/`Ranger` (not unseen-fault rescue). When sensor dropout patterns are known pre-training, channel dropout leads (`Exp 38`). |

---

## Honest Applicability Guide (Unified Spatial Boundary Law & Negative Constraints)

- **Use continuous spatial coordinates when:**
  1. **Boundary A (`Exp 64, 86A`):** Physical sensors drift continuously in space with frozen weights (`384B` updates), or you want same-checkpoint spatial variance compression.
  2. **Boundary B (`Exp 79`):** Searching intervention depths smoothly along an ANN's authentic layer axis `z in [0, L-1]` via `ContinuousDepthProbe`.
  3. **Boundary C & D (`Parts XIX–XXII, Exp 82–112`):** Building readable, zero-gradient editable white-box `GeoNet` circuits, `O(1)` `10 B/task` rigid `SE(3)` docking cartridges across growing `M`-specialist sheets, blueprint-free zero-`backward()` CMA-ES crater healing, or 3D spatial-bottleneck nonlinear concept excision.
- **Do NOT use spatial coordinates when (Verified Negative Constraints):**
  - Synthesizing unstructured non-spatial random truth tables (`Exp 100A Regime III`: `Weight-LoRA 0.916` beats `GeoPos 0.339`).
  - Operating under severe shared physical coordinate noise without redundant wires (`Exp 100B, 106`: `Body-Dense-XYZ 1.000` vs. `GeoNet 0.451–0.639`, Pareto `rho = -0.854`).
  - Training end-to-end tabula-rasa multi-task soup purely for post-hoc DDI (`Exp 105B`: `BIMT-3D 0.640` and spectral `Dense-L1 0.616` exceed `GeoNet-C2F 0.423`).
  - Facing global observations, fixed-index ports, periodic wide-area urban blackouts (`DoW x ToD` historical mean leads, `Exp 86B`), or fixed-layer abstract LLM routing (`SetAttn`, `MLP`, `Procrustes`, or linear-only `LEACE` lead).

## Examples & Tests

Browse runnable scripts on GitHub ([`examples/`](https://github.com/hafufu-stack/Translate-Neural-Network/tree/main/packages/tnn_toolkit/examples), [`tests/`](https://github.com/hafufu-stack/Translate-Neural-Network/tree/main/packages/tnn_toolkit/tests)):
- [`01_geonet_whitebox_demo.py`](https://github.com/hafufu-stack/Translate-Neural-Network/blob/main/packages/tnn_toolkit/examples/01_geonet_whitebox_demo.py) — CPU `GeoNet(boundary="sphere")`, Gate 1 & 2, DDI JSON summary, and offline 3D HTML viewer
- [`02_reversible_bfp16_ledger_demo.py`](https://github.com/hafufu-stack/Translate-Neural-Network/blob/main/packages/tnn_toolkit/examples/02_reversible_bfp16_ledger_demo.py) — 5-patch random-order un-bake SHA-256 verification vs. FP16 rounding drift
- [`03_type2_self_rescue_and_shield_demo.py`](https://github.com/hafufu-stack/Translate-Neural-Network/blob/main/packages/tnn_toolkit/examples/03_type2_self_rescue_and_shield_demo.py) — Type-2 output-suppression self-rescue, continuous-depth probe, and hardware shields

```bash
python packages/tnn_toolkit/examples/01_geonet_whitebox_demo.py
python packages/tnn_toolkit/examples/02_reversible_bfp16_ledger_demo.py
python packages/tnn_toolkit/examples/03_type2_self_rescue_and_shield_demo.py
pytest packages/tnn_toolkit/tests -q
```
