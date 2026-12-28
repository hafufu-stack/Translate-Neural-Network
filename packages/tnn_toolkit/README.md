# `tnn-toolkit` (`tnn_toolkit`)

Lightweight, self-contained PyTorch toolkit (`v0.8.1`) exposing the empirically verified white-box morphological circuits (`GeoNet`), SHA-256 bit-exact reversible `BFP16-Int16` weight ledgers, frozen-model `Exact-Delta` self-rescue / continuous-depth probes, and hardware fault shields from **Translate Neural Network (TNN) Monograph Version 8** ([Zenodo Concept DOI](https://doi.org/10.5281/zenodo.25128516)).

- **Core dependencies:** `torch>=2.1`, `numpy>=1.24` only (`transformers` optional via `[hf]`, `pytest` via `[dev]`).
- **AI-Agent Ready:** Includes [`AGENTS.md`](https://github.com/hafufu-stack/Translate-Neural-Network/blob/main/packages/tnn_toolkit/AGENTS.md), [`llms.txt`](https://github.com/hafufu-stack/Translate-Neural-Network/blob/main/packages/tnn_toolkit/llms.txt), `py.typed`, structured `.to_dict()` / `.to_json()` dataclass reports, `tnn_toolkit.manifest()`, and `python -m tnn_toolkit info --json`.
- **Source & Full 86-Experiment Repository:** [hafufu-stack/Translate-Neural-Network](https://github.com/hafufu-stack/Translate-Neural-Network) ([`packages/tnn_toolkit`](https://github.com/hafufu-stack/Translate-Neural-Network/tree/main/packages/tnn_toolkit))
- **Zero-Hype Policy:** Only V8-verified mechanisms are exposed; every module documents exact empirical failure modes and boundary conditions from Experiments 01–86.

---

## 3-Step Quickstart (Human & AI-Agent, CPU-Ready)

```bash
# Step 1: Install from PyPI
pip install tnn-toolkit

# Step 2: Inspect all 5 modules, API signatures, and Three-Boundary Law as JSON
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
python -m pip install --no-build-isolation --no-deps -e "packages/tnn_toolkit[dev]"
```

---

## 5-Line Recipes

### 1. Three-Gate Empirical Sanity Audit (`tnn_toolkit.sanity`)
```python
import torch
from tnn_toolkit.sanity import check_input_blind_margin, check_zero_intervention_identity, check_control_solvability

g1 = check_input_blind_margin(preds, targets, train_targets=y_train, task_type="regression", group_ids=eval_buckets, train_group_ids=train_buckets)
g2 = check_zero_intervention_identity(lambda: model(x), lambda: model(x, alive=torch.ones(model.n_elements)))
g3 = check_control_solvability(control_seed_accs, min_acc=0.95)
assert g1.passed and g2.passed and g3.passed
```

### 2. Distance-Only White-Box `GeoNet` with Sphere / Periodic Boundary (`tnn_toolkit.geonet`)
```python
from tnn_toolkit.geonet import GeoNet, evaluate_dissociation, voronoi_pathway_ablation, export_3d_html

net = GeoNet(n_elements=32, d_hidden=16, n_inputs=4, n_outputs=2, vocab_size=5, boundary="sphere")
net.fit_task(x_train, y_train, steps=1200, lam=0.03, seed=100)
ddi = evaluate_dissociation(net, x_train, y_train, k=2, min_acc=0.95)
export_3d_html(net, "geonet_circuit.html", cluster_labels=ddi.cluster_labels)
```

### 3. Bit-Exact SHA-256 Reversible `BFP16-Int16` Weight Ledger (`tnn_toolkit.ledger`)
```python
import torch.nn as nn
from tnn_toolkit.ledger import BFP16LinearLedger

ledger = BFP16LinearLedger(nn.Linear(64, 64), block_size=256, headroom_factor=2.0)
ledger.bake_patch("p1", delta_w1, nullspace_basis=u_protected)
ledger.bake_patch("p2", delta_w2, nullspace_basis=u_protected)
ledger.unbake_patch("p1"); ledger.unbake_patch("p2")  # arbitrary order!
assert ledger.verify_rollback_sha256().sha256_match
```

### 4. Frozen-Model Type-2 Self-Rescue & Continuous-Depth Search (`tnn_toolkit.rescue`)
```python
from tnn_toolkit.rescue import diagnose_layer_deficits, ExactDeltaHook, ContinuousDepthProbe

diag = diagnose_layer_deficits(model.layers, model, x_tr, y_tr, x_ev, y_ev)
hook = ExactDeltaHook(d_source=d, d_target=d, rank=8, source_layer=diag.peak_layer, target_layer=-1)
probe = ContinuousDepthProbe(d_model=d, n_layers=len(model.layers), mode="dual_wormhole")
with probe.attached(model.layers):
    logits = model(x_ev)
```

### 5. Do-No-Harm `LiquidRepairGuard (HGv4)` & `BFP16-TMR+MSB4` SRAM Shield (`tnn_toolkit.shield`)
```python
from tnn_toolkit.shield import LiquidRepairGuard, BFP16MemoryShield

guard = LiquidRepairGuard(n_units=32)
guard.fit(clean_val_traces)                      # clean-only calibration; enforces Exp 86C shift order
repaired = guard.repair(test_traces)             # Gate-2 diff == 0.0 on clean traces
shield = BFP16MemoryShield.from_module(model, block_size=256, mode="bfp16_tmr_msb4")
report = shield.inject_bit_flips(hazard="mcu4", rate=1e-4, seed=0)
```

---

## Correspondence with TNN Monograph Version 8

| Toolkit Module | Monograph v8 Section & Experiments | Primary Verified Capability | Documented Engineering Limit |
| :--- | :--- | :--- | :--- |
| `tnn_toolkit.sanity` | Part XIX (`Exp 82–85`) & `Exp 86` | Automated Gate 1 (input-blind / periodic mean + unsolved split), Gate 2 (`atol<=1e-5` null identity), Gate 3 (control solvability). | Sanity gate only; pair with paired multi-seed Holm–Bonferroni / TOST tests. |
| `tnn_toolkit.geonet` | Part XIX (`Exp 82–85`) | Strictly distance-only white-box circuits (`DDI=0.724`, `DDI_3=0.652`), Voronoi confluence bridge (`0.761` selectivity, `0.0%` collateral), dynamic trajectory swap (`88.8%–100.0%`), `box`/`sphere`/`periodic` boundaries, zero-CDN 3D HTML. | Static `M3` matches `M2` on intact accuracy & wiring cost; Moran's I has `~40%` false positives on `shared` controls (kept reference-only). |
| `tnn_toolkit.ledger` | Part XVIII (`Exp 80`) | Block-256 shared-exponent `BFP16-Int16` ledger: zero runtime hook latency and algebraic `0.0000%` arbitrary-order un-bake corruption (`SHA-256 MATCH`). | Always-on ungated baking shifts out-of-domain general-prose PPL (`+16.16` across 10 patches); use `ExactDeltaHook` with `HGv4DomainGate` for multi-domain chat. |
| `tnn_toolkit.rescue` | Parts XVII–XVIII (`Exp 73, 74, 78, 79`) | 4-type deficit diagnosis, donor-free Type-2 self-unsuppression (`6.7% -> 38.3%`), fluency-safe Exact-Delta (`Delta PPL=+0.0335`), and `4.24x` faster continuous-depth migration `z in [0, L-1]`. | On fixed-layer single-anchor relay (`Exp 78`), linear `Procrustes` matches or slightly leads 3D maps; cross-tokenizer multi-subword free-gen has a lexical ceiling. |
| `tnn_toolkit.shield` | Parts XIII, XV & `Exp 86C` (`Exp 57, 63, 66A`) | `LiquidRepairGuard (HGv4)` Do-No-Harm non-regression + in-range `Stealth50` gains (`+5.69 pt` HAR, `-0.4108 BPB` WT2) with `Exp 86C` shift-order guard; `BFP16-TMR+MSB4` (`+3.71%` vs. `16-bit`, `0` NaN on `MCU-2/4`). | On intact/unseen faults, `HGv4` gives Do-No-Harm parity with `D0`/`Ranger` (not unseen-fault rescue). When sensor dropout patterns are known pre-training, channel dropout leads (`Exp 38`). |

---

## Honest Applicability Guide (Three-Boundary Law of Spatial Coordinates)

- **Use continuous spatial coordinates when:**
  1. **Boundary A (`Exp 64, 86A`):** Physical sensors drift continuously in space with frozen weights (`384B` updates), or you want same-checkpoint spatial variance compression.
  2. **Boundary B (`Exp 79`):** Searching intervention depths smoothly along an ANN's authentic layer axis `z in [0, L-1]` via `ContinuousDepthProbe`.
  3. **Boundary C (`Part XIX, Exp 82–85`):** Building strictly distance-only white-box `GeoNet` / `DynamicGeoNet` circuits where geometry itself is the causal routing graph.
- **Prefer coordinate-free baselines (`SetAttn`, `MLP`, `Procrustes`) or historical means when:**
  - Inputs are globally observed or ports are fixed-index (`Exp 44, 55A, 62A, 86A`).
  - Facing periodic wide-area sensor blackouts where a training-set `DoW x ToD` historical mean dominates (`Exp 86B`).
  - Routing or relaying fixed-layer abstract LLM hidden states (`Exp 73, 75, 78`).

## Examples & Tests

Browse runnable scripts on GitHub ([`examples/`](https://github.com/hafufu-stack/Translate-Neural-Network/tree/main/packages/tnn_toolkit/examples), [`tests/`](https://github.com/hafufu-stack/Translate-Neural-Network/tree/main/packages/tnn_toolkit/tests)):
- [`01_geonet_whitebox_demo.py`](https://github.com/hafufu-stack/Translate-Neural-Network/blob/main/packages/tnn_toolkit/examples/01_geonet_whitebox_demo.py) — CPU `GeoNet(boundary="sphere")`, Gate 1 & 2, DDI JSON summary, and offline 3D HTML viewer
- [`02_reversible_bfp16_ledger_demo.py`](https://github.com/hafufu-stack/Translate-Neural-Network/blob/main/packages/tnn_toolkit/examples/02_reversible_bfp16_ledger_demo.py) — 5-patch random-order un-bake SHA-256 verification vs. FP16 rounding drift
- [`03_type2_self_rescue_and_shield_demo.py`](https://github.com/hafufu-stack/Translate-Neural-Network/blob/main/packages/tnn_toolkit/examples/03_type2_self_rescue_and_shield_demo.py) — Type-2 output-suppression self-rescue, continuous-depth probe, and hardware shields

```bash
python packages/tnn_toolkit/examples/01_geonet_whitebox_demo.py
python packages/tnn_toolkit/examples/02_reversible_bfp16_ledger_demo.py
python packages/tnn_toolkit/examples/03_type2_self_rescue_and_shield_demo.py
pytest packages/tnn_toolkit/tests
```
