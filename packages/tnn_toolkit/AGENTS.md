# tnn-toolkit Agent Specification (`AGENTS.md`)

Single-file reference for AI coding agents using `tnn_toolkit` (`v0.9.0`, TNN Unified Monograph Version 10, 22 Parts, 112 controlled experiments, DOI: `https://doi.org/10.5281/zenodo.25128516`).
Run `python -m tnn_toolkit info --json` or `tnn_toolkit.manifest()` for runtime JSON discovery.
Core dependencies: `torch>=2.1`, `numpy>=1.24` (CPU/GPU, 100% offline). All report objects inherit `SerializableReport` (`.to_dict()`, `.to_json()`).

---

## 1. Decision Tree & Negative Constraints (When to Use vs. Avoid 3D Coordinates)

1. **Enforce all Five Empirical Sanity Gates (`tnn_toolkit.sanity`) on every benchmark**:
   - **Gate 1 (`check_input_blind_margin`)**: Beat chance, majority class, global mean, and periodic bucket historical mean (`group_ids`). Exclude `min_acc < 0.95` unsolved seeds before geometric claims.
   - **Gate 2 (`check_zero_intervention_identity`)**: Assert null intervention reproduces intact output (`max_abs_diff <= 1e-5`).
   - **Gate 3 (`check_control_solvability`)**: Assert every compared baseline solves the clean task (`>= 0.95`) without artificial handicaps (e.g. dead-ReLU collapse or fixed-position signal cutoff).
   - **Gate 4 (`check_perturbation_symmetry`)**: Give all models equal task-necessary observations and perturb ONLY shared physical states (`"shared_physical_state"`), never an auxiliary bus.
   - **Gate 5 (`PlacedPriorLedger`, `check_storage_prior_symmetry`)**: Enforce symmetric per-task cartridge storage & Task-ID rules, exact quantized header+payload byte counts, and explicit placed-prior disclosure. **Never write bare `"0 B prior"`** — always write `"0 B placed coordinate prior (with geometric steric-repulsion inductive bias)"`.
   - **Pre-Registration (`evaluate_preregistered_criterion`)**: Lock `>= k/n` seed thresholds (e.g., `>= 8/10`) before execution.
2. **Need 4%-probe circuit legibility, `O(1)` 10B continual docking, blueprint-free zero-grad crater healing, or nonlinear concept erasure?**
   - YES -> Use `tnn_toolkit.geonet` (`GeoNet`, `CoarseToFineSchedule`, `SE3Int8Cartridge`, `Int4CoordCartridge`, `BlueprintFreeCMAESHealer`, `SpatialBottleneckEraser`).
   - **Explicit Negative Constraints (Do NOT use `GeoNet` / 3D coordinates here)**:
     * **Unstructured non-spatial random lookup tables (`Exp 100A Regime III`)**: `Weight-LoRA` (`0.916`) crushes position-only `GeoLoRA` (`0.339, p=0.001953`).
     * **High shared coordinate noise (`Exp 100B, 106`)**: Distance-only 3D coupling trades noise robustness for zero-gradient surgical editability (`NoiseAUC` vs `SwapEdit` Spearman `rho = -0.854, p = 0.0008`).
     * **Tabula-rasa multi-task soup modularity (`Exp 105B`)**: Once Gate 3 holds (`10/10`), `BIMT-3D` (`DDI4=0.640`), spectral `Dense-L1` (`0.616`), and `LowRank-SoftCone` (`0.574`) exceed `GeoNet-C2F` (`0.423`).
     * **Small specialist sheets (`M <= 4`) with unconstrained free coords (`Exp 110B`)**: On `M=4`, `RouteLoRA_r1_Int4` (`16 B`) is smaller than free-coord `GeoLoRA6/12_Int4` (`19/28 B`); use rigid `SE3Int8Cartridge` (`10 B/task` `O(1)`) or scale to `M >= 16` (`10 B` vs `32 B`).
     * **Linear-only raw-embedding erasure without adapter training (`Exp 107`)**: Closed-form `LEACE` leads raw linear re-probes (`0.203–0.314`); use `SpatialBottleneckEraser` (`Exp 112`) specifically when **nonlinear 2L/3L-MLP re-probe resistance** (`0.258–0.503` vs `LEACE 0.395–0.813`) and `0-backward()` runtime excision are required.
3. **Need to diagnose, depth-search, or patch a frozen layered PyTorch/HF model?**
   - Run `rescue.diagnose_layer_deficits(...)`. Use `rescue.ExactDeltaHook` (with `use_domain_gate=True` to keep general-prose `Delta PPL ~ 0`), `rescue.ContinuousDepthProbe` along authentic layer depth `z in [0, L-1]` (`4.24x` faster, Boundary B), or `ledger.BFP16LinearLedger` for zero-hook GEMM speed with `0.0000%` SHA-256 arbitrary-order rollback (single-domain; ungated baking shifts general PPL). On fixed-layer single-anchor relay (`Exp 78`), linear `Procrustes` matches or slightly leads 3D maps.
4. **Need runtime activation or SRAM bit-flip fault protection?**
   - In-range `Stealth50` activation corruption -> `shield.LiquidRepairGuard` (Do-No-Harm parity on intact/unseen faults, `Exp 86C`; never pre-shift `h_t` into `history[:, 0]`).
   - Physical SRAM weight `SEU` + spatial `MCU-2/4` bursts -> `shield.BFP16MemoryShield(..., mode="bfp16_tmr_msb4")` (`+3.71%` overhead vs 16-bit, `0` NaN/Inf).
   - Periodic urban blackouts (`Exp 86B`) or known pre-training channel dropout (`Exp 38`) -> Use `DoW x ToD` historical mean or training-time channel dropout instead of 3D coordinates.

---

## 2. Public API Reference (`v0.9.0`)

### 1. `tnn_toolkit.sanity`
- `check_input_blind_margin(preds, targets, train_targets=None, min_acc=0.95, task_type="classification"|"regression", num_classes=None, group_ids=None, train_group_ids=None, min_margin=1e-4) -> InputBlindReport`
- `check_zero_intervention_identity(fn_intact, fn_intervened_null, atol=1e-5, raise_on_fail=False) -> ZeroInterventionReport`
- `check_control_solvability(control_acc, min_acc=0.95, min_solved_fraction=0.5) -> ControlSolvabilityReport`
- `check_perturbation_symmetry(models_spec, require_equal_info=True, require_shared_perturbation=True, raise_on_fail=False) -> PerturbationSymmetryReport`
- `PlacedPriorLedger.from_counts(method_name, n_cartridge_floats, quantized_bytes=None, n_placed_coords_3d=0, inductive_bias=None, allows_per_task_cartridge=True, task_id_mode="task_id_known", reference_only=False) -> PlacedPriorLedger`
- `check_storage_prior_symmetry(methods_spec, require_symmetric_cartridge_storage=True, require_placed_prior_disclosed=True, raise_on_fail=False) -> StoragePriorSymmetryReport`
- `evaluate_preregistered_criterion(seed_scores, threshold, min_pass_count=8, higher_is_better=True, criterion_name="", raise_on_fail=False) -> PreRegisteredCriterionReport`

### 2. `tnn_toolkit.geonet`
- `GeoNet(n_elements=32, d_hidden=16, t_steps=5, n_inputs=4, n_outputs=2, vocab_size=5, sigma=0.6, r_min=0.35, box=1.5, boundary="box"|"sphere"|"periodic", frozen_geometry=False)` -> `forward(x: [B, n_in], alive: [N]?) -> [B, n_out, P]`
- `DynamicGeoNet(mode="pure_geometric"|"dual_mobile"|"static_control", n_elements=24, d_hidden=16, t_steps=5, n_inputs=4, n_contexts=2, vocab_size=5, boundary="box"|"sphere"|"periodic")` -> `forward(x, context=None, trajectory_override=None) -> [B, P]`
- `CoarseToFineSchedule(sigma_start=2.0, sigma_end=0.6, anneal_fraction=0.70, tau_start=1.8, tau_end=0.05, soft_phase_fraction=0.60, mode="geometric"|"linear")`: `.sigma_at(step, total)`, `.tau_at(step, total)`, `.plug_mode_at(step, total, eval_mode=False)` (`"soft" -> "det_st" -> "hard"`).
- `SE3Int8Cartridge`: `.from_pose(translation [3], axis_angle [3], module=None)`, `.fit_rigid_dock(loss_fn, base_pos, base_qout, steps=250, lr=3e-2, module=None)`, `.to_bytes()` (**exact `10` bytes**), `.from_bytes(payload, reference_weight_sha256=None)`, `.apply_pair(base_pos, base_qout)`, `.verify_zero_weight_drift(module)`.
- `Int4CoordCartridge`: `.from_tensors(tensors, module=None)`, `.to_bytes()` (`ceil(N/2)+8` bytes: `21p -> 19 B`, `39p -> 28 B`), `.from_bytes(payload, shapes, ...)`, `.dequantize()`, `.verify_zero_weight_drift(module)`.
- `BlueprintFreeCMAESHealer(generations=45, popsize=32, sigma0=0.45, cma_variant="full"|"sep", r_min=0.30, repulsion_weight=0.15, seed=0)`: `.heal(model, alive: [N], x_probe, y_probe=None|[B,T], x_eval=None, y_eval=None) -> CMAESHealingReport` (`0 backward()`, `0` springs, `0` blueprint, `0.0000%` SHA-256 weight drift).
- `symmetric_rbf_nhsic(r0: [B, D], r1: [B, D], bandwidths=(0.5, 1.0, 2.0)) -> (nhsic, xcov)`
- `SpatialBottleneckEraser(d_in, n_elements=32, d_hidden=32, n_in_ports=8, t_steps=4, n_classes=4, sigma_eval=0.55)`: `.fit_bottleneck(x_tr, y_erase_tr, y_keep_tr, steps=600, use_hsic=True)`, `.localize_concept_4pct(x_val, y_erase_val, y_keep_val) -> (cid, n_probes)`, `.excise_concept(cid, shift_distance=20.0, ...) -> SpatialErasureReport` (`0 backward()`, `0.0000%` weight drift), `.export_features(x) -> [B, 2*D]`, `.reset_excision()`.
- `evaluate_dissociation`, `voronoi_pathway_ablation`, `patch_trajectory`, `interchange_intervention`, `export_3d_html`, `rodrigues_so3`, `compute_neural_weight_sha256`.

### 3. `tnn_toolkit.ledger`
- `BFP16LinearLedger(linear_layer, block_size=256, headroom_factor=2.0, strict_headroom=True)`: `.bake_patch(patch_id, delta_w, nullspace_basis=None)`, `.unbake_patch(patch_id)`, `.verify_rollback_sha256() -> LedgerRollbackReport`.
- `measure_naive_fp16_merge_drift(base_weight, deltas, unbake_order=None) -> dict`.

### 4. `tnn_toolkit.rescue`
- `diagnose_layer_deficits(layers, model_forward_fn, x_train, y_train, x_eval, y_eval, num_classes=None, anchor_index=-1) -> LayerDeficitReport`
- `build_orthonormal_basis(h_train, y_train=None, rank=16) -> (U, max_ortho_err)`
- `ExactDeltaHook(d_source, d_target, rank=16, target_layer=-1, source_layer=None, anchor_index=-1, use_domain_gate=True)`
- `ContinuousDepthProbe(d_model, n_layers, mode="single_depth"|"dual_wormhole", n_tiles=1, rank=16, sigma_z=None)`

### 5. `tnn_toolkit.shield`
- `LiquidRepairGuard(n_units, residual_sigma_mult=3.5, history_len=4)`: `.fit(clean_traces)`, `.repair(x_seq, return_report=False)`, `.step(h_t)`, `.step_with_history(h_t, history, step_idx=0, check_history_order=True)`.
- `BFP16MemoryShield.from_module(model, block_size=256, mode="bfp16_tmr_msb4")` / `.from_tensor(...)`: `.footprint_bytes()`, `.inject_bit_flips(hazard="seu"|"mcu2"|"mcu4", rate=1e-4, seed=0)`, `.verify_deterministic_single_bit_recovery()`, `.restore()`.
