# tnn-toolkit Agent Specification (`AGENTS.md`)

Single-file reference for AI coding agents using `tnn_toolkit` (v0.8.1, TNN Monograph v8).
Run `python -m tnn_toolkit info --json` or `tnn_toolkit.manifest()` for runtime JSON discovery.
Core dependencies: `torch>=2.1`, `numpy>=1.24` (CPU/GPU, 100% offline). All report objects inherit `SerializableReport` (`.to_dict()`, `.to_json()`).

---

## Decision Tree: When to Use `tnn_toolkit` vs. Non-Spatial Baselines

Follow the **Unified Three-Boundary Law of Spatial Coordinates** (Monograph v8, Exp 01-86):

1. **Always start every experiment with `tnn_toolkit.sanity`**:
   - Gate 1 (`check_input_blind_margin`): Beat chance, majority class, global mean, AND periodic bucket historical mean (`group_ids`). Exclude `min_acc < 0.95` unsolved seeds from geometric summaries.
   - Gate 2 (`check_zero_intervention_identity`): Assert null intervention reproduces intact output (`max_abs_diff <= 1e-5`).
   - Gate 3 (`check_control_solvability`): Assert negative/static controls solve the task without handicaps.
2. **Need white-box geometric interpretability, causal pathway ablation, or trajectory steering?**
   - YES -> Use `tnn_toolkit.geonet` (`GeoNet` / `DynamicGeoNet`). Content attention (`q^T k`) is banned by construction. Use `boundary="sphere"` or `"periodic"` to test interior separation without cube-wall degeneracy.
   - NO (need raw accuracy/throughput on standard tasks) -> Do NOT use `GeoNet`; static dense/Transformer/BIMT models match or lead intact accuracy.
3. **Need to diagnose or patch a frozen layered PyTorch/HF model?**
   - Step A: Run `rescue.diagnose_layer_deficits(...)`.
   - If `Type-2_OutputSuppressed`: Use `rescue.ExactDeltaHook(source_layer=peak, target_layer=-1)` (zero external donor) or `rescue.ContinuousDepthProbe(mode="dual_wormhole")` to learn `(z_read, z_write)` in `[0, L-1]` (Boundary B).
   - If multi-domain general prose fluency must stay intact (`Delta PPL ~ 0`): Keep `ExactDeltaHook` with calibrated `HGv4DomainGate` (`use_domain_gate=True`).
   - If single-domain zero-hook GEMM speed AND bit-exact arbitrary-order rollback are required: Use `ledger.BFP16LinearLedger` (`0.0000%` SHA-256 un-bake corruption; warn user that ungated always-on baking shifts general-prose PPL).
   - Note: For fixed-layer single-anchor latent relay (`Exp 78`), linear `Procrustes` matches or slightly leads 3D maps.
4. **Need runtime hardware/activation fault protection?**
   - In-range stealth activation corruption (`Stealth50`) on clean-trained models -> Use `shield.LiquidRepairGuard` (`fit(clean_traces)` then `repair()` or `step()`). Expect Do-No-Harm parity (not huge gains) on intact/unseen faults (`Exp 86C`). NEVER push `h_t` into `history[:, 0]` before calling `step_with_history`.
   - Known sensor blackout distributions prior to training -> Prefer training-time channel dropout (`Exp 38`).
   - Wide-area periodic sensor blackouts (e.g., traffic grids) -> First benchmark training-set `DoW x ToD` historical mean via `sanity.check_input_blind_margin(..., group_ids=...)` (`Exp 86B`).
   - Physical SRAM weight SEU + spatial `MCU-2`/`MCU-4` bursts -> Use `shield.BFP16MemoryShield(..., mode="bfp16_tmr_msb4")` (`+3.71%` vs. 16-bit, `0` NaN/Inf).
5. **Global inputs, discrete fixed-index ports, or abstract LLM routing?**
   - Do NOT add artificial 2D/3D coordinates for mean accuracy (`Exp 44, 55A, 62A, 75, 86A`); use coordinate-free `SetAttn` / `MLP` / symmetric deficit rebalancing.

---

## Public API Reference (Signatures, Shapes, Complexity)

### 1. `tnn_toolkit.sanity`
- `check_input_blind_margin(preds, targets, train_targets=None, min_acc=0.95, task_type="classification"|"regression", num_classes=None, group_ids=None, train_group_ids=None, min_margin=1e-4) -> InputBlindReport`
  - Classification shapes: `preds` `(N,)`, `(N,T)`, `(S,N,T)` ints or `(...,C)` logits; `targets` `(N,)` or `(N,T)`.
  - Regression shapes: `preds` `(N,...)` or `(S,N,...)`; `targets` `(N,...)`. Pass `group_ids` for periodic bucket mean `B0`.
- `check_zero_intervention_identity(fn_intact, fn_intervened_null, atol=1e-5, raise_on_fail=False) -> ZeroInterventionReport`
- `check_control_solvability(control_acc, min_acc=0.95, min_solved_fraction=0.5) -> ControlSolvabilityReport`

### 2. `tnn_toolkit.geonet`
- `GeoNet(n_elements=32, d_hidden=16, t_steps=5, n_inputs=4, n_outputs=2, vocab_size=5, sigma=0.6, r_min=0.35, box=1.5, boundary="box"|"sphere"|"periodic", frozen_geometry=False)`
  - `forward(x: [B, n_in], alive: [N]? = None, return_states=False) -> [B, n_out, P]`
  - `couplings() -> (K_ee [N,N], K_in [N,n_in], K_out [n_out,N])`, `geometry_penalty() -> (wire, repel)`, `project_boundary_()`, `fit_task(x, y, steps=1200, lr=1e-2, lam=0.03, batch_size=128, seed=0)`
  - Complexity: `O(T_MP * (N^2 * D + N * D^2))` per sample.
- `DynamicGeoNet(mode="pure_geometric"|"dual_mobile"|"static_control", n_elements=24, d_hidden=16, t_steps=5, n_inputs=4, n_contexts=2, vocab_size=5, sigma=0.6, r_min=0.35, box=1.5, boundary="box"|"sphere"|"periodic", step_scale=0.65, v_hidden=32)`
  - `compute_trajectories() -> [n_contexts, T, N, 3]`
  - `forward(x: [B, n_in], context: [B]? = None, alive: [N]? = None, trajectory_override: [C|B, T, N, 3]? = None, return_aux=False) -> [B, P]`
- `evaluate_dissociation(model, x, y, k=2, n_perm=200, min_acc=0.95, seed=0) -> DissociationReport`
  - Fields: `solved`, `ddi_solved` (`None` if unsolved), `effective_ddi_zero_unsolved`, `effective_ddi_measured`, `ddi_null_mean`, `p_perm`, `cluster_labels`, `morans_i_reference` (non-primary).
  - Helper: `aggregate_dissociation_reports(reports) -> dict`.
- `voronoi_pathway_ablation(model, x, y) -> VoronoiAblationReport` (`drop_matrix`, `pathway_selectivity`, `bridge_selectivity`, `dbds`).
- `patch_trajectory(model, x, source_trajectory, context=None, target_y_orig=None, target_y_patched=None) -> TrajectoryPatchReport` (`source_trajectory`: tensor `[C|B, T, N, 3]` or `"swap"` / `"freeze_t0"`).
- `interchange_intervention(model, x_base, x_source, element_indices, step="all", context_base=None, context_source=None) -> InterchangeReport`.
- `export_3d_html(model_or_trajectories, out_path, title=..., subtitle=..., cluster_labels=None) -> Path` (zero external CDN URLs).

### 3. `tnn_toolkit.ledger`
- `BFP16LinearLedger(linear_layer: nn.Linear, block_size=256, headroom_factor=2.0, strict_headroom=True)`
  - `bake_patch(patch_id: str, delta_w: [out, in], nullspace_basis: [in, r]? = None) -> dict`
  - `unbake_patch(patch_id: str) -> None` (exact modular `int16` subtraction in any permutation order)
  - `verify_rollback_sha256() -> LedgerRollbackReport` (`sha256_match`, `corrupted_int16_words`, `corrupted_fp16_words`, `overflow_events`)
  - Inference complexity: `O(out * in)` native `nn.Linear` GEMM (0 runtime hooks).
- `measure_naive_fp16_merge_drift(base_weight, deltas, unbake_order=None) -> dict`.

### 4. `tnn_toolkit.rescue`
- `diagnose_layer_deficits(layers: Sequence[nn.Module], model_forward_fn, x_train, y_train, x_eval, y_eval, num_classes=None, anchor_index=-1, l2_reg=1.0) -> LayerDeficitReport`
  - Works on plain Tensor or HF `(Tensor, ...)` layer outputs, 2D `(B, D)` or 3D `(B, S, D)`.
- `build_orthonormal_basis(h_train: [N, D], y_train=None, rank=16) -> (U [D, r], max_ortho_err)`
- `ExactDeltaHook(d_source, d_target, rank=16, target_layer=-1, source_layer=None, anchor_index=-1, use_domain_gate=True)`
  - Methods: `set_basis(U)`, `calibrate_gate(h_task, h_clean_general)`, `set_external_donor_state(h_donor)`, `attach(layers)`, `attached(layers)`, `remove()`.
  - Complexity: `O(B * D * r)` per hooked layer.
- `ContinuousDepthProbe(d_model, n_layers, mode="single_depth"|"dual_wormhole", n_tiles=1, rank=16, sigma_z=None, anchor_index=-1)`
  - Methods: `get_depths() -> (z_read, z_write)`, `set_temperature(sigma_z)`, `attach(layers)`, `attached(layers)`, `snap_to_discrete_layers() -> DepthMigrationReport`.

### 5. `tnn_toolkit.shield`
- `LiquidRepairGuard(n_units, residual_sigma_mult=3.5, history_len=4)`
  - `fit(clean_traces: [M, T, U] | [M, U], ridge_lambda=1e-2) -> dict` (`O(U^3)` precision-matrix leave-one-out Ridge)
  - `repair(x_seq: [B, T, U] | [B, U], return_report=False)`
  - `reset_state()`, `step(h_t: [B, U])`, `step_with_history(h_t, history, step_idx=0, check_history_order=True)` (raises `RuntimeError` on Exp 86C duplicate-history shift violation).
- `BFP16MemoryShield.from_module(model, block_size=256, mode="bfp16_tmr_msb4")` / `.from_tensor(tensor, ...)`
  - Modes: `"bfp16_tmr_msb4"` (`+3.71%`), `"bfp16_tmr"` (`+0.59%`), `"bfp16_tmr_full_secded"` (`+13.09%`), `"fp32_unprotected"`.
  - Methods: `footprint_bytes()`, `inject_bit_flips(hazard="seu"|"mcu2"|"mcu4", rate=1e-4, seed=0, apply_to_module=False) -> ShieldAuditReport`, `verify_deterministic_single_bit_recovery()`, `restore()`.

### 6. CLI & Introspection
- `tnn_toolkit.manifest() -> dict`
- `python -m tnn_toolkit info --json`
