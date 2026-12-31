"""Machine-readable API & empirical boundary manifest for AI coding agents and CLI discovery."""
from __future__ import annotations

from typing import Any

PACKAGE_VERSION: str = "0.9.0"
MONOGRAPH_VERSION: str = "Version 10 (112 experiments, Parts I-XXII)"


def manifest() -> dict[str, Any]:
    """Return a compact, self-describing specification of ``tnn_toolkit`` for AI agents.

    Includes package metadata, core dependencies, the verified Unified Spatial Boundary Law
    and Negative Constraints (when to use vs. when NOT to use 3D spatial coordinates), the
    Five-Gate Empirical Sanity Protocol (Gates 1-5), and all 5 verified modules with primary
    classes/functions, signatures, shapes, byte footprints, and honest limits.

    Returns:
        JSON-serializable dictionary suitable for ``json.dumps(tnn_toolkit.manifest())``.
    """
    return {
        "package": "tnn-toolkit",
        "import_name": "tnn_toolkit",
        "version": PACKAGE_VERSION,
        "monograph_version": MONOGRAPH_VERSION,
        "monograph_doi": "https://doi.org/10.5281/zenodo.25128516",
        "repository": "https://github.com/hafufu-stack/Translate-Neural-Network",
        "core_dependencies": ["torch>=2.1", "numpy>=1.24"],
        "optional_dependencies": {"hf": ["transformers>=4.38"], "dev": ["pytest>=7.4"]},
        "spatial_coordinate_three_boundary_law": {
            "core_thesis": (
                "Distance-only 3D geometry trades continuous coordinate-noise resilience "
                "(Exp 106 Pareto rho = -0.854, p = 0.0008) in exchange for 4%-probe circuit "
                "readability (Exp 92) and zero-gradient / 0.0000%-weight-drift morphological "
                "editability: O(1) 10 B/task rigid SE(3) docking cartridges (Exp 110), 50/50 "
                "blueprint-free CMA-ES self-healing (Exp 111), and 3D spatial-bottleneck "
                "nonlinear concept erasure beating linear LEACE on frozen gpt2, Qwen2.5-0.5B, "
                "and real UCI-HAR (Exp 112)."
            ),
            "use_spatial_coordinates_when": [
                "Boundary A (Exp 64, 86A): Continuous physical sensor coordinate drift tracking with frozen weights (384B updates) or same-checkpoint spatial variance compression (3.5x lower SD).",
                "Boundary B (Exp 79): Autonomous continuous-depth / wormhole migration along an ANN's authentic layer axis z in [0, L-1] (4.24x faster than exhaustive layer sweep).",
                "Boundary C (Parts XIX-XXII GeoNet, Exp 82-85, 92, 96B, 97, 109B-112): Distance-only white-box circuits (zero q^T k) requiring 4%-probe decompilation, O(1) 10 B/task rigid SE(3) continual docking on growing M-module sheets, blueprint-free zero-backward() CMA-ES crater self-healing, or zero-gradient nonlinear concept excision.",
            ],
            "do_not_use_spatial_coordinates_when": [
                "Negative Constraint 1 — Unstructured random function tables (Exp 100A Regime III): Weight-LoRA cartridges (0.916) crush position-only GeoLoRA cartridges (0.339, p=0.001953) because distance couplings cannot synthesize arbitrary non-spatial lookup tables.",
                "Negative Constraint 2 — High shared physical coordinate noise without redundant bypasses (Exp 100B, 106): Embodied-GeoNet trades noise resilience (0.639 at sigma_noise=0.50 vs Body-Dense-XYZ 1.000) for zero-gradient surgical editability (Pareto rho = -0.854).",
                "Negative Constraint 3 — End-to-end tabula-rasa multi-task soup modularity (Exp 105B): Under Gate-3 solvable training with 0 B placed coordinate prior (with geometric steric-repulsion inductive bias), BIMT-3D (DDI4=0.640), spectral-clustered Dense-L1 (0.616), and LowRank-SoftCone (0.574) match or exceed GeoNet-C2F (0.423).",
                "Negative Constraint 4 — Small specialist sheets (M <= 4) when relaxing O(1) rigid SE(3) to free coordinates (Exp 110B): On M=4, RouteLoRA_r1_Int4 (16 B/task) is smaller than free-coord GeoLoRA6_Int4 (19 B) and GeoLoRA12_Int4 (28 B), though rigid GeoLoRA_SE3_Int8 remains smallest at 10 B/task and wins decisively as M grows (10 B vs 32 B at M=16).",
                "Negative Constraint 5 — Periodic wide-area blackouts or abstract fixed-layer LLM routing (Exp 44, 73, 75, 78, 86B): DoW x ToD historical means, SetAttn, MLP routers, or linear Procrustes match or lead 3D coordinates.",
            ],
        },
        "five_gate_protocol": {
            "Gate_1": "check_input_blind_margin: Beat uniform chance, majority class, and periodic historical mean; separate unsolved seeds.",
            "Gate_2": "check_zero_intervention_identity: Null intervention (alive=ones, zero shift) reproduces intact forward within atol <= 1e-5.",
            "Gate_3": "check_control_solvability: Negative/non-spatial controls must solve the base task (>= min_acc) without artificial handicaps.",
            "Gate_4": "check_perturbation_symmetry: Symmetric task-necessary observations and shared physical perturbation state across all models.",
            "Gate_5": "PlacedPriorLedger & check_storage_prior_symmetry: Symmetric per-task cartridge bytes/Task-ID rules and explicit placed-prior vs geometric steric-repulsion inductive bias disclosure (never bare '0 B prior').",
        },
        "modules": {
            "tnn_toolkit.sanity": {
                "purpose": "Five mandatory empirical sanity gates + locked pre-registration evaluator (Parts XIX-XXII, Exp 82-112).",
                "apis": [
                    {
                        "name": "check_input_blind_margin",
                        "signature": "(preds, targets, train_targets=None, min_acc=0.95, task_type='classification'|'regression', group_ids=None, train_group_ids=None) -> InputBlindReport",
                        "gate": "Gate 1: Beats uniform chance, majority class, global mean, or periodic group historical mean; isolates unsolved seeds.",
                    },
                    {
                        "name": "check_zero_intervention_identity",
                        "signature": "(fn_intact, fn_intervened_null, atol=1e-5, raise_on_fail=False) -> ZeroInterventionReport",
                        "gate": "Gate 2: Verifies alive=ones / null perturbation reproduces intact output within atol.",
                    },
                    {
                        "name": "check_control_solvability",
                        "signature": "(control_acc, min_acc=0.95, min_solved_fraction=0.5) -> ControlSolvabilityReport",
                        "gate": "Gate 3: Verifies negative/static controls solve the task without handicaps.",
                    },
                    {
                        "name": "check_perturbation_symmetry",
                        "signature": "(models_spec, require_equal_info=True, require_shared_perturbation=True, raise_on_fail=False) -> PerturbationSymmetryReport",
                        "gate": "Gate 4: Enforces equal task-necessary observation access and shared physical perturbation targets.",
                    },
                    {
                        "name": "PlacedPriorLedger",
                        "signature": "from_counts(method_name, n_cartridge_floats, quantized_bytes=None, n_placed_coords_3d=0, inductive_bias=None, ...) -> PlacedPriorLedger",
                        "gate": "Gate 5 ledger entry forbidding bare '0 B prior' and logging exact quantized/FP16/FP32 & placed-prior bytes.",
                    },
                    {
                        "name": "check_storage_prior_symmetry",
                        "signature": "(methods_spec, require_symmetric_cartridge_storage=True, require_placed_prior_disclosed=True, raise_on_fail=False) -> StoragePriorSymmetryReport",
                        "gate": "Gate 5: Verifies symmetric per-task cartridge storage, Task-ID rules, and placed-prior disclosure.",
                    },
                    {
                        "name": "evaluate_preregistered_criterion",
                        "signature": "(seed_scores, threshold, min_pass_count=8, higher_is_better=True, criterion_name='') -> PreRegisteredCriterionReport",
                        "gate": "Pre-registered >= k/n multi-seed threshold evaluator (Exp 109-112).",
                    },
                ],
                "recommended_for": ["Every empirical benchmark before interpreting modularity, continual docking, healing, or concept erasure."],
                "not_recommended_for": ["Replacing paired non-parametric tests across seeds (pair with Wilcoxon signed-rank / Holm-Bonferroni)."],
            },
            "tnn_toolkit.geonet": {
                "purpose": "Distance-only white-box 3D circuits, C2F schedules, O(1) 10B SE(3) cartridges, blueprint-free CMA-ES healing & 3D spatial-bottleneck nonlinear erasure (Parts XIX-XXII, Exp 82-112).",
                "apis": [
                    {
                        "name": "GeoNet",
                        "signature": "(n_elements=32, d_hidden=16, t_steps=5, n_inputs=4, n_outputs=2, vocab_size=5, sigma=0.6, r_min=0.35, box=1.5, boundary='box'|'sphere'|'periodic', frozen_geometry=False)",
                        "shapes": "forward(x: [B, n_in], alive: [N]?) -> logits [B, n_out, P]",
                        "complexity": "O(T_MP * (N^2 * D + N * D^2)) per sample",
                    },
                    {
                        "name": "DynamicGeoNet",
                        "signature": "(mode='pure_geometric'|'dual_mobile'|'static_control', n_elements=24, d_hidden=16, t_steps=5, n_inputs=4, n_contexts=2, vocab_size=5, boundary='box'|'sphere'|'periodic')",
                        "shapes": "forward(x: [B, n_in], context: [B]?, trajectory_override: [C|B, T, N, 3]?) -> logits [B, P]",
                    },
                    {
                        "name": "CoarseToFineSchedule",
                        "signature": "(sigma_start=2.0, sigma_end=0.6, anneal_fraction=0.70, tau_start=1.8, tau_end=0.05, soft_phase_fraction=0.60, mode='geometric'|'linear')",
                        "notes": "Exp 96B & 109B: sigma_at(), tau_at(), plug_mode_at() ('soft' -> 'det_st' -> 'hard').",
                    },
                    {
                        "name": "SE3Int8Cartridge",
                        "signature": "from_pose(translation, axis_angle, module=None) | fit_rigid_dock(loss_fn, base_pos, base_qout, ...) | from_bytes(payload)",
                        "notes": "Exp 110: Exact 10 B/task O(1) rigid SE(3) docking cartridge with SHA-256 0.0000% weight-drift verification.",
                    },
                    {
                        "name": "Int4CoordCartridge",
                        "signature": "from_tensors(tensors, module=None) | from_bytes(payload, shapes)",
                        "notes": "Exp 110: Packed 4-bit coordinate cartridge (ceil(N/2)+8 bytes: 21p -> 19 B, 39p -> 28 B) + SHA-256 weight guard.",
                    },
                    {
                        "name": "BlueprintFreeCMAESHealer",
                        "signature": "(generations=45, popsize=32, sigma0=0.45, cma_variant='full'|'sep', seed=0)",
                        "notes": "Exp 111: heal(model, alive, x_probe, y_probe=None|Tensor) -> CMAESHealingReport (0 backward(), 0 springs, 0 blueprint, 0.0000% weight drift).",
                    },
                    {
                        "name": "SpatialBottleneckEraser",
                        "signature": "(d_in, n_elements=32, d_hidden=32, n_in_ports=8, t_steps=4, n_classes=4, sigma_eval=0.55)",
                        "notes": "Exp 112: fit_bottleneck(..., use_hsic=True), localize_concept_4pct(...), excise_concept(cluster_id) -> SpatialErasureReport (0 backward() at erasure, defeats nonlinear MLP re-probes).",
                    },
                    {
                        "name": "symmetric_rbf_nhsic",
                        "signature": "(r0: [B, D], r1: [B, D], bandwidths=(0.5, 1.0, 2.0)) -> (nhsic, xcov)",
                        "notes": "Exp 112: Scale-invariant, permutation-symmetric normalized multi-scale RBF-HSIC in [0, 1].",
                    },
                    {
                        "name": "evaluate_dissociation",
                        "signature": "(model, x, y, k=2, n_perm=200, min_acc=0.95, seed=0) -> DissociationReport",
                        "notes": "Returns both solved-only ddi_solved and all-seed effective_ddi; segregates Moran's I as reference-only.",
                    },
                    {
                        "name": "voronoi_pathway_ablation",
                        "signature": "(model, x, y) -> VoronoiAblationReport",
                    },
                    {
                        "name": "patch_trajectory",
                        "signature": "(model, x, source_trajectory, context=None, target_y_orig=None, target_y_patched=None) -> TrajectoryPatchReport",
                    },
                    {
                        "name": "interchange_intervention",
                        "signature": "(model, x_base, x_source, element_indices, step='all', context_base=None, context_source=None) -> InterchangeReport",
                    },
                    {
                        "name": "export_3d_html",
                        "signature": "(model_or_trajectories, out_path, title=..., cluster_labels=None) -> Path",
                        "notes": "Zero external CDN URLs; offline HTML5 Canvas.",
                    },
                ],
                "recommended_for": [
                    "4%-probe circuit decompilation, O(1) 10 B/task continual specialist-sheet docking, zero-gradient crater self-healing, and nonlinear concept erasure."
                ],
                "not_recommended_for": [
                    "Unstructured random lookup tables (Exp 100A Regime III), high shared coordinate noise without redundant wires (Exp 106), or raw dense throughput maximization."
                ],
            },
            "tnn_toolkit.ledger": {
                "purpose": "Shared-exponent Block-256 BFP16-Int16 bit-exact SHA-256 reversible weight baking (Part XVIII, Exp 80).",
                "apis": [
                    {
                        "name": "BFP16LinearLedger",
                        "signature": "(linear_layer, block_size=256, headroom_factor=2.0, strict_headroom=True)",
                        "methods": [
                            "bake_patch(patch_id, delta_w, nullspace_basis=None)",
                            "unbake_patch(patch_id)",
                            "verify_rollback_sha256() -> LedgerRollbackReport",
                        ],
                        "complexity": "O(1) zero-hook GEMM inference; O(out*in) bake/unbake",
                    },
                    {
                        "name": "measure_naive_fp16_merge_drift",
                        "signature": "(base_weight, deltas, unbake_order=None) -> dict",
                    },
                ],
                "recommended_for": ["Auditable zero-overhead patch deployment requiring 0.0000% arbitrary-order un-bake SHA-256 rollback."],
                "not_recommended_for": ["Ungated multi-domain general chat where always-on baked deltas shift out-of-domain prose PPL (use rescue.ExactDeltaHook with HGv4 gating)."],
            },
            "tnn_toolkit.rescue": {
                "purpose": "Frozen-model 4-type deficit probe, Exact-Delta subspace replacement / Type-2 self-rescue, and continuous-depth migration (Parts XVII-XVIII, Exp 73-74, 78-79).",
                "apis": [
                    {
                        "name": "diagnose_layer_deficits",
                        "signature": "(layers, model_forward_fn, x_train, y_train, x_eval, y_eval, num_classes=None, anchor_index=-1) -> LayerDeficitReport",
                    },
                    {
                        "name": "ExactDeltaHook",
                        "signature": "(d_source, d_target, rank=16, target_layer=-1, source_layer=None, anchor_index=-1, use_domain_gate=True)",
                        "methods": ["set_basis(u)", "calibrate_gate(h_task, h_clean_general)", "attach(layers)", "attached(layers)", "remove()"],
                    },
                    {
                        "name": "ContinuousDepthProbe",
                        "signature": "(d_model, n_layers, mode='single_depth'|'dual_wormhole', n_tiles=1, rank=16, sigma_z=None)",
                        "methods": ["get_depths()", "set_temperature(sigma_z)", "attach(layers)", "attached(layers)", "snap_to_discrete_layers() -> DepthMigrationReport"],
                    },
                ],
                "recommended_for": ["Diagnosing Type-2 output suppression, fluency-safe subspace replacement, and gradient-based layer/wormhole depth search."],
                "not_recommended_for": ["Expecting 3D coordinates to beat linear Procrustes on single-anchor fixed-layer relay (Exp 78)."],
            },
            "tnn_toolkit.shield": {
                "purpose": "Non-destructive Do-No-Harm LiquidRepairGuard (HGv4) and Block256 BFP16-TMR+MSB4 SRAM shield (Parts XIII, XV & Exp 86C).",
                "apis": [
                    {
                        "name": "LiquidRepairGuard",
                        "signature": "(n_units, residual_sigma_mult=3.5, history_len=4)",
                        "methods": ["fit(clean_traces)", "repair(x_seq, return_report=False)", "step(h_t)", "step_with_history(h_t, history, step_idx=0, check_history_order=True)"],
                        "notes": "Enforces Exp 86C history-shift ordering invariant; verified positive margin over Ranger is strictly on in-range Stealth50 (Do-No-Harm parity on intact/unseen faults).",
                    },
                    {
                        "name": "BFP16MemoryShield",
                        "signature": "from_module(model, block_size=256, mode='bfp16_tmr_msb4') | from_tensor(tensor, ...)",
                        "methods": ["footprint_bytes()", "inject_bit_flips(hazard='seu'|'mcu2'|'mcu4', rate=1e-4, seed=0, apply_to_module=False)", "verify_deterministic_single_bit_recovery()", "restore()"],
                        "overhead": "+3.71% over 16-bit vs +12.50% for BF16-SECDED(72,64); 0 NaN/Inf on MCU bursts.",
                    },
                ],
                "recommended_for": ["In-range stealth activation corruption (Stealth50) and all-regime SRAM SEU + spatial MCU burst protection."],
                "not_recommended_for": ["Replacing training-time channel dropout when sensor blackout distributions are known ahead of training (Exp 38)."],
            },
        },
    }
