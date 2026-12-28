"""Machine-readable API & empirical boundary manifest for AI coding agents and CLI discovery."""
from __future__ import annotations

from typing import Any

PACKAGE_VERSION: str = "0.8.1"
MONOGRAPH_VERSION: str = "Version 8 (86 experiments, Parts I-XIX + Exp 86 Post-Audit Settlement)"


def manifest() -> dict[str, Any]:
    """Return a compact, self-describing specification of ``tnn_toolkit`` for AI agents.

    Includes package metadata, core dependencies, the verified Three-Boundary Law of Spatial
    Coordinates (when to use vs. when to prefer coordinate-free or historical-mean baselines),
    and all 5 verified modules with primary classes/functions, signatures, shapes, and limits.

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
            "use_spatial_coordinates_when": [
                "Boundary A (Exp 64, 86A): Continuous physical sensor coordinate drift tracking with frozen weights (384B updates) or same-checkpoint spatial variance compression (3.5x lower SD).",
                "Boundary B (Exp 79): Autonomous continuous-depth / wormhole migration along an ANN's authentic layer axis z in [0, L-1] (4.24x faster than exhaustive layer sweep).",
                "Boundary C (Part XIX GeoNet, Exp 82-85): Distance-only white-box circuits with content attention (q^T k) removed so 3D proximity IS the sole coupling graph, enabling module dissociation, Voronoi pathway ablation, and counterfactual trajectory patching.",
            ],
            "do_not_use_spatial_coordinates_when": [
                "Global full-input observation or discrete/fixed-index port rebalancing (Exp 44, 55A, 62A, 86A): coordinate-free SetAttn / symmetric rebalancing matches or leads.",
                "Periodic wide-area urban blackouts (Exp 86B METR-LA): input-blind training-set DoW x ToD historical mean dominates or matches raw/imputed neural models.",
                "Fixed-layer abstract LLM routing or single-anchor latent relay (Exp 73, 75, 78): MLP routers and linear Procrustes maps match or slightly lead 3D coordinates.",
            ],
        },
        "modules": {
            "tnn_toolkit.sanity": {
                "purpose": "Three mandatory automatic sanity gates (Part XIX & Exp 86).",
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
                ],
                "recommended_for": ["Every empirical benchmark before interpreting modularity, robustness, or spatial claims."],
                "not_recommended_for": ["Replacing statistical hypothesis testing (pair with Holm-Bonferroni / TOST across seeds)."],
            },
            "tnn_toolkit.geonet": {
                "purpose": "Distance-only white-box 3D circuits (zero q^T k, single shared GRUCell) & causal intervention API (Part XIX, Exp 82-85).",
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
                "recommended_for": ["Mechanistic interpretability, geometric circuit legibility, causal pathway ablation, counterfactual trajectory steering."],
                "not_recommended_for": ["Raw throughput/capacity maximization on standard benchmarks where static BIMT or dense Transformers match intact accuracy."],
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
