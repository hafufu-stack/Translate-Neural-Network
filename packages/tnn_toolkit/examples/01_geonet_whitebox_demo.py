"""Minimal Demo 1: Distance-only GeoNet with sphere boundary, 3 sanity gates, JSON & offline 3D HTML."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import torch

from tnn_toolkit.geonet import (
    GeoNet,
    evaluate_dissociation,
    export_3d_html,
    voronoi_pathway_ablation,
)
from tnn_toolkit.sanity import (
    check_input_blind_margin,
    check_zero_intervention_identity,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal CPU GeoNet white-box demo (JSON + offline 3D HTML).")
    parser.add_argument("--json", action="store_true", dest="json_only", help="Print only structured JSON output.")
    args = parser.parse_args()

    torch.manual_seed(101)
    p = 2
    x = torch.cartesian_prod(*[torch.arange(p)] * 4)  # (16, 4): independent 2-way XOR tasks
    y = torch.stack([x[:, 0] ^ x[:, 1], x[:, 2] ^ x[:, 3]], dim=1)

    model = GeoNet(
        n_elements=20,
        d_hidden=14,
        t_steps=4,
        n_inputs=4,
        n_outputs=2,
        vocab_size=p,
        boundary="sphere",
    )
    stats = model.fit_task(x, y, steps=450, lr=2e-2, lam=0.04, batch_size=16, seed=101)

    with torch.no_grad():
        logits = model(x)
    g1 = check_input_blind_margin(logits, y, min_acc=0.95, task_type="classification", num_classes=p)
    g2 = check_zero_intervention_identity(
        lambda: model(x),
        lambda: model(x, alive=torch.ones(model.n_elements)),
        atol=1e-5,
    )
    ddi = evaluate_dissociation(model, x, y, k=2, n_perm=50, min_acc=0.95, seed=100)
    vor = voronoi_pathway_ablation(model, x, y)

    html_path = Path(tempfile.gettempdir()) / "tnn_toolkit_demo_geonet.html"
    export_3d_html(model, html_path, cluster_labels=ddi.cluster_labels)

    summary = {
        "boundary": model.boundary,
        "train_min_acc": stats["min_acc"],
        "gate1_passed": g1.passed,
        "gate1_margin_over_trivial": g1.margin_over_trivial,
        "gate2_passed": g2.passed,
        "gate2_max_abs_diff": g2.max_abs_diff,
        "ddi_solved": ddi.ddi_solved,
        "ddi_p_perm": ddi.p_perm,
        "voronoi_region_counts": vor.region_counts,
        "voronoi_pathway_selectivity": vor.pathway_selectivity,
        "offline_html_viewer": str(html_path),
    }

    if args.json_only:
        print(json.dumps(summary, indent=2))
        return

    print(f"Trained GeoNet (boundary=sphere): min_acc={stats['min_acc']:.4f}")
    print(f"Gate 1 passed={g1.passed} (margin={g1.margin_over_trivial:.4f}), Gate 2 passed={g2.passed} (diff={g2.max_abs_diff:.2e})")
    print(f"DDI solved={ddi.solved}, ddi_raw={ddi.ddi_raw:.4f}, p_perm={ddi.p_perm:.4f}")
    print(f"Voronoi region counts={vor.region_counts}, selectivity={vor.pathway_selectivity}")
    print(f"Exported offline 3D HTML viewer: {html_path}")
    print("Structured JSON summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
