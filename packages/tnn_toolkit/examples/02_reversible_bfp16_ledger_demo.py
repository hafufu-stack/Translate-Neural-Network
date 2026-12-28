"""Minimal Demo 2: Bit-exact SHA-256 reversible BFP16-Int16 weight baking vs. naive FP16 drift."""
from __future__ import annotations

import torch
import torch.nn as nn

from tnn_toolkit.ledger import BFP16LinearLedger, measure_naive_fp16_merge_drift


def main() -> None:
    torch.manual_seed(42)
    linear = nn.Linear(64, 64, bias=False)
    base_copy = linear.weight.detach().clone()

    # Protected input subspace (e.g. clean calibration principal directions)
    u_prot, _ = torch.linalg.qr(torch.randn(64, 8), mode="reduced")
    deltas = [torch.randn(64, 64) * 0.01 for _ in range(5)]

    ledger = BFP16LinearLedger(linear, block_size=256, headroom_factor=2.0, strict_headroom=True)
    for i, dw in enumerate(deltas):
        ledger.bake_patch(f"patch_{i}", dw, nullspace_basis=u_prot)

    # Un-bake in a random permutation order
    for idx in [3, 0, 4, 1, 2]:
        ledger.unbake_patch(f"patch_{idx}")

    rep = ledger.verify_rollback_sha256()
    naive = measure_naive_fp16_merge_drift(base_copy, deltas, unbake_order=[3, 0, 4, 1, 2])

    print(f"BFP16LinearLedger rollback: sha256_match={rep.sha256_match}, corrupted_words={rep.corrupted_fp16_words}/{rep.total_words}")
    print(f"Naive IEEE-754 FP16 merge:  sha256_match={naive['sha256_match']}, corrupted_words={naive['corrupted_words']}/{naive['total_words']} ({naive['corrupted_word_pct']:.2f}%)")


if __name__ == "__main__":
    main()
