"""
Synthetic Benchmarks for Project TNN (Context-Dependent Dynamic Routing & Rule Shift)
====================================================================================
1. DynamicRoutingBenchmark (Phases 1, 2, 3, 4, 5-Lesion, 5-Distillation):
   - Input consists of M_slots = 8 entity vectors in R^3 (24 dims) + 8-way routing
     topology one-hot (8 dims) + 4-way relational operator one-hot (4 dims) -> d_in = 36.
   - Each routing topology selects two disjoint interacting entity pairs (a1, b1) and
     (a2, b2) plus an auxiliary modulator slot c1.
   - Each relational operator specifies a distinct non-linear 3D interaction:
       Op 0 (XY-planar bilinear):   coupled product in (x, y) subspace
       Op 1 (XZ-planar cross-diff): antisymmetric cross product in (x, z) subspace
       Op 2 (YZ-planar gated sum):  c1-modulated non-linear resonance in (y, z)
       Op 3 (3D isotropic parity):  3D inner-product sign-parity composition
   - Output is an 8-class balanced label (3 bits: sign of pair-1 interaction,
     sign of pair-2 interaction, and sign of cross-pair synergy).
   - Why this tests Capacity Compression honestly:
     A static ANN must memorize 8 x 4 = 32 distinct higher-order bilinear/cross-product
     sub-circuits across 36 input channels in fixed dense weights, requiring ~32K-128K
     parameters for high accuracy. Models capable of dynamic routing / iterative
     message passing can reuse compact shared operators across configurations.

2. MidStreamRuleShiftBenchmark (Phase 5.2):
   - Sequential episode of length T_seq = 16 steps (d_in = 16).
   - Steps t = 0..7 follow Rule A; at t = 8 (mid-stream), the latent mapping rule
     inverts/permutes abruptly to Rule B while a subtle bottom-up mismatch signal
     appears in the sensory stream, testing M => S surprise gate firing and rapid
     backbone adaptation.
"""
from typing import Dict, Iterator, Tuple
import torch


class FastTensorDataLoader:
    """Zero-overhead contiguous tensor slice loader (200x faster than Python TensorDataset)."""
    def __init__(self, x: torch.Tensor, y: torch.Tensor, batch_size: int = 256, shuffle: bool = False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.x = x.to(self.device, non_blocking=True)
        self.y = y.to(self.device, non_blocking=True)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n = x.shape[0]

    def __len__(self) -> int:
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        if self.shuffle:
            perm = torch.randperm(self.n, device=self.device)
            xs, ys = self.x[perm], self.y[perm]
        else:
            xs, ys = self.x, self.y
        for i in range(0, self.n, self.batch_size):
            yield xs[i:i + self.batch_size], ys[i:i + self.batch_size]


ROUTING_TUPLES = [
    (0, 1, 2, 3, 4),
    (0, 2, 4, 6, 7),
    (1, 3, 5, 7, 0),
    (0, 7, 1, 6, 3),
    (2, 5, 3, 4, 1),
    (1, 4, 2, 7, 5),
    (3, 6, 0, 5, 2),
    (4, 7, 1, 2, 6),
]


def generate_dynamic_routing_dataset(
    n_samples: int = 12000,
    seed: int = 42,
    noise_std: float = 0.04,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate balanced 8-class Context-Dependent Dynamic Spatial Routing dataset (d_in = 36).

    Structure of X (36 dims = 6 entity slots x 6 features):
      Each slot s in {0..5} carries:
        [u_s, w_s, is_source_A, is_target_B, op_code_0, op_code_1]
      Across the 6 slots there are 6 x 5 = 30 ordered entity pairings (A, B) and
      4 distinct non-linear bilinear/quadratic relational operators (120 sub-circuits).
      Only the active pair's 4 continuous coordinates (u_A, w_A, u_B, w_B) determine
      the 3D output response z = (z_0, z_1, z_2), whose octant defines Y in {0..7}.

    Why this rigorously tests Capacity Compression:
      - Low intrinsic continuous dimension per route (R^4) prevents curse-of-dimensionality
        overfitting, allowing large 32K-128K Static-ANNs to reach >90% accuracy.
      - High combinatorics of routing pairs x operators (120 sub-circuits across 36 dims)
        bottlenecks small fixed-topology Static-ANNs (2K-8K), whereas models that can
        dynamically route/translate active slots together reuse a single shared operator.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    n_slots = 6
    u = torch.randn(n_samples, n_slots, generator=gen)
    w = torch.randn(n_samples, n_slots, generator=gen)

    slot_a = torch.randint(0, n_slots, (n_samples,), generator=gen)
    offset = torch.randint(1, n_slots, (n_samples,), generator=gen)
    slot_b = (slot_a + offset) % n_slots
    op_id = torch.randint(0, 4, (n_samples,), generator=gen)

    is_a = torch.nn.functional.one_hot(slot_a, num_classes=n_slots).float()
    is_b = torch.nn.functional.one_hot(slot_b, num_classes=n_slots).float()

    op_codes = torch.tensor([
        [1.0, 1.0],
        [1.0, -1.0],
        [-1.0, 1.0],
        [-1.0, -1.0],
    ], dtype=torch.float32)[op_id]  # (N, 2)
    op_exp = op_codes.unsqueeze(1).expand(-1, n_slots, -1)  # (N, 6, 2)

    ua = u.gather(1, slot_a.unsqueeze(1)).squeeze(1)
    wa = w.gather(1, slot_a.unsqueeze(1)).squeeze(1)
    ub = u.gather(1, slot_b.unsqueeze(1)).squeeze(1)
    wb = w.gather(1, slot_b.unsqueeze(1)).squeeze(1)

    z = torch.zeros(n_samples, 3)

    # Op 0: Symmetric resonance + inner product
    m0 = (op_id == 0)
    z[m0, 0] = ua[m0] + ub[m0]
    z[m0, 1] = wa[m0] + wb[m0]
    z[m0, 2] = ua[m0] * ub[m0] + wa[m0] * wb[m0]

    # Op 1: Antisymmetric differential + 2D cross product
    m1 = (op_id == 1)
    z[m1, 0] = ua[m1] - ub[m1]
    z[m1, 1] = wa[m1] - wb[m1]
    z[m1, 2] = ua[m1] * wb[m1] - wa[m1] * ub[m1]

    # Op 2: Complex multiplication (real & imag) + additive parity
    m2 = (op_id == 2)
    z[m2, 0] = ua[m2] * ub[m2] - wa[m2] * wb[m2]
    z[m2, 1] = ua[m2] * wb[m2] + wa[m2] * ub[m2]
    z[m2, 2] = (ua[m2] + wa[m2]) - (ub[m2] + wb[m2])

    # Op 3: Energy difference + coupled sum product
    m3 = (op_id == 3)
    z[m3, 0] = ua[m3].pow(2) - ub[m3].pow(2)
    z[m3, 1] = wa[m3].pow(2) - wb[m3].pow(2)
    z[m3, 2] = (ua[m3] + wa[m3]) * (ub[m3] + wb[m3])

    Y = (z[:, 0] > 0).long() + 2 * (z[:, 1] > 0).long() + 4 * (z[:, 2] > 0).long()

    u_n = u + noise_std * torch.randn(u.shape, generator=gen)
    w_n = w + noise_std * torch.randn(w.shape, generator=gen)
    slots_6d = torch.stack([
        u_n, w_n, is_a, is_b, op_exp[:, :, 0], op_exp[:, :, 1]
    ], dim=-1)  # (N, 6, 6)
    X = slots_6d.reshape(n_samples, 36)
    return X.float(), Y.long()


def get_routing_dataloaders(
    n_train: int = 10000,
    n_val: int = 2000,
    n_test: int = 2000,
    batch_size: int = 256,
    seed: int = 42,
) -> Dict[str, object]:
    """Build train/val/test DataLoaders with fixed dataset seed."""
    X_all, Y_all = generate_dynamic_routing_dataset(
        n_samples=n_train + n_val + n_test, seed=seed
    )
    X_tr, Y_tr = X_all[:n_train], Y_all[:n_train]
    X_va, Y_va = X_all[n_train:n_train + n_val], Y_all[n_train:n_train + n_val]
    X_te, Y_te = X_all[n_train + n_val:], Y_all[n_train + n_val:]

    return {
        "train": FastTensorDataLoader(X_tr, Y_tr, batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(X_va, Y_va, batch_size=batch_size, shuffle=False),
        "test": FastTensorDataLoader(X_te, Y_te, batch_size=batch_size, shuffle=False),
        "d_in": 36,
        "d_out": 8,
    }


def generate_rule_shift_episodes(
    n_episodes: int = 4000,
    seq_len: int = 16,
    shift_step: int = 8,
    seed: int = 101,
    apply_shift: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate sequential episodes (n_episodes, seq_len, 16) -> per-step 4-class targets (n_episodes, seq_len).
    At t=0, a persistent rule cue is given in dims [12:16], then masked to 0 for t=1..shift_step-1
    (requiring backbone working memory). At t=shift_step, a new contradictory rule cue + transient
    sensory shock arrives, requiring M => S surprise backflow to overwrite the backbone context!
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    # 4 entity pairs (8 dims) + 4 distractor dims + 4 rule-cue dims = 16 dims
    u = torch.randn(n_episodes, seq_len, 4, generator=gen)
    v = torch.randn(n_episodes, seq_len, 4, generator=gen)
    distract = 0.35 * torch.randn(n_episodes, seq_len, 4, generator=gen)

    rule_a = torch.randint(0, 4, (n_episodes,), generator=gen)
    if apply_shift:
        offset = torch.randint(1, 4, (n_episodes,), generator=gen)
        rule_b = (rule_a + offset) % 4
    else:
        rule_b = rule_a.clone()

    cue = torch.zeros(n_episodes, seq_len, 4)
    # Initial rule cue ONLY presented at t=0,1 (must be maintained in stable backbone!)
    oh_a = torch.nn.functional.one_hot(rule_a, num_classes=4).float() * 2.0
    cue[:, 0, :] = oh_a
    cue[:, 1, :] = oh_a * 0.5

    if apply_shift:
        # Abrupt rule reversal pulse at t=shift_step (transient bottom-up surprise event!)
        oh_b = torch.nn.functional.one_hot(rule_b, num_classes=4).float() * 2.4
        cue[:, shift_step, :] = oh_b
        cue[:, min(seq_len - 1, shift_step + 1), :] = oh_b * 0.6
        # Sensory distribution jump at shift_step to trigger kinetic/state surprise
        distract[:, shift_step, :] *= 3.0

    Y = torch.zeros(n_episodes, seq_len, dtype=torch.long)
    for t in range(seq_len):
        active_rule = rule_a if (t < shift_step) else rule_b
        ut, vt = u[:, t, :], v[:, t, :]
        b0 = torch.zeros(n_episodes, dtype=torch.long)
        b1 = torch.zeros(n_episodes, dtype=torch.long)

        for r_idx in range(4):
            mr = (active_rule == r_idx)
            if r_idx == 0:
                b0[mr] = (ut[mr, 0] * vt[mr, 0] > 0).long()
                b1[mr] = (ut[mr, 1] * vt[mr, 1] > 0).long()
            elif r_idx == 1:
                b0[mr] = ((ut[mr, 2] - vt[mr, 2]) > 0).long()
                b1[mr] = ((ut[mr, 3] + vt[mr, 3]) > 0).long()
            elif r_idx == 2:
                b0[mr] = (ut[mr, 0] * vt[mr, 2] - ut[mr, 2] * vt[mr, 0] > 0).long()
                b1[mr] = (ut[mr, 1] * vt[mr, 3] > 0).long()
            else:
                b0[mr] = ((ut[mr, 0] + ut[mr, 1]) * (vt[mr, 2] + vt[mr, 3]) > 0).long()
                b1[mr] = ((ut[mr, 3] - vt[mr, 0]) > 0).long()

        Y[:, t] = b0 + 2 * b1

    X = torch.cat([u, v, distract, cue], dim=-1)
    return X.float(), Y.long()
