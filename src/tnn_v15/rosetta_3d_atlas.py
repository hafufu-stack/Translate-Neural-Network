"""
Experiment 67 Core (`src/tnn_v15/rosetta_3d_atlas.py`):
Rosetta x 11-Dimensional Brain:
  - Deterministic 4-Tier Parallel Program Corpus (100% offline, zero external data):
      Tier 0 (`BIN`): Raw 8-bit binary bit-stream representation
      Tier 1 (`ASM`): Register-VM bytecode / assembly
      Tier 2 (`PY`) : Python state-transition snippet
      Tier 3 (`NL`) : Natural-language specification
    Across 4 algorithmic semantic op families (`ADD_ACC`, `SUB_DIFF`, `COND_BRANCH`, `SWAP_XOR`)
    with exact ground-truth execution results (`r0_final in 0..15`) & cross-tier translation targets!
  - 3 Strictly Parameter-Matched Models (~128,000 +/- 1.0%, 100% bit-exact CUDA Graph compatible):
      1. R1_BlackBox_RoPE_TF          : Standard 4-layer RoPE Transformer
      2. R2_CoordFree_DeltaSet        : Exact-Delta O(1) fast-weight register + coord-free M=16 set tiles
      3. R3_BornWhiteBox_Rosetta3D_TNN: Exact-Delta O(1) register + Aux-Loss-Free 3D Steric Voronoi Tiles (L=4)
  - Direct Quantitative Analyzers:
      * Native 3D Cross-Modal Semantic Convergence (Layer 0 Modality Sil vs Layer 3 Op Sil & MI — ZERO PCA/UMAP!)
      * Directed Simplicial Clique ("11-Dimensional Brain") Enumerator: max dimension d_max,
        k>=3 directed clique density, Euler characteristic, and exact edge-shuffled Null-Graph Z-score!
"""
import math
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import RMSNorm
from src.tnn_v8.waveformer import apply_rope, build_rope_cache
from src.tnn_v10.exp44_tile_morpho import fourier_pos_3d

MODELS_67 = [
    "R1_BlackBox_RoPE_TF",
    "R2_CoordFree_DeltaSet",
    "R3_BornWhiteBox_Rosetta3D_TNN",
]

SHORT_67 = {
    "R1_BlackBox_RoPE_TF": "R1 RoPE-TF",
    "R2_CoordFree_DeltaSet": "R2 DeltaSet",
    "R3_BornWhiteBox_Rosetta3D_TNN": "R3 Rosetta3D",
}

TIERS_67 = ["BIN", "ASM", "PY", "NL"]
OPS_67 = ["ADD_ACC", "SUB_DIFF", "COND_BRANCH", "SWAP_XOR"]

# Compact deterministic byte/primitive token vocabulary (size = 96)
VOCAB_LIST_67 = (
    ["<PAD>", "<BOS>", "<EOS>", "<T_BIN>", "<T_ASM>", "<T_PY>", "<T_NL>"]
    + [f"N{i}" for i in range(16)]                       # 7..22: numeric values 0..15
    + [f"B{i:04b}" for i in range(16)]                   # 23..38: raw 4-bit binary nibbles!
    + ["B_HDR0", "B_HDR1", "B_OP0", "B_OP1", "B_OP2", "B_OP3", "B_SEP", "B_END"]  # 39..46 binary op/frame bits
    + ["MOV", "R0", "R1", "ADD", "SUB", "CMP", "JGE", "SWP", "XOR", "MOD16", ";"]  # 47..57 ASM tokens
    + ["r0", "r1", "=", "+", "-", "if", ">=", ":", "else", "^", "%", "(", ")", ","]  # 58..71 Python tokens
    + ["start", "with", "and", "then", "add", "subtract", "compare", "branch", "swap", "mix", "keep", "result", "first", "second", "by", "mod", "end", "set", "if_ge", "else_take", "val", "reg", "op", "out"]  # 72..95 NL tokens
)
VOCAB_SIZE_67 = len(VOCAB_LIST_67)
TOK2ID_67 = {t: i for i, t in enumerate(VOCAB_LIST_67)}
SRC_LEN_67 = 24
TGT_LEN_67 = 16


def _encode_program_tier(tier: int, op: int, a: int, b: int, k: int) -> List[int]:
    """Deterministically encodes a single program `(op, a, b, k)` into tier 0..3 tokens."""
    if tier == 0:  # Raw Binary Bit-Stream (4-bit nibbles & raw op bitcodes — ZERO keywords!)
        op_tok = f"B_OP{op}"
        seq = ["<T_BIN>", "B_HDR0", f"B{a:04b}", "B_SEP", f"B{b:04b}", "B_HDR1", op_tok, f"B{k:04b}", f"B{(a ^ k):04b}", "B_END"]
    elif tier == 1:  # Register-VM Assembly / Bytecode
        if op == 0:
            seq = ["<T_ASM>", "MOV", "R0", f"N{a}", ";", "MOV", "R1", f"N{b}", ";", "ADD", "R0", f"N{k}", "MOD16"]
        elif op == 1:
            seq = ["<T_ASM>", "MOV", "R0", f"N{a}", ";", "MOV", "R1", f"N{b}", ";", "SUB", "R0", f"N{k}", "MOD16"]
        elif op == 2:
            seq = ["<T_ASM>", "MOV", "R0", f"N{a}", ";", "MOV", "R1", f"N{b}", ";", "CMP", "R0", "R1", "JGE", "ADD", f"N{k}"]
        else:
            seq = ["<T_ASM>", "MOV", "R0", f"N{a}", ";", "MOV", "R1", f"N{b}", ";", "SWP", "R0", "R1", "XOR", f"N{k}"]
    elif tier == 2:  # Python Snippet
        if op == 0:
            seq = ["<T_PY>", "r0", "=", f"N{a}", ";", "r1", "=", f"N{b}", ";", "r0", "=", "(", "r0", "+", f"N{k}", ")"]
        elif op == 1:
            seq = ["<T_PY>", "r0", "=", f"N{a}", ";", "r1", "=", f"N{b}", ";", "r0", "=", "(", "r0", "-", f"N{k}", ")"]
        elif op == 2:
            seq = ["<T_PY>", "if", f"N{a}", ">=", f"N{b}", ":", "r0", "=", f"N{a}", "+", f"N{k}", "else", ":", f"N{b}", "+", f"N{k}"]
        else:
            seq = ["<T_PY>", "r0", ",", "r1", "=", f"N{b}", ",", "(", f"N{a}", "^", f"N{k}", ")", ";", "r0", "=", "r1"]
    else:  # Natural-Language Specification
        if op == 0:
            seq = ["<T_NL>", "start", "with", f"N{a}", "and", f"N{b}", "then", "add", f"N{k}", "by", "mod", "result", "end"]
        elif op == 1:
            seq = ["<T_NL>", "start", "with", f"N{a}", "and", f"N{b}", "then", "subtract", f"N{k}", "by", "mod", "result", "end"]
        elif op == 2:
            seq = ["<T_NL>", "compare", f"N{a}", "and", f"N{b}", "if_ge", "branch", "first", "add", f"N{k}", "else_take", "second", "end"]
        else:
            seq = ["<T_NL>", "set", f"N{a}", "and", f"N{b}", "then", "swap", "and", "mix", f"N{k}", "keep", "result", "end"]
    return [TOK2ID_67[t] for t in seq]


def _exec_program(op: int, a: int, b: int, k: int) -> int:
    if op == 0:
        return (a + k) % 16
    if op == 1:
        return (a - k) % 16
    if op == 2:
        return ((a + k) if a >= b else (b + k)) % 16
    return (a ^ k) % 16


def _pad_seq(ids: List[int], length: int) -> List[int]:
    if len(ids) >= length:
        return ids[:length]
    return ids + [0] * (length - len(ids))


def generate_rosetta_corpus(n_train: int = 3200, n_val: int = 512, n_test: int = 640, seed: int = 202667) -> Dict[str, Any]:
    """
    Generates strictly disjoint (by `(op, a, b, k)` program tuple!) 4-tier parallel dataset.
    Each sample specifies `(src_tier, tgt_tier)` with input `[<TGT_TAG>, src_tokens...]` ->
      - `tgt_tokens` (length 16 exact cross-tier translation!),
      - `exec_val` (0..15 exact VM execution result!),
      - `op_id` (0..3 semantic operation family),
      - `src_tier` (0..3 modality ID), `tgt_tier` (0..3).
    """
    # Enumerate ALL 4 * 16 * 16 * 8 = 8,192 distinct programs and split cleanly with ZERO tuple overlap!
    all_progs = [(op, a, b, k) for op in range(4) for a in range(16) for b in range(16) for k in range(1, 9)]
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(all_progs))
    n_p = len(all_progs)
    tr_progs = [all_progs[i] for i in perm[: int(0.75 * n_p)]]
    va_progs = [all_progs[i] for i in perm[int(0.75 * n_p) : int(0.875 * n_p)]]
    te_progs = [all_progs[i] for i in perm[int(0.875 * n_p) :]]

    def _build_split(progs: List[Tuple[int, int, int, int]], count: int) -> Dict[str, torch.Tensor]:
        X = np.zeros((count, SRC_LEN_67), dtype=np.int64)
        Y_tok = np.zeros((count, TGT_LEN_67), dtype=np.int64)
        Y_exec = np.zeros((count,), dtype=np.int64)
        Y_op = np.zeros((count,), dtype=np.int64)
        Y_src_t = np.zeros((count,), dtype=np.int64)
        Y_tgt_t = np.zeros((count,), dtype=np.int64)
        for i in range(count):
            op, a, b, k = progs[i % len(progs)]
            # Cycle cleanly across all 16 (src_tier, tgt_tier) pairs!
            src_t = (i // 4) % 4
            tgt_t = i % 4
            src_ids = _encode_program_tier(src_t, op, a, b, k)
            tgt_ids = _encode_program_tier(tgt_t, op, a, b, k)
            # Prefix input with target-tier command token (<T_BIN>..<T_NL> = 3..6)
            X[i] = _pad_seq([3 + tgt_t] + src_ids, SRC_LEN_67)
            Y_tok[i] = _pad_seq(tgt_ids, TGT_LEN_67)
            Y_exec[i] = _exec_program(op, a, b, k)
            Y_op[i] = op
            Y_src_t[i] = src_t
            Y_tgt_t[i] = tgt_t
        return {
            "X": torch.from_numpy(X),
            "Y_tok": torch.from_numpy(Y_tok),
            "Y_exec": torch.from_numpy(Y_exec),
            "Y_op": torch.from_numpy(Y_op),
            "Y_src_t": torch.from_numpy(Y_src_t),
            "Y_tgt_t": torch.from_numpy(Y_tgt_t),
        }

    return {
        "train": _build_split(tr_progs, n_train),
        "val": _build_split(va_progs, n_val),
        "test": _build_split(te_progs, n_test),
    }


# ==============================================================================
# 1. R1: Black-Box 4-Layer RoPE Transformer (~128K +/- 1.0%)
# ==============================================================================

class BlackBoxRoPE67(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 128, n_layers: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.tok_emb = nn.Embedding(VOCAB_SIZE_67, d_model)
        cos, sin = build_rope_cache(SRC_LEN_67, self.head_dim, torch.device("cpu"))
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

        self.norms1 = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.qkvs = nn.ModuleList([nn.Linear(d_model, 3 * d_model, bias=False) for _ in range(n_layers)])
        self.os = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
        self.norms2 = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.ffs = nn.ModuleList([nn.Sequential(nn.Linear(d_model, d_ff), nn.SiLU(), nn.Linear(d_ff, d_model)) for _ in range(n_layers)])
        self.out_norm = RMSNorm(d_model)
        self.exec_head = nn.Linear(d_model, 16)
        self.op_head = nn.Linear(d_model, 4)
        self.dec_queries = nn.Parameter(torch.randn(TGT_LEN_67, d_model) * 0.1)
        self.dec_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.tok_head = nn.Linear(d_model, VOCAB_SIZE_67)
        orthogonal_unit_init(self)

    def forward(self, x: torch.Tensor, return_diag: bool = False, intervene_fn=None):
        B, T = x.shape
        H, Hd = self.n_heads, self.head_dim
        h = self.tok_emb(x)
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        layer_reps = []
        for l in range(len(self.qkvs)):
            h1 = self.norms1[l](h)
            q, k, v = self.qkvs[l](h1).chunk(3, dim=-1)
            q = apply_rope(q.view(B, T, H, Hd).transpose(1, 2), cos, sin)
            k = apply_rope(k.view(B, T, H, Hd).transpose(1, 2), cos, sin)
            v = v.view(B, T, H, Hd).transpose(1, 2)
            att = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(Hd)), dim=-1)
            h = h + self.os[l](torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, self.d_model))
            h = h + self.ffs[l](self.norms2[l](h))
            if intervene_fn is not None and l == len(self.qkvs) - 1:
                h = intervene_fn(h)
            if return_diag:
                layer_reps.append(h.mean(dim=1))

        hn = self.out_norm(h)
        pooled = hn.mean(dim=1)
        dk, dv = self.dec_kv(hn).chunk(2, dim=-1)
        dq = self.dec_queries.unsqueeze(0).expand(B, TGT_LEN_67, self.d_model)
        da = F.softmax(torch.bmm(dq, dk.transpose(1, 2)) * (1.0 / math.sqrt(self.d_model)), dim=-1)
        tok_logits = self.tok_head(torch.bmm(da, dv))
        exec_logits = self.exec_head(pooled)
        op_logits = self.op_head(pooled)
        if return_diag:
            return tok_logits, exec_logits, op_logits, {"layer_reps": layer_reps}
        return tok_logits, exec_logits, op_logits


# ==============================================================================
# 2. R2 (Coord-Free DeltaSet) & R3 (Born-White-Box Rosetta3D TNN, L=4)
# ==============================================================================

class Rosetta3DTNN67(nn.Module):
    """
    Neumann-meets-Brain Hybrid (~128K +/- 1.0%, L=4 layers, M=16 tiles):
      - Neumann Exact-Delta O(1) fast-weight register (`M_t = lam M_{t-1} + beta k^T (v - k M_{t-1})`)
        tracks exact variable bindings (r0, r1, k) deterministically across bytes/tokens!
      - Brain Aux-Loss-Free 3D Steric-Repulsion Voronoi Continuous-Field Tiles (`use_3d=True`, R3;
        set `use_3d=False` for exact matched coordinate-free control R2!):
          * Every layer `l in 0..3` projects tokens directly to native 3D query coordinates `q_t^{(l)} in R^3`
            (ZERO post-hoc PCA/UMAP!).
          * Tile positions `p_m^{(l)} in R^3` self-organize under steric repulsion without auxiliary load-balancing loss.
          * Exposes exact per-layer native 3D coordinates AND tile-to-tile directed effective coupling matrix `A^{(l)} (M, M)`
            for Directed Simplicial Clique ("11-Dimensional Brain") topological analysis AND Exp 68A 3D sphere surgery!
    """

    def __init__(self, use_3d: bool = True, d_model: int = 56, n_tiles: int = 16, n_layers: int = 4, ffn_h: int = 96):
        super().__init__()
        self.use_3d = bool(use_3d)
        self.d_model = d_model
        self.n_tiles = n_tiles
        self.n_layers = n_layers
        self.d_delta = 16  # Exact-Delta O(1) Neumann register width

        self.tok_emb = nn.Embedding(VOCAB_SIZE_67, d_model)
        self.pos_emb = nn.Parameter(torch.randn(SRC_LEN_67, d_model) * 0.05)

        # Neumann Exact-Delta O(1) Fast-Weight Register (runs causally across source sequence)
        self.dk_proj = nn.Linear(d_model, self.d_delta, bias=False)
        self.dv_proj = nn.Linear(d_model, self.d_delta, bias=False)
        self.dq_proj = nn.Linear(d_model, self.d_delta, bias=False)
        self.d_gate = nn.Linear(d_model, 2)
        self.d_out = nn.Linear(self.d_delta, d_model)

        # L=4 layers of Voronoi 3D Continuous-Field Tiles (or coord-free Set Tiles when use_3d=False)
        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        if self.use_3d:
            self.tile_pos = nn.ParameterList([nn.Parameter(torch.randn(n_tiles, 3) * 0.9) for _ in range(n_layers)])
            self.q3_projs = nn.ModuleList([nn.Linear(d_model, 3) for _ in range(n_layers)])
            self.field_nets = nn.ModuleList([nn.Sequential(nn.Linear(21, d_model), nn.SiLU(), nn.Linear(d_model, d_model)) for _ in range(n_layers)])
            self.log_sig = nn.ParameterList([nn.Parameter(torch.tensor(math.log(0.95), dtype=torch.float32)) for _ in range(n_layers)])
        else:
            self.slot_keys = nn.ParameterList([nn.Parameter(torch.randn(n_tiles, d_model) * 0.25) for _ in range(n_layers)])
            self.slot_bias = nn.ParameterList([nn.Parameter(torch.randn(n_tiles, d_model) * 0.15) for _ in range(n_layers)])

        self.tile_q = nn.ModuleList([nn.Linear(d_model, d_model // 2, bias=False) for _ in range(n_layers)])
        self.tile_k = nn.ModuleList([nn.Linear(d_model, d_model // 2, bias=False) for _ in range(n_layers)])
        self.tile_v = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
        self.tile_ff = nn.ModuleList([nn.Sequential(nn.Linear(d_model, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_model)) for _ in range(n_layers)])
        self.tok_fuse = nn.ModuleList([nn.Linear(2 * d_model, d_model) for _ in range(n_layers)])

        self.out_norm = RMSNorm(d_model)
        self.exec_head = nn.Linear(2 * d_model, 16)
        self.op_head = nn.Linear(2 * d_model, 4)
        self.dec_queries = nn.Parameter(torch.randn(TGT_LEN_67, d_model) * 0.1)
        self.dec_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.tok_head = nn.Linear(d_model, VOCAB_SIZE_67)
        orthogonal_unit_init(self)

    def steric_loss(self) -> torch.Tensor:
        """Purely geometric 3D steric tile repulsion (zero auxiliary routing/load-balancing loss!)."""
        if not self.use_3d:
            return self.pos_emb.new_tensor(0.0)
        tot = self.pos_emb.new_tensor(0.0)
        for p in self.tile_pos:
            d2 = (p.unsqueeze(1) - p.unsqueeze(0)).pow(2).sum(dim=-1) + torch.eye(self.n_tiles, device=p.device) * 10.0
            tot = tot + torch.exp(-d2 / 0.35).mean() + 0.02 * (p.pow(2).mean() - 1.5).pow(2)
        return tot / float(self.n_layers)

    def _run_exact_delta_register(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, T, D) -> Exact-Delta O(1) associative state readout (B, T, D)
        B, T, _ = h.shape
        K = self.d_delta
        kk = F.normalize(self.dk_proj(h), dim=-1)  # unit-norm key for exact 1-step delta overwrite!
        vv = self.dv_proj(h)
        qq = F.normalize(self.dq_proj(h), dim=-1)
        g = self.d_gate(h)
        lam = torch.sigmoid(g[..., 0] + 1.5).unsqueeze(-1).unsqueeze(-1)  # (B, T, 1, 1)
        beta = torch.sigmoid(g[..., 1]).unsqueeze(-1)                     # (B, T, 1)

        M = h.new_zeros((B, K, K))
        outs = []
        for t in range(T):
            kt = kk[:, t]  # (B, K)
            vt = vv[:, t]  # (B, K)
            old_v = torch.bmm(kt.unsqueeze(1), M).squeeze(1)
            delta = beta[:, t] * (vt - old_v)
            M = lam[:, t] * M + torch.bmm(kt.unsqueeze(2), delta.unsqueeze(1))
            outs.append(torch.bmm(qq[:, t].unsqueeze(1), M).squeeze(1))
        return self.d_out(torch.stack(outs, dim=1))

    def forward(self, x: torch.Tensor, return_diag: bool = False, tile_surgery_fn=None):
        B, T = x.shape
        M, D = self.n_tiles, self.d_model
        h = self.tok_emb(x) + self.pos_emb[:T].unsqueeze(0)
        # Neumann Exact-Delta O(1) register injection
        h = h + 0.50 * self._run_exact_delta_register(h)

        diag_q3: List[torch.Tensor] = []
        diag_couplings: List[torch.Tensor] = []
        diag_tile_states: List[torch.Tensor] = []
        last_tiles = None

        for l in range(self.n_layers):
            hn = self.norms[l](h)
            if self.use_3d:
                pos = self.tile_pos[l].clamp(-2.5, 2.5)  # (M, 3)
                q3 = 2.0 * torch.tanh(self.q3_projs[l](hn))  # (B, T, 3) native 3D coordinate!
                sig = self.log_sig[l].exp().clamp(0.35, 2.5)
                d2_tq = (q3.unsqueeze(2) - pos.view(1, 1, M, 3)).pow(2).sum(dim=-1)  # (B, T, M)
                route = F.softmax(-d2_tq / (2.0 * sig * sig), dim=-1)  # (B, T, M)
                # Gather tokens into 3D Voronoi tiles
                r_norm = route / route.sum(dim=1, keepdim=True).clamp(min=1e-4)
                tiles = torch.bmm(r_norm.transpose(1, 2), hn) + 0.35 * self.field_nets[l](fourier_pos_3d(pos)).unsqueeze(0)
                # Directed 3D tile-to-tile effective coupling (asymmetric QK + 3D spatial locality)
                d_mm = torch.sqrt((pos.unsqueeze(1) - pos.unsqueeze(0)).pow(2).sum(dim=-1) + 1e-5)
                aff_l = torch.bmm(self.tile_q[l](tiles), self.tile_k[l](tiles).transpose(1, 2)) * (1.0 / math.sqrt(D // 2))
                aff_l = aff_l - 0.25 * d_mm.unsqueeze(0)
            else:
                logits_r = torch.matmul(hn, self.slot_keys[l].T) * (1.0 / math.sqrt(D))  # (B, T, M)
                route = F.softmax(logits_r, dim=-1)
                r_norm = route / route.sum(dim=1, keepdim=True).clamp(min=1e-4)
                tiles = torch.bmm(r_norm.transpose(1, 2), hn) + self.slot_bias[l].unsqueeze(0)
                aff_l = torch.bmm(self.tile_q[l](tiles), self.tile_k[l](tiles).transpose(1, 2)) * (1.0 / math.sqrt(D // 2))

            coup = F.softmax(aff_l, dim=-1)  # (B, M, M) directed tile coupling!
            tiles = tiles + torch.bmm(coup, self.tile_v[l](tiles))
            tiles = tiles + 0.35 * self.tile_ff[l](tiles)

            # Optional 3D local sphere-clamp causal surgery hook (Exp 68A!)
            if tile_surgery_fn is not None and l == self.n_layers - 1:
                tiles = tile_surgery_fn(tiles, self.tile_pos[l].clamp(-2.5, 2.5) if self.use_3d else None)

            # Scatter updated tiles back to tokens via Voronoi routing
            tok_from_tiles = torch.bmm(route, tiles)
            h = h + 0.50 * F.silu(self.tok_fuse[l](torch.cat([hn, tok_from_tiles], dim=-1)))
            last_tiles = tiles

            if return_diag:
                if self.use_3d:
                    diag_q3.append(q3.mean(dim=1))  # (B, 3) mean native 3D locus
                diag_couplings.append(coup)          # (B, M, M)
                diag_tile_states.append(tiles)

        h_out = self.out_norm(h)
        pooled = torch.cat([h_out.mean(dim=1), last_tiles.mean(dim=1)], dim=-1)
        dk, dv = self.dec_kv(h_out).chunk(2, dim=-1)
        dq = self.dec_queries.unsqueeze(0).expand(B, TGT_LEN_67, D)
        da = F.softmax(torch.bmm(dq, dk.transpose(1, 2)) * (1.0 / math.sqrt(D)), dim=-1)
        tok_logits = self.tok_head(torch.bmm(da, dv))
        exec_logits = self.exec_head(pooled)
        op_logits = self.op_head(pooled)

        if return_diag:
            return tok_logits, exec_logits, op_logits, {
                "q3_layers": diag_q3,
                "couplings": diag_couplings,
                "tile_states": diag_tile_states,
            }
        return tok_logits, exec_logits, op_logits


# ==============================================================================
# 3. Direct 3D Semantic Silhouette & Directed Simplicial Clique ("11D Brain") Analyzer
# ==============================================================================

def compute_silhouette_3d(pts: np.ndarray, labels: np.ndarray) -> float:
    """Exact pairwise Euclidean silhouette coefficient directly on native 3D points (ZERO PCA/UMAP!)."""
    N = pts.shape[0]
    if N < 4 or len(np.unique(labels)) < 2:
        return 0.0
    dmat = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=-1))
    sils = []
    uniq = np.unique(labels)
    for i in range(N):
        same = (labels == labels[i])
        same[i] = False
        a_i = float(dmat[i, same].mean()) if same.any() else 0.0
        b_i = min(float(dmat[i, labels == u].mean()) for u in uniq if u != labels[i])
        sils.append((b_i - a_i) / max(a_i, b_i, 1e-8))
    return float(np.mean(sils))


def count_directed_simplices(adj_bin: np.ndarray, max_dim: int = 7) -> Dict[str, Any]:
    """
    Exact directed k-simplex (directed (k+1)-clique) enumerator on a binary directed graph A (M, M)
    with zero diagonal (Reimann et al. 2017 "Cliques of Neurons Bound into Cavities" / Blue Brain 11D!):
      A directed k-simplex is an ordered tuple (v_0, v_1, ..., v_k) such that edge (v_a -> v_b) exists
      for ALL 0 <= a < b <= k!
    Returns counts c_k for k=0..max_dim, d_max, high-order (k>=3) clique count, and Euler characteristic.
    """
    M = adj_bin.shape[0]
    A = adj_bin.copy().astype(np.bool_)
    np.fill_diagonal(A, False)
    out_nbrs = [np.where(A[i])[0].tolist() for i in range(M)]
    counts = [0] * (max_dim + 1)
    counts[0] = M

    def _expand(cur_dim: int, candidates: List[int]) -> None:
        if cur_dim >= max_dim or not candidates:
            return
        nxt_dim = cur_dim + 1
        for v in candidates:
            counts[nxt_dim] += 1
            if nxt_dim < max_dim:
                # Candidate vertices w that ALL prior nodes (already ensured) AND v point to!
                v_out = set(out_nbrs[v])
                nxt_cands = [w for w in candidates if w != v and w in v_out]
                if nxt_cands:
                    _expand(nxt_dim, nxt_cands)

    for v0 in range(M):
        _expand(0, out_nbrs[v0])

    d_max = 0
    for k in range(max_dim, -1, -1):
        if counts[k] > 0:
            d_max = k
            break
    euler = sum(((-1) ** k) * counts[k] for k in range(max_dim + 1))
    high_k3 = sum(counts[k] for k in range(3, max_dim + 1))
    return {
        "counts": counts,
        "d_max": int(d_max),
        "high_order_k3_plus": int(high_k3),
        "euler_char": int(euler),
    }


def analyze_directed_cliques_vs_null(coup_mean: np.ndarray, edge_density: float = 0.35, n_null: int = 20, seed: int = 42) -> Dict[str, Any]:
    """
    Thresholds mean directed coupling matrix `coup_mean` (M, M) at fixed top `edge_density`
    (ignoring diagonal) and compares its directed simplicial clique spectrum against `n_null`
    exact edge-count-matched Erdos-Renyi / edge-shuffled null directed graphs!
    """
    M = coup_mean.shape[0]
    C = coup_mean.copy()
    np.fill_diagonal(C, -1e9)
    n_off = M * (M - 1)
    n_edges = max(1, int(round(n_off * edge_density)))
    flat = C.reshape(-1)
    thr = np.partition(flat, -n_edges)[-n_edges]
    A_real = (C >= thr).astype(np.bool_)
    np.fill_diagonal(A_real, False)
    real_s = count_directed_simplices(A_real, max_dim=7)

    rng = np.random.default_rng(int(seed))
    off_pairs = [(i, j) for i in range(M) for j in range(M) if i != j]
    null_k3, null_dmax = [], []
    n_real_edges = int(A_real.sum())
    for _ in range(n_null):
        idx = rng.choice(len(off_pairs), size=n_real_edges, replace=False)
        A_n = np.zeros((M, M), dtype=np.bool_)
        for p_i in idx:
            u, v = off_pairs[p_i]
            A_n[u, v] = True
        ns = count_directed_simplices(A_n, max_dim=7)
        null_k3.append(ns["high_order_k3_plus"])
        null_dmax.append(ns["d_max"])

    mu_n = float(np.mean(null_k3))
    sd_n = float(np.std(null_k3, ddof=1)) if len(null_k3) > 1 else 1.0
    z_k3 = (real_s["high_order_k3_plus"] - mu_n) / max(sd_n, 1.0)
    return {
        "real_d_max": real_s["d_max"],
        "real_k3_plus": real_s["high_order_k3_plus"],
        "real_euler": real_s["euler_char"],
        "real_counts": real_s["counts"],
        "null_d_max_mean": round(float(np.mean(null_dmax)), 3),
        "null_k3_plus_mean": round(mu_n, 3),
        "k3_zscore_vs_null": round(float(z_k3), 4),
    }


def build_exp67_model(variant: str, target_params: int = 128000) -> Tuple[nn.Module, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    if variant == "R1_BlackBox_RoPE_TF":
        for dm in (56, 60, 64, 68):
            for dff in range(64, 240, 2):
                m = BlackBoxRoPE67(d_model=dm, n_heads=4, d_ff=dff, n_layers=4)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
    elif variant == "R2_CoordFree_DeltaSet":
        for dm in (52, 56, 60):
            for fh in range(48, 220, 2):
                m = Rosetta3DTNN67(use_3d=False, d_model=dm, n_tiles=16, n_layers=4, ffn_h=fh)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
    elif variant == "R3_BornWhiteBox_Rosetta3D_TNN":
        for dm in (52, 56, 60):
            for fh in range(48, 220, 2):
                m = Rosetta3DTNN67(use_3d=True, d_model=dm, n_tiles=16, n_layers=4, ffn_h=fh)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
    else:
        raise ValueError(variant)
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp67/{variant}")
    return best_m, best_n, best_err
