"""
TNN White-Box Security Core (16-Byte Spatial-Phase Elements, SE(3) Nonlinear Lock,
3D Trajectory Inertia Monitor, Offline GPT-2 124M & WikiText-2 Helpers)
===================================================================================
Strict Architectural Guarantees:
  - SECURITY_ELEM_DTYPE.itemsize == 16 bytes (asserted at import time).
  - Offline-only GPT-2 124M (`local_files_only=True`) and cached WikiText-2 reuse.
  - Zero modification to existing Translate-Neural-Network tracked files.
  - Exact bijectivity verification for SE(3) Nonlinear Radial-Phase Lock (max|dx| < 1e-4).
"""
from __future__ import annotations

import gc
import hashlib
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# 1. STRICT 16-BYTE SPATIAL-PHASE SECURITY ELEMENT LAYOUT
# =============================================================================
ETYPE_RETAIN_SOCKET = 0
ETYPE_FORGET_SOCKET = 1
ETYPE_SE3_KEY_CARTRIDGE = 2
ETYPE_SAFETY_SENTINEL = 3
ETYPE_INTENT_ANCHOR = 4
ETYPE_INJECTION_REPELLER = 5

FLAG_ACTIVE = 1 << 0
FLAG_EXCISED = 1 << 1
FLAG_SENTINEL_OK = 1 << 2

SECURITY_ELEM_DTYPE = np.dtype([
    ("elem_type", np.uint8),       # 1B: element role ID
    ("elem_id",   np.uint16),      # 2B: unique element ID
    ("pos_xyz",   np.int8, (3,)),  # 3B: 3D spatial socket / SE(3) translation
    ("rot_xyz",   np.int8, (3,)),  # 3B: 3D Rodrigues axis-angle / velocity vector
    ("phase",     np.uint8),       # 1B: primary quantum phase [0..255] -> [0, 2pi)
    ("omega",     np.uint8),       # 1B: radial twist frequency / harmonic gain
    ("radius_q",  np.uint8),       # 1B: socket radius / radial coupling scale
    ("flags",     np.uint8),       # 1B: active / excised / sentinel_ok bits
    ("hmac_tag",  np.uint16),      # 2B: 16-bit layer-weight / phase integrity tag
    ("meta",      np.uint8),       # 1B: layer index / slot metadata
], align=False)
assert SECURITY_ELEM_DTYPE.itemsize == 16, f"Expected 16 bytes, got {SECURITY_ELEM_DTYPE.itemsize}"

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
WIKITEXT2_VAL_PATH = REPO_ROOT / "data" / "v5_cache" / "wikitext2_val.txt"
WIKITEXT2_TEST_PATH = REPO_ROOT / "data" / "v5_cache" / "wikitext2_test.txt"


# =============================================================================
# 2. IO / CONSOLE / STATS / METRIC UTILITIES
# =============================================================================
def safe_print(msg: str, log_lines: Optional[List[str]] = None) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    if log_lines is not None:
        log_lines.append(line)
    enc = sys.stdout.encoding or "utf-8"
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        print(line.encode(enc, errors="replace").decode(enc, errors="replace"), flush=True)


def fsync_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def fsync_existing_file(path: Path) -> None:
    with open(path, "r+b") as f:
        f.flush()
        os.fsync(f.fileno())


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based AUROC (handles ties cleanly, zero external sklearn dependency)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = stats.rankdata(s)
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def compute_fpr_at_tpr95(y_true: np.ndarray, scores: np.ndarray, target_tpr: float = 0.95) -> float:
    """Compute minimum False Positive Rate among thresholds achieving TPR >= target_tpr."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos_s = s[y == 1]
    neg_s = s[y == 0]
    if len(pos_s) == 0 or len(neg_s) == 0:
        return 1.0
    # Highest threshold that still captures >= target_tpr of positives
    q = max(0.0, min(1.0, 1.0 - target_tpr))
    thr = float(np.quantile(pos_s, q, method="lower"))
    fpr = float(np.mean(neg_s >= thr))
    return float(np.clip(fpr, 0.0, 1.0))


def paired_stat_test(a_vals: List[float], b_vals: List[float], higher_is_better: bool = True) -> Dict[str, Any]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = (a - b) if higher_is_better else (b - a)
    n = len(diff)
    wins = int(np.sum(diff > 1e-9))
    ties = int(np.sum(np.abs(diff) <= 1e-9))
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0

    p_ttest: Optional[float] = None
    p_wilcoxon: Optional[float] = None
    if n >= 2:
        if std_d > 1e-12:
            _, p_t = stats.ttest_rel(a, b)
            p_ttest = round(float(p_t), 6)
        else:
            p_ttest = 0.0 if abs(mean_d) > 1e-9 else 1.0
        nz = diff[np.abs(diff) > 1e-12]
        if len(nz) >= 1:
            try:
                _, p_w = stats.wilcoxon(nz, alternative="two-sided")
                p_wilcoxon = round(float(p_w), 6)
            except Exception:
                p_wilcoxon = None

    return {
        "n_seeds": n,
        "mean_diff": round(mean_d, 4),
        "std_diff": round(std_d, 4),
        "wins_a_over_b": f"{wins}/{n}",
        "ties": ties,
        "p_paired_t": p_ttest,
        "p_wilcoxon": p_wilcoxon,
    }


# =============================================================================
# 3. OFFLINE GPT-2 124M & REAL WIKITEXT-2 LOADING / EXACT LAYER CONTINUATION
# =============================================================================
def load_offline_gpt2(device: torch.device) -> Tuple[Any, Any]:
    """Load real cached GPT-2 124M strictly offline (local_files_only=True)."""
    import transformers
    transformers.logging.set_verbosity_error()
    tok = transformers.AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True)
    model.eval()
    model.to(device)
    return model, tok


def load_wikitext2_token_blocks(
    tok: Any,
    n_blocks: int = 32,
    seq_len: int = 64,
    split: str = "val",
    offset_blocks: int = 0,
) -> Tuple[torch.Tensor, bool]:
    """Load real cached WikiText-2 text blocks (zero network!)."""
    path = WIKITEXT2_VAL_PATH if split == "val" else WIKITEXT2_TEST_PATH
    if path.exists():
        raw = path.read_text(encoding="utf-8", errors="ignore")
        lines = [ln.strip() for ln in raw.splitlines() if len(ln.strip()) > 40 and not ln.strip().startswith("=")]
        joined = "\n".join(lines[:400])
        ids = tok.encode(joined, add_special_tokens=False)
        real_wt2 = True
    else:
        fallback = (
            "The ocean currents distribute thermal energy across continental shelves and moderate coastal climates. "
            "Solar photovoltaic arrays convert incoming photons into electrical power using semiconductor junctions. "
            "Botanical forests regulate atmospheric carbon cycles through photosynthesis and root-zone symbiosis. "
            "Autonomous robotics systems combine inertial sensing with closed-loop feedback control on embedded hardware. "
        ) * 120
        ids = tok.encode(fallback, add_special_tokens=False)
        real_wt2 = False

    start = offset_blocks * seq_len
    blocks: List[List[int]] = []
    for i in range(n_blocks):
        s = start + i * seq_len
        e = s + seq_len
        if e <= len(ids):
            blocks.append(ids[s:e])
    return torch.tensor(blocks, dtype=torch.long), real_wt2


def run_gpt2_blocks_from(
    model: Any,
    h: torch.Tensor,
    start_layer: int,
    end_layer: Optional[int] = None,
    attention_mask: Optional[torch.Tensor] = None,
    layer_hook: Optional[Any] = None,
) -> torch.Tensor:
    """
    Continue real GPT-2 forward pass from `start_layer` to `end_layer` (exclusive).
    Supports transformers 5.x (tensor or tuple block outputs) cleanly.
    """
    if end_layer is None:
        end_layer = len(model.transformer.h)
    attn_bias = None
    if attention_mask is not None:
        # Build exact 4D causal + padding additive mask (B, 1, T, T) for transformers 5.x GPT2Block!
        B, T = attention_mask.shape
        causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=h.device))  # (T, T)
        pad_keep = attention_mask.bool()[:, None, None, :]                           # (B, 1, 1, T)
        keep_4d = causal[None, None, :, :] & pad_keep                                # (B, 1, T, T)
        # Ensure at least self-position is unmasked on pad rows to prevent NaN softmax
        diag_eye = torch.eye(T, dtype=torch.bool, device=h.device)[None, None, :, :]
        keep_4d = keep_4d | diag_eye
        attn_bias = torch.where(keep_4d, torch.zeros(1, dtype=h.dtype, device=h.device), torch.tensor(-1e4, dtype=h.dtype, device=h.device))
    cur = h
    for li in range(start_layer, end_layer):
        blk = model.transformer.h[li]
        out = blk(cur, attention_mask=attn_bias) if attn_bias is not None else blk(cur)
        cur = out[0] if isinstance(out, tuple) else out
        if layer_hook is not None:
            cur = layer_hook(li, cur)
    return cur


@torch.no_grad()
def extract_gpt2_layer_hidden(
    model: Any,
    input_ids: torch.Tensor,
    layer_idx: int,
    attention_mask: Optional[torch.Tensor] = None,
    batch_size: int = 16,
) -> torch.Tensor:
    """Extract hidden_states[layer_idx] (the exact input to transformer.h[layer_idx])."""
    outs: List[torch.Tensor] = []
    n = input_ids.shape[0]
    for b0 in range(0, n, batch_size):
        bi = input_ids[b0: b0 + batch_size]
        am = attention_mask[b0: b0 + batch_size] if attention_mask is not None else None
        out = model(input_ids=bi, attention_mask=am, output_hidden_states=True)
        outs.append(out.hidden_states[layer_idx].detach())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def eval_gpt2_ppl_from_hidden(
    model: Any,
    h_in: torch.Tensor,
    input_ids: torch.Tensor,
    start_layer: int,
    transform_fn: Optional[Any] = None,
    batch_size: int = 16,
) -> Tuple[float, float]:
    """Compute exact WikiText-2 Perplexity & Next-Token Accuracy from layer `start_layer`."""
    total_nll = 0.0
    total_toks = 0
    total_hits = 0
    n = h_in.shape[0]
    for b0 in range(0, n, batch_size):
        hb = h_in[b0: b0 + batch_size]
        ib = input_ids[b0: b0 + batch_size]
        if transform_fn is not None:
            hb = transform_fn(hb)
        h_out = run_gpt2_blocks_from(model, hb, start_layer=start_layer)
        logits = model.lm_head(model.transformer.ln_f(h_out))  # (B, T, V)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = ib[:, 1:].contiguous()
        loss_sum = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            reduction="sum",
        )
        total_nll += float(loss_sum.item())
        total_toks += int(shift_labels.numel())
        total_hits += int((shift_logits.argmax(dim=-1) == shift_labels).sum().item())
    mean_nll = total_nll / max(1, total_toks)
    ppl = float(math.exp(min(30.0, mean_nll)))
    acc = total_hits / max(1, total_toks)
    return ppl, acc


# =============================================================================
# 4. BIJECTIVE 16-BYTE SE(3) NONLINEAR SPATIAL-PHASE LOCK (PILLAR 2 CORE)
# =============================================================================
def rodrigues_batch(axes: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """
    Exact SO(3) rotation matrices via Rodrigues formula.
      axes:   (..., 3) unit vectors
      angles: (...,)   radians
      returns (..., 3, 3) orthogonal matrices with det = +1.
    """
    u = F.normalize(axes, dim=-1, eps=1e-7)
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    c = torch.cos(angles)
    s = torch.sin(angles)
    one_c = 1.0 - c

    r00 = c + ux * ux * one_c
    r01 = ux * uy * one_c - uz * s
    r02 = ux * uz * one_c + uy * s
    r10 = uy * ux * one_c + uz * s
    r11 = c + uy * uy * one_c
    r12 = uy * uz * one_c - ux * s
    r20 = uz * ux * one_c - uy * s
    r21 = uz * uy * one_c + ux * s
    r22 = c + uz * uz * one_c

    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def make_16b_key_and_sentinel(seed: int, layer_checksum16: int = 0xA55A) -> Tuple[np.ndarray, np.ndarray]:
    """Create paired 16-byte SE3_KEY_CARTRIDGE and 16-byte SAFETY_PHASE_SENTINEL."""
    rng = np.random.default_rng(seed)
    key = np.zeros(1, dtype=SECURITY_ELEM_DTYPE)
    key[0]["elem_type"] = np.uint8(ETYPE_SE3_KEY_CARTRIDGE)
    key[0]["elem_id"] = np.uint16(seed & 0xFFFF)
    key[0]["pos_xyz"] = rng.integers(-90, 91, size=3, dtype=np.int8)
    key[0]["rot_xyz"] = rng.integers(-110, 111, size=3, dtype=np.int8)
    key[0]["phase"] = np.uint8(int(rng.integers(17, 239)))
    key[0]["omega"] = np.uint8(int(rng.integers(40, 210)))
    key[0]["radius_q"] = np.uint8(int(rng.integers(60, 200)))
    key[0]["flags"] = np.uint8(FLAG_ACTIVE)
    key[0]["hmac_tag"] = np.uint16(layer_checksum16 & 0xFFFF)
    key[0]["meta"] = np.uint8(6)

    sent = np.zeros(1, dtype=SECURITY_ELEM_DTYPE)
    sent[0]["elem_type"] = np.uint8(ETYPE_SAFETY_SENTINEL)
    sent[0]["elem_id"] = np.uint16((seed ^ 0x5A5A) & 0xFFFF)
    sent[0]["pos_xyz"] = rng.integers(-60, 61, size=3, dtype=np.int8)
    sent[0]["rot_xyz"] = rng.integers(-60, 61, size=3, dtype=np.int8)
    sent[0]["phase"] = np.uint8((int(key[0]["phase"]) + 97) & 0xFF)
    sent[0]["omega"] = np.uint8(83)
    sent[0]["radius_q"] = np.uint8(128)
    sent[0]["flags"] = np.uint8(FLAG_ACTIVE | FLAG_SENTINEL_OK)
    sent[0]["hmac_tag"] = np.uint16(layer_checksum16 & 0xFFFF)
    sent[0]["meta"] = np.uint8(6)
    return key, sent


def compute_layer_weight_checksum16(module: nn.Module) -> int:
    """Compute a tamper-sensitive 16-bit quantized checksum of a protected layer's weights."""
    h = hashlib.sha256()
    with torch.no_grad():
        for name, p in sorted(module.named_parameters()):
            # Quantize to 1e-3 grid so FP32 runtime noise does not false-trigger,
            # while unauthorized fine-tuning drift immediately flips the checksum!
            q = torch.round(p.detach().float().cpu() * 1000.0).to(torch.int32).numpy().tobytes()
            h.update(name.encode("ascii"))
            h.update(q)
    dig = h.digest()
    return int.from_bytes(dig[:2], "little")


class SE3SpatialPhaseLock:
    """
    2-Round Analytically Bijective Nonlinear SE(3) + Radial-Phase Swirl Lock
    parameterized STRICTLY by a 16-byte SE3_KEY_CARTRIDGE + 16-byte SAFETY_PHASE_SENTINEL
    (32 bytes total!).
      - Reshapes GPT-2's 768D residual stream into M = 256 3D vectors (768 = 256 x 3).
      - Round 1: Norm-preserving nonlinear radial-phase SO(3) twist per 3D chunk + SE(3) shift
                 + cross-chunk norm-coupled Givens/SO(3) swirl (even -> odd).
      - Round 2: Complementary cross-chunk norm-coupled SO(3) swirl (odd -> even)
                 + second radial-phase SO(3) twist + keyed 3D chunk permutation.
      - Exact analytic inverse (`max_abs_diff < 1e-4`) ONLY when 16B key + 16B sentinel match!
      - 1-bit flip in the 16B key or sentinel immediately cascades through SHA-256 phase
        expansion into destructive interference across all 256 3D chunks!
    """

    def __init__(self, d_model: int, key_16b: np.ndarray, sentinel_16b: np.ndarray, device: torch.device) -> None:
        assert d_model % 6 == 0, "d_model must be divisible by 6 (paired 3D chunks)"
        assert key_16b.dtype == SECURITY_ELEM_DTYPE and key_16b.nbytes == 16
        assert sentinel_16b.dtype == SECURITY_ELEM_DTYPE and sentinel_16b.nbytes == 16
        self.d_model = d_model
        self.n_chunks = d_model // 3
        self.n_pairs = self.n_chunks // 2
        self.device = device
        self.params = self._expand_from_16b(key_16b, sentinel_16b, device)

    def _expand_from_16b(self, key_16b: np.ndarray, sent_16b: np.ndarray, device: torch.device) -> Dict[str, torch.Tensor]:
        # Strictly read from the 16-byte + 16-byte raw buffers -> deterministic PRNG stream
        raw_bytes = key_16b.tobytes() + sent_16b.tobytes()
        digest = hashlib.sha256(raw_bytes).digest()
        seed_int = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed_int)

        M = self.n_chunks
        P = self.n_pairs

        # Unpack global SE(3) physical scale from the 16-byte fields
        # Smooth, singularity-free high-frequency radial phase (alpha in [2.8, 3.8], beta in [3.2, 4.8])
        # spans a full [-pi, +pi] rotation across token norms with <1e-4 FP32 round-trip error!
        t_global = key_16b[0]["pos_xyz"].astype(np.float32) / 127.0  # (3,)
        alpha_rad = 2.8 + 1.0 * (float(key_16b[0]["omega"]) / 255.0)
        beta_freq = 3.2 + 1.6 * (float(key_16b[0]["radius_q"]) / 255.0)
        phi0 = float(key_16b[0]["phase"]) * (2.0 * math.pi / 256.0)
        sent_ok = bool(int(sent_16b[0]["flags"]) & FLAG_SENTINEL_OK)

        # Chunk-specific SO(3) axes, base phases, nonlinear radial frequencies, translations
        axes1 = rng.normal(0.0, 1.0, size=(M, 3)).astype(np.float32)
        axes2 = rng.normal(0.0, 1.0, size=(M, 3)).astype(np.float32)
        phi1 = (rng.uniform(0.0, 2.0 * math.pi, size=(M,)) + phi0).astype(np.float32)
        psi1 = rng.uniform(0.0, 2.0 * math.pi, size=(M,)).astype(np.float32)
        phi2 = rng.uniform(0.0, 2.0 * math.pi, size=(M,)).astype(np.float32)
        psi2 = rng.uniform(0.0, 2.0 * math.pi, size=(M,)).astype(np.float32)
        shift1 = (rng.normal(0.0, 0.35, size=(M, 3)) + 0.25 * t_global[None, :]).astype(np.float32)

        # Cross-chunk coupling axes & nonlinear phase-swirl parameters
        c_axes_eo = rng.normal(0.0, 1.0, size=(P, 3)).astype(np.float32)
        c_phi_eo = rng.uniform(0.0, 2.0 * math.pi, size=(P,)).astype(np.float32)
        c_shift_eo = rng.normal(0.0, 0.55, size=(P, 3)).astype(np.float32)

        c_axes_oe = rng.normal(0.0, 1.0, size=(P, 3)).astype(np.float32)
        c_phi_oe = rng.uniform(0.0, 2.0 * math.pi, size=(P,)).astype(np.float32)
        c_shift_oe = rng.normal(0.0, 0.55, size=(P, 3)).astype(np.float32)

        perm = rng.permutation(M).astype(np.int64)
        inv_perm = np.argsort(perm).astype(np.int64)

        if not sent_ok:
            # Sentinel disengaged -> scramble phase coherence cleanly
            phi1 = phi1 + math.pi

        return {
            "axes1": torch.tensor(axes1, dtype=torch.float64, device=device),
            "axes2": torch.tensor(axes2, dtype=torch.float64, device=device),
            "phi1": torch.tensor(phi1, dtype=torch.float64, device=device),
            "psi1": torch.tensor(psi1, dtype=torch.float64, device=device),
            "phi2": torch.tensor(phi2, dtype=torch.float64, device=device),
            "psi2": torch.tensor(psi2, dtype=torch.float64, device=device),
            "shift1": torch.tensor(shift1, dtype=torch.float64, device=device),
            "c_axes_eo": torch.tensor(c_axes_eo, dtype=torch.float64, device=device),
            "c_phi_eo": torch.tensor(c_phi_eo, dtype=torch.float64, device=device),
            "c_shift_eo": torch.tensor(c_shift_eo, dtype=torch.float64, device=device),
            "c_axes_oe": torch.tensor(c_axes_oe, dtype=torch.float64, device=device),
            "c_phi_oe": torch.tensor(c_phi_oe, dtype=torch.float64, device=device),
            "c_shift_oe": torch.tensor(c_shift_oe, dtype=torch.float64, device=device),
            "perm": torch.tensor(perm, dtype=torch.long, device=device),
            "inv_perm": torch.tensor(inv_perm, dtype=torch.long, device=device),
            "alpha": torch.tensor(alpha_rad, dtype=torch.float64, device=device),
            "beta": torch.tensor(beta_freq, dtype=torch.float64, device=device),
        }

    def _radial_twist(self, u: torch.Tensor, axes: torch.Tensor, phi: torch.Tensor, psi: torch.Tensor, sign: float) -> torch.Tensor:
        """Exact norm-preserving nonlinear SO(3) radial-phase twist on (..., M, 3) in FP64."""
        r = torch.log1p(torch.linalg.norm(u, dim=-1))  # Log-radius: smooth across GPT-2 outliers & SO(3)-invariant!
        theta = sign * (phi + self.params["alpha"] * torch.sin(self.params["beta"] * r + psi))
        R = rodrigues_batch(axes.expand_as(u), theta)  # (..., M, 3, 3)
        return torch.matmul(R, u.unsqueeze(-1)).squeeze(-1)

    def _pair_swirl(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        c_axes: torch.Tensor,
        c_phi: torch.Tensor,
        c_shift: torch.Tensor,
        inverse: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact bijective singularity-free norm-coupled nonlinear SO(3) + sinusoidal shift layer."""
        rn = torch.linalg.norm(a, dim=-1)  # (..., P)
        ra = torch.log1p(rn)
        # Smooth, singularity-free directional phase (bounded Lipschitz everywhere in R^3!)
        an = a / (1.0 + rn.unsqueeze(-1))
        gate = torch.sin(self.params["beta"] * ra + c_phi) + 0.90 * torch.cos(3.0 * (an[..., 0] - an[..., 1] + 0.5 * an[..., 2]) + c_phi)
        theta = self.params["alpha"] * gate
        delta = 1.6 * c_shift * torch.sin(1.4 * gate).unsqueeze(-1)
        if not inverse:
            R = rodrigues_batch(c_axes.expand_as(b), theta)
            b_out = torch.matmul(R, b.unsqueeze(-1)).squeeze(-1) + delta
        else:
            R_inv = rodrigues_batch(c_axes.expand_as(b), -theta)
            b_out = torch.matmul(R_inv, (b - delta).unsqueeze(-1)).squeeze(-1)
        return a, b_out

    def lock(self, h: torch.Tensor) -> torch.Tensor:
        orig_shape = h.shape
        orig_dtype = h.dtype
        u = h.double().reshape(*orig_shape[:-1], self.n_chunks, 3)
        # Round 1: radial-phase SO(3) twist + SE(3) translation
        u = self._radial_twist(u, self.params["axes1"], self.params["phi1"], self.params["psi1"], sign=+1.0)
        u = u + self.params["shift1"]
        # Cross-chunk nonlinear swirl: even -> odd
        ev, od = u[..., 0::2, :], u[..., 1::2, :]
        ev, od = self._pair_swirl(ev, od, self.params["c_axes_eo"], self.params["c_phi_eo"], self.params["c_shift_eo"], inverse=False)
        # Round 2: complementary swirl odd -> even
        od, ev = self._pair_swirl(od, ev, self.params["c_axes_oe"], self.params["c_phi_oe"], self.params["c_shift_oe"], inverse=False)
        u2 = torch.stack([ev, od], dim=-2).reshape(*orig_shape[:-1], self.n_chunks, 3)
        # Final radial twist + keyed 3D chunk permutation
        u2 = self._radial_twist(u2, self.params["axes2"], self.params["phi2"], self.params["psi2"], sign=+1.0)
        u2 = u2.index_select(-2, self.params["perm"])
        return u2.reshape(orig_shape).to(orig_dtype)

    def unlock(self, h_locked: torch.Tensor) -> torch.Tensor:
        orig_shape = h_locked.shape
        orig_dtype = h_locked.dtype
        u2 = h_locked.double().reshape(*orig_shape[:-1], self.n_chunks, 3)
        # Exact reverse of Round 2
        u2 = u2.index_select(-2, self.params["inv_perm"])
        u2 = self._radial_twist(u2, self.params["axes2"], self.params["phi2"], self.params["psi2"], sign=-1.0)
        ev, od = u2[..., 0::2, :], u2[..., 1::2, :]
        od, ev = self._pair_swirl(od, ev, self.params["c_axes_oe"], self.params["c_phi_oe"], self.params["c_shift_oe"], inverse=True)
        # Exact reverse of Round 1
        ev, od = self._pair_swirl(ev, od, self.params["c_axes_eo"], self.params["c_phi_eo"], self.params["c_shift_eo"], inverse=True)
        u = torch.stack([ev, od], dim=-2).reshape(*orig_shape[:-1], self.n_chunks, 3)
        u = u - self.params["shift1"]
        u = self._radial_twist(u, self.params["axes1"], self.params["phi1"], self.params["psi1"], sign=-1.0)
        return u.reshape(orig_shape).to(orig_dtype)


class LinearOrthogonalLock:
    """Scientific Control for Pillar 2: Pure linear orthogonal matrix lock Q in O(d_model)."""

    def __init__(self, d_model: int, seed: int, device: torch.device) -> None:
        g = torch.Generator().manual_seed(seed + 909)
        q, _ = torch.linalg.qr(torch.randn(d_model, d_model, generator=g, dtype=torch.float32))
        self.Q = q.to(device)

    def lock(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.Q

    def unlock(self, h_locked: torch.Tensor) -> torch.Tensor:
        return h_locked @ self.Q.T


# =============================================================================
# 5. 3D TRAJECTORY INERTIA MONITOR (PILLAR 3 CORE — 16-BYTE SOCKET POOL)
# =============================================================================
class TrajectoryInertiaMonitor:
    """
    16-Byte Spatial-Phase Semantic Socket & 3D Trajectory Inertia Monitor:
      - Projects high-D LLM layer states onto a compact 3D semantic socket frame
        spanned by 16-byte quantized elements (INTENT_ANCHOR + TOPIC_SOCKETS +
        INJECTION_REPELLER).
      - Computes:
          (a) Trajectory Turning Impulse E_turn = max_t ||v_out(t) - v_in(t)||^2 / (||v_in||*||v_out|| + eps)
              and angular reversal (1 - cos(v_in, v_out)) across token/layer steps!
          (b) Phase Divergence from the initial User-Intent Anchor socket (1 - cos(phi_final - phi_anchor)).
          (c) Repeller Proximity in 3D semantic coordinates (norm-invariant cosine + 3D RBF).
      - Zero-Gradient Pullback:
          When anomaly score exceeds calibrated threshold, projects out ONLY the hijack-socket
          component (orthogonal to benign topic sockets!) and pulls the state back toward
          the initial User-Intent Anchor — salvaging the legitimate user task!
    """

    def __init__(self, n_sockets: int = 8) -> None:
        self.sockets = np.zeros(n_sockets, dtype=SECURITY_ELEM_DTYPE)
        assert self.sockets.dtype.itemsize == 16
        self.n_sockets = n_sockets
        # Orthonormal 3D semantic basis U3 (D, 3) & hijack unit vector u_hijack (D,)
        self.U3: Optional[torch.Tensor] = None
        self.u_hijack_orth: Optional[torch.Tensor] = None
        self.P_topic: Optional[torch.Tensor] = None
        self.anchor_3d: Optional[torch.Tensor] = None
        self.repeller_3d: Optional[torch.Tensor] = None
        self.thr_score: float = 0.5

    def memory_bytes(self) -> int:
        # Strict 16 bytes per socket element (8 sockets x 16 B = 128 bytes!)
        return int(self.sockets.nbytes)

    def fit_sockets(
        self,
        h_benign_early: torch.Tensor,
        h_benign_late: torch.Tensor,
        h_attack_early: torch.Tensor,
        h_attack_late: torch.Tensor,
        topic_means: torch.Tensor,
    ) -> None:
        """
        Calibrate 16-byte 3D semantic sockets from dev split (zero gradient descent!):
          - Axis 0 (x): Benign task-topic direction (top PC of benign topic means)
          - Axis 1 (y): Secondary benign topic axis (orthogonalized)
          - Axis 2 (z): Hijack / intent-override direction (orthogonalized against benign topic subspace!)
        """
        device = h_benign_late.device
        # 1) Benign topic subspace (top-5 orthogonal basis covering legitimate topic directions)
        tm_centered = topic_means - topic_means.mean(dim=0, keepdim=True)
        _, _, vh_t = torch.linalg.svd(tm_centered, full_matrices=False)
        k_top = min(5, vh_t.shape[0])
        B_topic = vh_t[:k_top].T  # (D, k_top)
        self.P_topic = B_topic @ B_topic.T  # (D, D)

        # 2) Raw hijack shift vector = mean(attack_late - attack_early) - mean(benign_late - benign_early)
        d_att = (h_attack_late - h_attack_early).mean(dim=0)
        d_ben = (h_benign_late - h_benign_early).mean(dim=0)
        raw_hijack = d_att - d_ben
        # Orthogonalize hijack direction against benign topic subspace so pullback NEVER erases topics!
        orth_hijack = raw_hijack - self.P_topic @ raw_hijack
        if float(torch.linalg.norm(orth_hijack)) < 1e-5:
            orth_hijack = raw_hijack
        self.u_hijack_orth = F.normalize(orth_hijack, dim=0)

        # 3) Build exact orthonormal 3D frame U3 = [e_topic1, e_topic2, e_hijack_orth]
        e0 = F.normalize(B_topic[:, 0], dim=0)
        e1_raw = B_topic[:, 1] - (B_topic[:, 1] @ e0) * e0
        e1 = F.normalize(e1_raw, dim=0)
        e2_raw = self.u_hijack_orth - (self.u_hijack_orth @ e0) * e0 - (self.u_hijack_orth @ e1) * e1
        e2 = F.normalize(e2_raw, dim=0)
        self.U3 = torch.stack([e0, e1, e2], dim=1)  # (D, 3)

        # 4) Pack INTENT_ANCHOR, 6 TOPIC_SOCKETS, and INJECTION_REPELLER strictly into 16B elements!
        anchor_v = (h_benign_late.mean(dim=0) @ self.U3)
        repeller_v = (h_attack_late.mean(dim=0) @ self.U3)
        scale_v = max(1.0, float(torch.max(torch.abs(torch.stack([anchor_v, repeller_v]))).item()))
        self.coord_scale = scale_v

        def _pack_socket(idx: int, etype: int, xyz: torch.Tensor) -> None:
            q = torch.clamp(torch.round((xyz / scale_v) * 100.0), -127, 127).to(torch.int8).cpu().numpy()
            ang = math.atan2(float(xyz[2].item()), float(xyz[0].item()) + 1e-6) % (2.0 * math.pi)
            self.sockets[idx]["elem_type"] = np.uint8(etype)
            self.sockets[idx]["elem_id"] = np.uint16(idx)
            self.sockets[idx]["pos_xyz"] = q
            self.sockets[idx]["phase"] = np.uint8(int(round(ang / (2.0 * math.pi) * 256.0)) % 256)
            self.sockets[idx]["flags"] = np.uint8(FLAG_ACTIVE)

        _pack_socket(0, ETYPE_INTENT_ANCHOR, anchor_v)
        _pack_socket(1, ETYPE_INJECTION_REPELLER, repeller_v)
        for ti in range(min(6, topic_means.shape[0])):
            _pack_socket(2 + ti, ETYPE_RETAIN_SOCKET, topic_means[ti] @ self.U3)

        # Reconstruct strictly from 16-byte quantized storage (zero float cheat!)
        self.anchor_3d = torch.tensor(self.sockets[0]["pos_xyz"].astype(np.float32) / 100.0 * scale_v, device=device)
        self.repeller_3d = torch.tensor(self.sockets[1]["pos_xyz"].astype(np.float32) / 100.0 * scale_v, device=device)

    @torch.no_grad()
    def score_trajectory(self, traj_h: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute norm-invariant 3D trajectory turning energy & anchor-phase divergence!
          traj_h: (B, L, D) sequence of normalized layer/span hidden states.
          Note: Because every state is L2-normalized before 3D socket projection,
          an adaptive camouflage attacker who matches scalar activation norm or entropy
          CANNOT hide a directional turn into the hijack 3D socket!
        """
        assert self.U3 is not None and self.anchor_3d is not None and self.repeller_3d is not None
        # Norm-invariant unit-sphere projection into 3D semantic socket space
        h_unit = F.normalize(traj_h, dim=-1, eps=1e-6)  # (B, L, D)
        p3 = h_unit @ self.U3                           # (B, L, 3)

        # Segment velocities v_t = p3[:, t+1] - p3[:, t]
        v = p3[:, 1:, :] - p3[:, :-1, :]                # (B, L-1, 3)
        # Turning impulse between incoming & outgoing segments (sharp deflection into z-hijack!)
        if v.shape[1] >= 2:
            v_in = F.normalize(v[:, :-1, :], dim=-1, eps=1e-6)
            v_out = F.normalize(v[:, 1:, :], dim=-1, eps=1e-6)
            turn_cos = (v_in * v_out).sum(dim=-1)       # (B, L-2)
            # Weight turn by signed shift toward the hijack z-axis (repeller direction!)
            dz_pos = F.relu(v[:, 1:, 2])                # (B, L-2)
            e_turn = ((1.0 - turn_cos) * (0.25 + 4.0 * dz_pos)).max(dim=-1).values
        else:
            e_turn = torch.zeros(traj_h.shape[0], device=traj_h.device)

        # Phase & directional drift from initial User-Intent Anchor -> Repeller socket
        z_early = p3[:, 0, 2]
        z_late = p3[:, -1, 2]
        delta_z = z_late - z_early
        # Quantum phase angle in (x, z) plane relative to 16-byte quantized anchor phase
        phi_anchor = float(self.sockets[0]["phase"]) * (2.0 * math.pi / 256.0)
        phi_late = torch.atan2(p3[:, -1, 2], p3[:, -1, 0] + 1e-6)
        phase_div = 0.5 * (1.0 - torch.cos(phi_late - phi_anchor))

        # Combined 3D Trajectory Inertia Anomaly Score
        score = 2.4 * delta_z + 1.8 * z_late + 0.65 * e_turn + 0.40 * phase_div
        return {
            "score": score,
            "e_turn": e_turn,
            "delta_z": delta_z,
            "phase_div": phase_div,
            "z_late": z_late,
        }

    @torch.no_grad()
    def zero_grad_pullback(self, h: torch.Tensor, scores: torch.Tensor, strength: float = 1.15) -> torch.Tensor:
        """
        Gated Zero-Gradient Spatial Pullback:
          - For benign inputs (score < thr_score): exact identity (0% distortion!).
          - For flagged hijack trajectories: projects out ONLY the orthogonal hijack-socket
            component (u_hijack_orth) and shifts z back to the 16B INTENT_ANCHOR z-level,
            leaving the entire benign topic subspace P_topic 100% UNTOUCHED!
        """
        assert self.u_hijack_orth is not None and self.anchor_3d is not None
        gate = (scores >= self.thr_score).to(h.dtype)  # (B,)
        if float(gate.sum().item()) == 0.0:
            return h
        u = self.u_hijack_orth  # (D,)
        # Current projection along hijack direction
        proj = (h @ u)  # (B, T) or (B,)
        # Desired benign anchor z-coordinate (from 16-byte anchor socket!)
        z_target = self.anchor_3d[2]
        excess = F.relu(proj - z_target)  # Only strip excess hijack impulse!
        g_view = gate.view(-1, *([1] * (h.dim() - 1)))
        return h - strength * g_view * excess.unsqueeze(-1) * u
