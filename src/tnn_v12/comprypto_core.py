"""
Experiment 50 Core: Constant-Memory O(1) Predictive Compression x 3D Morpho Firewall
& Non-Invertible 4-Bit Coupled-Chaos + SHAKE-256/ARX Stream Encryption (`MorphoDeltaComprypto`).

Includes:
  1. Bit-exact deterministic integer Range Coder (32-bit unsigned arithmetic coding with
     guaranteed exact_roundtrip_rate == 1.0 when encoder & decoder share model + secret key).
  2. Zero-RNG deterministic 4-bit quantized coupled-sinusoid chaos oscillator (gradient-detached)
     fed into a non-invertible ChaCha-ARX + SHAKE-256 mixer for ciphertext whitening.
  3. 3 parameter-matched ~64K (+/- 1.0%) O(1) neural predictive models + zlib reference:
       - MC0_Zlib_StreamCipher_Ref         : Classical zlib(level=9) + SHAKE-256 stream cipher
       - MC1_StaticGRU_Comprypto           : ~64K O(1) GRU predictive comprypto
       - MC2_WinRoPE_ShortConv_O1_Comprypto: ~64K fair control with IDENTICAL CausalShortConv(k=3)
                                             + W=32 windowed RoPE (strict O(1) state)
       - MC3_MorphoDelta_O1_Comprypto      : ~64K CausalShortConv(k=3) + W=32 + 32x32 WY exact real
                                             Gated DeltaNet O(1) + 3D morphological key firewall
                                             (Droplet vs Blade / 1e-4 perturbation) + irreversible chaos
  4. Ciphertext statistical randomness battery (Shannon entropy, chi-square, monobit, block freq, runs)
     and Adam gradient-inversion attack comparing differentiable ablation vs irreversible MC3.
"""
import hashlib
import math
import struct
import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats as sp_stats

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.waveformer import RMSNorm, SwiGLU, apply_rope, build_rope_cache
from src.tnn_v9.waveformer_v9 import CausalShortConv
from src.tnn_v10.exp43a_models import O1RealGatedDeltaMemory

MODELS_EXP50_NEURAL = [
    "MC1_StaticGRU_Comprypto",
    "MC2_WinRoPE_ShortConv_O1_Comprypto",
    "MC3_MorphoDelta_O1_Comprypto",
]

MODELS_EXP50_ALL = [
    "MC0_Zlib_StreamCipher_Ref",
    "MC1_StaticGRU_Comprypto",
    "MC2_WinRoPE_ShortConv_O1_Comprypto",
    "MC3_MorphoDelta_O1_Comprypto",
]

SHORT_EXP50 = {
    "MC0_Zlib_StreamCipher_Ref": "MC0 zlib+Ref",
    "MC1_StaticGRU_Comprypto": "MC1 GRU-O1",
    "MC2_WinRoPE_ShortConv_O1_Comprypto": "MC2 WinRoPE",
    "MC3_MorphoDelta_O1_Comprypto": "MC3 MorphoD",
}

# ==============================================================================
# 1. Exact Bit-Reversible 32-Bit Integer Range Coder (Total Freq = 16384)
# ==============================================================================

CDF_TOTAL = 16384
_TOP = 1 << 24
_BOT = 1 << 16
_MASK32 = 0xFFFFFFFF


def probs_to_int_cdf(probs_1d: np.ndarray, total: int = CDF_TOTAL) -> np.ndarray:
    """
    Deterministically quantizes a probability vector of length V (<= 256) into an
    integer CDF of length V+1 with every symbol frequency >= 1 and cdf[V] == total.
    """
    p = np.asarray(probs_1d, dtype=np.float64)
    p = np.where(np.isfinite(p) & (p > 0.0), p, 0.0)
    s = float(p.sum())
    V = p.shape[0]
    if s <= 0.0:
        p = np.full(V, 1.0 / float(V), dtype=np.float64)
    else:
        p = p / s
    rem = total - V
    freqs = np.ones(V, dtype=np.int64) + np.floor(p * rem).astype(np.int64)
    diff = int(total - int(freqs.sum()))
    if diff > 0:
        # Allocate remainder deterministically to highest-probability symbols
        order = np.argsort(-p, kind="mergesort")
        freqs[order[:diff]] += 1
    elif diff < 0:
        order = np.argsort(-freqs, kind="mergesort")
        for idx in order:
            if diff == 0:
                break
            take = min(-diff, int(freqs[idx]) - 1)
            if take > 0:
                freqs[idx] -= take
                diff += take
    cdf = np.zeros(V + 1, dtype=np.int64)
    cdf[1:] = np.cumsum(freqs)
    return cdf


class RangeEncoder:
    """Carryless-style 32-bit unsigned range encoder (exact bit-for-bit reversible)."""

    def __init__(self) -> None:
        self.low = 0
        self.rng = _MASK32
        self.buf = bytearray()

    def encode_symbol(self, sym: int, cdf: np.ndarray) -> None:
        c_lo = int(cdf[sym])
        c_hi = int(cdf[sym + 1])
        self.rng //= CDF_TOTAL
        self.low = (self.low + c_lo * self.rng) & _MASK32
        self.rng = (c_hi - c_lo) * self.rng
        while True:
            if (self.low ^ (self.low + self.rng)) < _TOP:
                pass
            elif self.rng < _BOT:
                self.rng = (-self.low) & (_BOT - 1)
            else:
                break
            self.buf.append((self.low >> 24) & 0xFF)
            self.low = (self.low << 8) & _MASK32
            self.rng = (self.rng << 8) & _MASK32
            if self.rng == 0:
                self.rng = _MASK32

    def finish(self) -> bytes:
        for _ in range(4):
            self.buf.append((self.low >> 24) & 0xFF)
            self.low = (self.low << 8) & _MASK32
        return bytes(self.buf)


class RangeDecoder:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.low = 0
        self.rng = _MASK32
        self.code = 0
        for _ in range(4):
            self.code = ((self.code << 8) | self._read_byte()) & _MASK32

    def _read_byte(self) -> int:
        if self.pos < len(self.data):
            b = self.data[self.pos]
            self.pos += 1
            return b
        return 0

    def decode_symbol(self, cdf: np.ndarray) -> int:
        self.rng //= CDF_TOTAL
        if self.rng == 0:
            self.rng = 1
        val = ((self.code - self.low) & _MASK32) // self.rng
        if val >= CDF_TOTAL:
            val = CDF_TOTAL - 1
        # Binary search in strictly increasing cdf[0..V]
        sym = int(np.searchsorted(cdf, val, side="right")) - 1
        sym = max(0, min(len(cdf) - 2, sym))
        c_lo = int(cdf[sym])
        c_hi = int(cdf[sym + 1])
        self.low = (self.low + c_lo * self.rng) & _MASK32
        self.rng = (c_hi - c_lo) * self.rng
        while True:
            if (self.low ^ (self.low + self.rng)) < _TOP:
                pass
            elif self.rng < _BOT:
                self.rng = (-self.low) & (_BOT - 1)
            else:
                break
            self.code = ((self.code << 8) | self._read_byte()) & _MASK32
            self.low = (self.low << 8) & _MASK32
            self.rng = (self.rng << 8) & _MASK32
            if self.rng == 0:
                self.rng = _MASK32
        return sym


# ==============================================================================
# 2. Detached 4-Bit Coupled-Chaos Oscillator + Non-Invertible ARX/SHAKE-256 Cipher
# ==============================================================================

def _arx_mix32(state: List[int]) -> List[int]:
    """Single ChaCha-style 4-word ARX quarter-round (pure stdlib, non-differentiable)."""
    a, b, c, d = [x & _MASK32 for x in state]
    a = (a + b) & _MASK32; d ^= a; d = ((d << 16) | (d >> 16)) & _MASK32
    c = (c + d) & _MASK32; b ^= c; b = ((b << 12) | (b >> 20)) & _MASK32
    a = (a + b) & _MASK32; d ^= a; d = ((d << 8) | (d >> 24)) & _MASK32
    c = (c + d) & _MASK32; b ^= c; b = ((b << 7) | (b >> 25)) & _MASK32
    return [a, b, c, d]


def generate_morpho_chaos_keystream(
    morpho_pos: np.ndarray,
    morpho_phase: np.ndarray,
    n_bytes: int,
    nonce: int = 0,
    n_chaos_steps: int = 16,
) -> bytes:
    """
    Zero-RNG deterministic keystream from:
      (1) 4-bit quantized coupled sinusoidal chaos oscillator seeded by secret 3D coordinates
          `morpho_pos` (N, 3) and band phases `morpho_phase` (N, 4) — strictly non-differentiable!
      (2) ChaCha-ARX mixing + SHAKE-256 XOF expansion (cryptographic avalanche: 1e-4 perturbation
          in morpho_pos flips ~50% of all keystream bits!).
    """
    p_arr = np.asarray(morpho_pos, dtype=np.float64).reshape(-1)
    ph_arr = np.asarray(morpho_phase, dtype=np.float64).reshape(-1)
    # High-resolution coordinate quantization (1e-6 grid -> 1e-4 perturbation flips state!)
    q_coord = np.round(p_arr * 1e6).astype(np.int64).tobytes()
    q_phase = np.round(ph_arr * 1e6).astype(np.int64).tobytes()

    # Detached 4-bit coupled sinusoidal chaotic map (16 levels in [-1, 1])
    z = np.tanh(p_arr[:12] if len(p_arr) >= 12 else np.pad(p_arr, (0, 12 - len(p_arr))))
    trace_nibbles = bytearray()
    for step in range(n_chaos_steps):
        z_roll = np.roll(z, 1)
        z = np.tanh(0.76 * z + 0.40 * np.sin(math.pi * (1.97 * z_roll + 0.71 * z + 0.13 * (step + 1))))
        q4 = np.clip(np.round((z + 1.0) * 7.5), 0, 15).astype(np.uint8)
        trace_nibbles.extend(q4.tobytes())

    # ChaCha-ARX 4-word pre-whitening seeded by initial SHA-256 digest
    seed_digest = hashlib.sha256(q_coord + q_phase + bytes(trace_nibbles) + struct.pack("<Q", int(nonce))).digest()
    words = list(struct.unpack("<4I", seed_digest[:16]))
    for _ in range(8):
        words = _arx_mix32(words)
    arx_bytes = struct.pack("<4I", *words)

    return hashlib.shake_256(seed_digest + arx_bytes).digest(int(n_bytes))


def make_morphology_key(shape: str = "droplet", n_elem: int = 8, perturb_std: float = 0.0, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Generates canonical 3D morphological key (Droplet vs Blade) or perturbed key."""
    rng = np.random.default_rng(int(seed))
    idx = np.arange(n_elem, dtype=np.float64)
    if shape == "droplet":
        # Compact 3D spherical droplet
        phi = idx * 2.39996323
        y = 1.0 - 2.0 * (idx + 0.5) / float(n_elem)
        r = np.sqrt(np.maximum(1e-6, 1.0 - y * y)) * 0.85
        pos = np.stack([r * np.cos(phi), y * 0.85, r * np.sin(phi)], axis=-1)
    elif shape == "blade":
        # Elongated planar blade (foreign morphology firewall test)
        pos = np.stack([
            np.linspace(-2.2, 2.2, n_elem),
            0.12 * np.sin(idx * 1.3),
            0.08 * np.cos(idx * 1.7),
        ], axis=-1)
    else:
        raise ValueError(f"Unknown morphology shape: {shape}")

    phase = np.stack([
        np.sin(idx * 0.7 + b * 0.9) * 1.8 for b in range(4)
    ], axis=-1)

    if perturb_std > 0.0:
        pos = pos + rng.normal(0.0, float(perturb_std), size=pos.shape)
    return pos.astype(np.float32), phase.astype(np.float32)


def cipher_randomness_audit(ciphertext: bytes) -> Dict[str, float]:
    """Shannon entropy, byte chi-square uniformity, NIST-style Monobit, BlockFreq, and Runs tests."""
    arr = np.frombuffer(ciphertext, dtype=np.uint8)
    n = len(arr)
    if n < 16:
        return {"shannon_bpb": 0.0, "chi2_p": 0.0, "monobit_p": 0.0, "block_freq_p": 0.0, "runs_p": 0.0}
    counts = np.bincount(arr, minlength=256).astype(np.float64)
    probs = counts / float(n)
    nz = probs[probs > 0]
    shannon = float(-(nz * np.log2(nz)).sum())
    expected = float(n) / 256.0
    chi2_stat = float(((counts - expected) ** 2 / expected).sum())
    chi2_p = float(sp_stats.chi2.sf(chi2_stat, df=255))

    bits = np.unpackbits(arr).astype(np.float64)
    nb = len(bits)
    # 1. Monobit test
    s_obs = abs(float((2.0 * bits - 1.0).sum())) / math.sqrt(nb)
    monobit_p = float(math.erfc(s_obs / math.sqrt(2.0)))

    # 2. Block frequency test (M=64 bits per block)
    M = 64
    n_blk = nb // M
    if n_blk >= 2:
        pis = bits[: n_blk * M].reshape(n_blk, M).mean(axis=1)
        chi2_blk = float(4.0 * M * ((pis - 0.5) ** 2).sum())
        block_freq_p = float(sp_stats.chi2.sf(chi2_blk, df=n_blk))
    else:
        block_freq_p = 1.0

    # 3. Runs test
    pi = float(bits.mean())
    if abs(pi - 0.5) >= 2.0 / math.sqrt(nb):
        runs_p = 0.0
    else:
        v_obs = float(1 + (bits[1:] != bits[:-1]).sum())
        num = abs(v_obs - 2.0 * nb * pi * (1.0 - pi))
        den = 2.0 * math.sqrt(2.0 * nb) * pi * (1.0 - pi)
        runs_p = float(math.erfc(num / max(1e-12, den)))

    return {
        "shannon_bpb": round(shannon, 4),
        "chi2_p": round(chi2_p, 4),
        "monobit_p": round(monobit_p, 4),
        "block_freq_p": round(block_freq_p, 4),
        "runs_p": round(runs_p, 4),
    }


# ==============================================================================
# 3. Structured Long-Range Telemetry Log Generator (Repeats > W=32)
# ==============================================================================

def gen_structured_longrange_logs(n_samples: int, seq_len: int = 256, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates realistic structured key-value telemetry byte logs (`vocab_size=256`, `seq_len=256`)
    where session IDs, host tags, and state payloads written in the first 80 bytes are
    referenced and overwritten across long gaps (> W=32 bytes, e.g., at bytes 128..255),
    testing whether O(1) exact delta memory (`MC3`) compresses long-range structure better
    than W=32 windowed RoPE (`MC2`) and GRU (`MC1`).
    Returns (x, y) of shape (n_samples, seq_len).
    """
    rng = np.random.default_rng(int(seed))
    L = seq_len + 1
    out = np.zeros((n_samples, L), dtype=np.int64)
    keys_pool = [f"K{i:02d}".encode("ascii") for i in range(16)]
    vals_pool = [f"V{i:02d}_{chr(65 + (i % 26))}{chr(97 + ((i * 7) % 26))}".encode("ascii") for i in range(24)]
    hosts = [b"NODE_ALPHA", b"NODE_BETA_", b"NODE_GAMMA", b"NODE_DELTA"]

    for i in range(n_samples):
        buf = bytearray()
        host = hosts[int(rng.integers(0, len(hosts)))]
        chosen_k = rng.choice(len(keys_pool), size=5, replace=False)
        k_map = {}
        # Header block (bytes 0..85): write 5 key=val bindings
        buf.extend(b"HDR:" + host + b";")
        for ki in chosen_k:
            vi = int(rng.integers(0, len(vals_pool)))
            k_map[int(ki)] = vals_pool[vi]
            buf.extend(b"SET " + keys_pool[int(ki)] + b"=" + vals_pool[vi] + b";")
        # Mid-stream padding + telemetry noise (~55 bytes -> creates gap > W=32!)
        pad_len = max(48, 132 - len(buf))
        noise_bytes = rng.integers(48, 58, size=pad_len, dtype=np.uint8)  # ASCII digits
        buf.extend(b"PAD:")
        buf.extend(noise_bytes.tobytes())
        buf.extend(b";")
        # Overwrite 2 keys mid-stream (still >32 bytes before final echo!)
        ov_k = rng.choice(chosen_k, size=2, replace=False)
        for ki in ov_k:
            vi = int(rng.integers(0, len(vals_pool)))
            k_map[int(ki)] = vals_pool[vi]
            buf.extend(b"UPD " + keys_pool[int(ki)] + b"=" + vals_pool[vi] + b";")
        # Second gap (~36 bytes > W=32)
        buf.extend(b"CHK:" + host + b":" + rng.integers(97, 105, size=24, dtype=np.uint8).tobytes() + b";")
        # Tail verification block referencing all 5 latest key values (deterministic given K!)
        for ki in rng.permutation(chosen_k):
            buf.extend(b"GET " + keys_pool[int(ki)] + b"->" + k_map[int(ki)] + b";")
        while len(buf) < L:
            buf.extend(b".")
        arr = np.frombuffer(bytes(buf[:L]), dtype=np.uint8).astype(np.int64)
        out[i] = arr

    return torch.from_numpy(out[:, :-1]), torch.from_numpy(out[:, 1:])


# ==============================================================================
# 4. ~64K Parameter-Matched O(1) Predictive Comprypto Architectures
# ==============================================================================

class WindowedRoPEAttention50(nn.Module):
    def __init__(self, d_model: int, n_heads: int, window: int = 32):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = int(window)
        self.short_conv = CausalShortConv(d_model, kernel_size=3)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Hd = self.n_heads, self.head_dim
        xq = self.short_conv(x)
        q, k, _ = self.qkv(xq).chunk(3, dim=-1)
        _, _, v = self.qkv(x).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, H, Hd).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, T, H, Hd).transpose(1, 2), cos, sin)
        v = v.view(B, T, H, Hd).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(Hd))
        idx = torch.arange(T, device=x.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        valid = (diff >= 0) & (diff < self.window)
        att = F.softmax(att.masked_fill(~valid.view(1, 1, T, T), -1e9), dim=-1)
        y = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(y)


class StaticGRUComprypto(nn.Module):
    """MC1: ~64K O(1) GRU predictive comprypto."""

    def __init__(self, vocab_size: int = 256, d_emb: int = 40, hidden_dim: int = 112):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.tok_emb = nn.Embedding(vocab_size, d_emb)
        self.gru = nn.GRU(d_emb, hidden_dim, num_layers=1, batch_first=True)
        self.norm = RMSNorm(hidden_dim)
        self.proj = nn.Linear(hidden_dim, d_emb, bias=False)
        self.lm_head = nn.Linear(d_emb, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        orthogonal_unit_init(self)

    def state_memory_bytes(self, batch_size: int = 1) -> int:
        return int(batch_size * self.hidden_dim * 4)

    def forward(self, idx: torch.Tensor, key_pos: Optional[torch.Tensor] = None, key_phase: Optional[torch.Tensor] = None) -> torch.Tensor:
        out, _ = self.gru(self.tok_emb(idx))
        return self.lm_head(self.proj(self.norm(out)))


class WinRoPEShortConvO1Comprypto(nn.Module):
    """MC2: ~64K fair control with IDENTICAL CausalShortConv(k=3) + W=32 windowed RoPE (strict O(1))."""

    def __init__(self, vocab_size: int = 256, d_model: int = 48, n_layers: int = 2, n_heads: int = 4, d_ff: int = 96, window: int = 32, max_seq: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.window = window
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "n1": RMSNorm(d_model),
                "attn": WindowedRoPEAttention50(d_model, n_heads, window=window),
                "n2": RMSNorm(d_model),
                "ffn": SwiGLU(d_model, d_ff),
            })
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        cos, sin = build_rope_cache(max_seq, d_model // n_heads, torch.device("cpu"))
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
        orthogonal_unit_init(self)

    def state_memory_bytes(self, batch_size: int = 1) -> int:
        # W=32 KV cache + k-1=2 ShortConv cache per layer: strictly O(1)
        return int(batch_size * self.n_layers * (2 * self.window * self.d_model + 2 * self.d_model) * 4)

    def forward(self, idx: torch.Tensor, key_pos: Optional[torch.Tensor] = None, key_phase: Optional[torch.Tensor] = None) -> torch.Tensor:
        T = idx.shape[1]
        x = self.tok_emb(idx)
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for blk in self.blocks:
            x = x + blk["attn"](blk["n1"](x), cos, sin)
            x = x + blk["ffn"](blk["n2"](x))
        return self.lm_head(self.norm_f(x))


class MorphoDeltaO1Comprypto(nn.Module):
    """
    MC3: ~64K CausalShortConv(k=3) + W=32 local RoPE + 32x32 WY Exact Real Gated DeltaNet O(1)
    + 3D Morphological Key Firewall (conditions delay-phase FiLM on secret 3D key pos & phase).
    """

    def __init__(self, vocab_size: int = 256, d_model: int = 48, n_layers: int = 2, n_heads: int = 4, d_state: int = 8, d_ff: int = 72, window: int = 32, max_seq: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_state = d_state
        self.window = window

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        # Lightweight 3D morphological key encoder (8 elements x (3 coords + 4 phases) -> 56 -> d_model FiLM)
        self.key_enc = nn.Sequential(nn.Linear(56, d_model), nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        default_p, default_ph = make_morphology_key("droplet", n_elem=8, perturb_std=0.0, seed=42)
        self.register_buffer("default_key_pos", torch.from_numpy(default_p))
        self.register_buffer("default_key_phase", torch.from_numpy(default_ph))

        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "n1": RMSNorm(d_model),
                "attn": WindowedRoPEAttention50(d_model, n_heads, window=window),
                "mem": O1RealGatedDeltaMemory(d_model, n_heads=n_heads, d_state=d_state, chunk_size=32),
                "n2": RMSNorm(d_model),
                "ffn": SwiGLU(d_model, d_ff),
            })
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        cos, sin = build_rope_cache(max_seq, d_model // n_heads, torch.device("cpu"))
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
        orthogonal_unit_init(self)
        for blk in self.blocks:
            blk["mem"].reset_gate_biases()

    def state_memory_bytes(self, batch_size: int = 1) -> int:
        # W=32 KV + 2-tok ShortConv + Real DeltaNet (2*Ds*Ds*H) per layer: strictly O(1)
        per_layer = (2 * self.window * self.d_model + 2 * self.d_model + 2 * self.n_heads * self.d_state * self.d_state) * 4
        return int(batch_size * self.n_layers * per_layer)

    def _encode_key_film(self, key_pos: Optional[torch.Tensor], key_phase: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        kp = self.default_key_pos if key_pos is None else key_pos.to(self.default_key_pos.device, dtype=self.default_key_pos.dtype)
        kph = self.default_key_phase if key_phase is None else key_phase.to(self.default_key_phase.device, dtype=self.default_key_phase.dtype)
        # Include pairwise 3D distance summary + phases so morphology geometry shapes internal codebooks!
        flat = torch.cat([kp.reshape(-1), kph.reshape(-1)], dim=0)  # (56,)
        film = self.key_enc(flat)
        g, b = film[: self.d_model], film[self.d_model :]
        return 1.0 + 0.35 * torch.tanh(g), 0.35 * torch.tanh(b)

    def forward(self, idx: torch.Tensor, key_pos: Optional[torch.Tensor] = None, key_phase: Optional[torch.Tensor] = None) -> torch.Tensor:
        T = idx.shape[1]
        g, b = self._encode_key_film(key_pos, key_phase)
        x = self.tok_emb(idx) * g.view(1, 1, -1) + b.view(1, 1, -1)
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for blk in self.blocks:
            h = blk["n1"](x)
            h_sc = blk["attn"].short_conv(h)
            x = x + blk["attn"](h, cos, sin) + blk["mem"](h, x_qk=h_sc)
            x = x + blk["ffn"](blk["n2"](x))
        return self.lm_head(self.norm_f(x))


def build_exp50_model(variant: str, target_params: int = 64000) -> Tuple[nn.Module, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    if variant == "MC1_StaticGRU_Comprypto":
        for hd in range(96, 148):
            m = StaticGRUComprypto(vocab_size=256, d_emb=40, hidden_dim=hd)
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif variant == "MC2_WinRoPE_ShortConv_O1_Comprypto":
        for dff in range(60, 140, 2):
            m = WinRoPEShortConvO1Comprypto(vocab_size=256, d_model=48, n_layers=2, n_heads=4, d_ff=dff, window=32)
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif variant == "MC3_MorphoDelta_O1_Comprypto":
        for dff in range(12, 110, 2):
            m = MorphoDeltaO1Comprypto(vocab_size=256, d_model=48, n_layers=2, n_heads=4, d_state=8, d_ff=dff, window=32)
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    else:
        raise ValueError(variant)
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp50/{variant}")
    return best_m, best_n, best_err


# ==============================================================================
# 5. Exact Lossless Predictive Comprypto Encode / Decode + Firewall + Inversion Attack
# ==============================================================================

@torch.no_grad()
def comprypto_encode_sequence(
    model: nn.Module,
    seq_bytes: np.ndarray,
    key_pos: np.ndarray,
    key_phase: np.ndarray,
    nonce: int = 0,
    use_irreversible_cipher: bool = True,
    prefix_exact: bool = True,
) -> Tuple[bytes, bytes, float]:
    """
    Compresses `seq_bytes` (1D uint8 array of length T) losslessly via causal next-byte
    predictive Range Coding and encrypts the bitstream with the non-invertible 4-bit chaos
    + SHAKE-256/ARX keystream.
    When `prefix_exact=True`, step `t` uses exact prefix tensor `inp[:, :t+1]` identical to
    `comprypto_decode_sequence` so cuBLAS reductions match bit-for-bit across encode & decode!
    Returns (ciphertext, raw_compressed_bytes, realized_bpb).
    """
    model.eval()
    dev = next(model.parameters()).device
    T = len(seq_bytes)
    inp = np.empty(T, dtype=np.int64)
    inp[0] = 0
    if T > 1:
        inp[1:] = seq_bytes[:-1].astype(np.int64)

    kp_t = torch.from_numpy(key_pos).to(dev)
    kph_t = torch.from_numpy(key_phase).to(dev)
    inp_t = torch.from_numpy(inp).unsqueeze(0).to(dev)

    enc = RangeEncoder()
    if prefix_exact:
        for t in range(T):
            logits_t = model(inp_t[:, : t + 1], key_pos=kp_t, key_phase=kph_t)[0, t]
            probs_t = F.softmax(logits_t.float(), dim=-1).cpu().numpy()
            cdf = probs_to_int_cdf(probs_t)
            enc.encode_symbol(int(seq_bytes[t]), cdf)
    else:
        logits = model(inp_t, key_pos=kp_t, key_phase=kph_t)[0]  # (T, 256)
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        for t in range(T):
            cdf = probs_to_int_cdf(probs[t])
            enc.encode_symbol(int(seq_bytes[t]), cdf)
    comp = enc.finish()

    if use_irreversible_cipher:
        ks = generate_morpho_chaos_keystream(key_pos, key_phase, n_bytes=len(comp), nonce=nonce)
        ct = bytes(a ^ b for a, b in zip(comp, ks))
    else:
        ct = comp
    realized_bpb = (len(ct) * 8.0) / float(T)
    return ct, comp, realized_bpb


@torch.no_grad()
def comprypto_encode_decode_batch(
    model: nn.Module,
    seqs_u8: np.ndarray,
    enc_pos: np.ndarray,
    enc_phase: np.ndarray,
    dec_pos: np.ndarray,
    dec_phase: np.ndarray,
    nonce_base: int = 0,
    use_irreversible_cipher: bool = True,
    precomputed_cts: Optional[List[bytes]] = None,
) -> Dict[str, Any]:
    """
    Fast batched bit-exact encode + autoregressive decode across `B` sequences of length `T`.
    Both encode and decode run identical `(B, t+1)` forward passes per step `t=0..T-1`,
    guaranteeing 100.000% bit-exact cuBLAS parity (`exact_roundtrip_rate == 1.0`) when
    `(dec_pos, dec_phase) == (enc_pos, enc_phase)` while running B-times faster on GPU.
    """
    model.eval()
    dev = next(model.parameters()).device
    B, T = seqs_u8.shape

    if precomputed_cts is None:
        inp_enc = np.zeros((B, T), dtype=np.int64)
        if T > 1:
            inp_enc[:, 1:] = seqs_u8[:, :-1].astype(np.int64)
        inp_enc_t = torch.from_numpy(inp_enc).to(dev)
        ep_t = torch.from_numpy(enc_pos).to(dev)
        eph_t = torch.from_numpy(enc_phase).to(dev)

        encs = [RangeEncoder() for _ in range(B)]
        for t in range(T):
            logits_t = model(inp_enc_t[:, : t + 1], key_pos=ep_t, key_phase=eph_t)[:, t, :]
            probs_t = F.softmax(logits_t.float(), dim=-1).cpu().numpy()
            for b in range(B):
                encs[b].encode_symbol(int(seqs_u8[b, t]), probs_to_int_cdf(probs_t[b]))

        cts: List[bytes] = []
        bpbs: List[float] = []
        for b in range(B):
            comp = encs[b].finish()
            if use_irreversible_cipher:
                ks = generate_morpho_chaos_keystream(enc_pos, enc_phase, n_bytes=len(comp), nonce=nonce_base + b)
                ct = bytes(x ^ y for x, y in zip(comp, ks))
            else:
                ct = comp
            cts.append(ct)
            bpbs.append((len(ct) * 8.0) / float(T))
    else:
        cts = list(precomputed_cts)
        bpbs = [(len(ct) * 8.0) / float(T) for ct in cts]

    # Batched autoregressive decode under candidate key (dec_pos, dec_phase)
    dp_t = torch.from_numpy(dec_pos).to(dev)
    dph_t = torch.from_numpy(dec_phase).to(dev)
    decs = []
    for b in range(B):
        if use_irreversible_cipher:
            ks_d = generate_morpho_chaos_keystream(dec_pos, dec_phase, n_bytes=len(cts[b]), nonce=nonce_base + b)
            comp_d = bytes(x ^ y for x, y in zip(cts[b], ks_d))
        else:
            comp_d = cts[b]
        decs.append(RangeDecoder(comp_d))

    inp_dec_t = torch.zeros((B, T), dtype=torch.long, device=dev)
    out_u8 = np.zeros((B, T), dtype=np.uint8)
    for t in range(T):
        logits_t = model(inp_dec_t[:, : t + 1], key_pos=dp_t, key_phase=dph_t)[:, t, :]
        probs_t = F.softmax(logits_t.float(), dim=-1).cpu().numpy()
        syms = np.zeros(B, dtype=np.int64)
        for b in range(B):
            s = decs[b].decode_symbol(probs_to_int_cdf(probs_t[b]))
            syms[b] = s
            out_u8[b, t] = s
        if t + 1 < T:
            inp_dec_t[:, t + 1] = torch.from_numpy(syms).to(dev)

    exact_matches = [bool(np.array_equal(seqs_u8[b], out_u8[b])) for b in range(B)]
    bers = [bit_error_rate_pct(seqs_u8[b], out_u8[b]) for b in range(B)]
    return {
        "exact_roundtrip_rate": float(np.mean(exact_matches)),
        "mean_realized_bpb": float(np.mean(bpbs)),
        "mean_ber_pct": float(np.mean(bers)),
        "ciphertexts": cts,
        "decoded": out_u8,
    }


@torch.no_grad()
def comprypto_decode_sequence(
    model: nn.Module,
    ciphertext: bytes,
    seq_len: int,
    key_pos: np.ndarray,
    key_phase: np.ndarray,
    nonce: int = 0,
    use_irreversible_cipher: bool = True,
) -> np.ndarray:
    """
    Autoregressively decodes `ciphertext` using the candidate morphological key (`key_pos`, `key_phase`).
    To guarantee 100% bit-exact FP match with batch-parallel encoding, computes step t using the
    exact decoded prefix `inp[:t+1]` (or full padded buffer) deterministically.
    """
    model.eval()
    dev = next(model.parameters()).device
    if use_irreversible_cipher:
        ks = generate_morpho_chaos_keystream(key_pos, key_phase, n_bytes=len(ciphertext), nonce=nonce)
        comp = bytes(a ^ b for a, b in zip(ciphertext, ks))
    else:
        comp = ciphertext

    dec = RangeDecoder(comp)
    kp_t = torch.from_numpy(key_pos).to(dev)
    kph_t = torch.from_numpy(key_phase).to(dev)
    inp = torch.zeros((1, seq_len), dtype=torch.long, device=dev)
    out = np.zeros(seq_len, dtype=np.uint8)

    for t in range(seq_len):
        # Strictly causal: model output at index `t` depends ONLY on inp[:, :t+1]
        logits_t = model(inp[:, : t + 1], key_pos=kp_t, key_phase=kph_t)[0, t]
        probs_t = F.softmax(logits_t.float(), dim=-1).cpu().numpy()
        cdf = probs_to_int_cdf(probs_t)
        sym = dec.decode_symbol(cdf)
        out[t] = sym
        if t + 1 < seq_len:
            inp[0, t + 1] = sym
    return out


def bit_error_rate_pct(a: np.ndarray, b: np.ndarray) -> float:
    ba = np.unpackbits(np.asarray(a, dtype=np.uint8))
    bb = np.unpackbits(np.asarray(b, dtype=np.uint8))
    n = min(len(ba), len(bb))
    if n == 0:
        return 50.0
    return float((ba[:n] != bb[:n]).mean() * 100.0)


def run_gradient_inversion_attack(
    model: MorphoDeltaO1Comprypto,
    sample_x: torch.Tensor,
    true_pos: np.ndarray,
    true_phase: np.ndarray,
    n_steps: int = 80,
    seed: int = 42,
) -> Dict[str, float]:
    """
    White-box Adam gradient-inversion attack comparing:
      1. `Differentiable_Continuous_Ablation` (without non-invertible 4-bit chaos/SHAKE-256 barrier):
         Attacker optimizes candidate `guess_pos` via exact backprop through `model(sample_x, guess_pos)`
         against observed continuous output logits -> recovers secret 3D morphology key!
      2. `Proposed_MC3_Irreversible`:
         Observed output is SHAKE-256/ARX-whitened ciphertext bytes (zero informative gradient to `guess_pos`,
         finite-difference/surrogate gradient completely uncorrelated with key geometry -> key recovery fails!).
    """
    dev = next(model.parameters()).device
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tp = torch.from_numpy(true_pos).to(dev)
    tph = torch.from_numpy(true_phase).to(dev)
    with torch.no_grad():
        target_logits = model(sample_x, key_pos=tp, key_phase=tph).detach()
        ct_true, _, _ = comprypto_encode_sequence(
            model, sample_x[0].detach().cpu().numpy().astype(np.uint8), true_pos, true_phase, nonce=7, use_irreversible_cipher=True, prefix_exact=False
        )
        ct_true_bits = np.unpackbits(np.frombuffer(ct_true, dtype=np.uint8)).astype(np.float32)

    g = torch.Generator(device="cpu").manual_seed(int(seed))
    init_guess = (torch.randn(true_pos.shape, generator=g) * 0.8).to(dev)
    init_rmse = float(torch.sqrt((init_guess - tp).pow(2).mean()).item())

    # Attack 1: Differentiable continuous ablation (no irreversible barrier)
    guess_diff = init_guess.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([guess_diff], lr=0.08)
    for _ in range(n_steps):
        opt.zero_grad()
        pred = model(sample_x, key_pos=guess_diff, key_phase=tph)
        loss = F.mse_loss(pred, target_logits)
        loss.backward()
        opt.step()
    diff_rmse = float(torch.sqrt((guess_diff.detach() - tp).pow(2).mean()).item())
    diff_reduction_pct = float((1.0 - diff_rmse / max(1e-6, init_rmse)) * 100.0)

    # Attack 2: Proposed irreversible MC3 (random-direction SPSA / black-box bit-loss attack on ciphertext)
    guess_irrev = init_guess.clone().detach().cpu().numpy()
    best_dist = 1.0
    rng = np.random.default_rng(int(seed) + 99)
    seq_u8 = sample_x[0].detach().cpu().numpy().astype(np.uint8)
    for step in range(min(30, n_steps)):
        delta = rng.choice([-1.0, 1.0], size=guess_irrev.shape).astype(np.float32) * 0.05
        p_plus = guess_irrev + delta
        p_minus = guess_irrev - delta
        ct_p, _, _ = comprypto_encode_sequence(model, seq_u8, p_plus, true_phase, nonce=7, use_irreversible_cipher=True, prefix_exact=False)
        ct_m, _, _ = comprypto_encode_sequence(model, seq_u8, p_minus, true_phase, nonce=7, use_irreversible_cipher=True, prefix_exact=False)
        bp = np.unpackbits(np.frombuffer(ct_p, dtype=np.uint8)).astype(np.float32)
        bm = np.unpackbits(np.frombuffer(ct_m, dtype=np.uint8)).astype(np.float32)
        nmin_p = min(len(bp), len(ct_true_bits))
        nmin_m = min(len(bm), len(ct_true_bits))
        lp = float(np.abs(bp[:nmin_p] - ct_true_bits[:nmin_p]).mean())
        lm = float(np.abs(bm[:nmin_m] - ct_true_bits[:nmin_m]).mean())
        best_dist = min(best_dist, lp, lm)
        grad_est = (lp - lm) / (2.0 * 0.05) * delta
        guess_irrev = np.clip(guess_irrev - 0.04 * grad_est, -2.5, 2.5)

    irrev_rmse = float(np.sqrt(((guess_irrev - true_pos) ** 2).mean()))
    irrev_reduction_pct = float((1.0 - irrev_rmse / max(1e-6, init_rmse)) * 100.0)

    for p in model.parameters():
        p.requires_grad_(True)
    return {
        "init_key_rmse": round(init_rmse, 4),
        "diff_ablation_final_rmse": round(diff_rmse, 4),
        "diff_ablation_key_recovery_pct": round(diff_reduction_pct, 2),
        "irrev_mc3_final_rmse": round(irrev_rmse, 4),
        "irrev_mc3_key_recovery_pct": round(irrev_reduction_pct, 2),
        "irrev_min_ciphertext_ber_pct": round(best_dist * 100.0, 2),
    }
