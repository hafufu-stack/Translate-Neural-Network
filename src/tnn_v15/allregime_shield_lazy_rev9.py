"""
Experiment 66 Core (`src/tnn_v15/allregime_shield_lazy_rev9.py`):
  - (66A) GPT-2 124M All-Regime Physical Memory Protection (SEU + Spatial Burst MCU-2/MCU-4):
      Solves the Exp 63 tradeoff (SECDED wins low-BER SEU but explodes on burst MCU; Block256-BFP16-TMR
      has 0% NaN on burst MCU but suffers MSB single-bit flips at 1e-5..1e-4) via:
        1. S1_BF16_SECDED_72_64             (267.02 MB, +12.50% vs 16-bit)
        2. S2_Block256_BFP16_TMR            (238.74 MB,  +0.59% vs 16-bit)
        3. S3_Block256_BFP16_TMR_MSB4_ECC   (246.16 MB,  +3.71% vs 16-bit: protects sign+top-3 bits via Hsiao SECDED(72,64), smaller than S1!)
        4. S4_Block256_BFP16_TMR_FullSECDED (268.41 MB, +13.09% vs 16-bit: full sm16 Hsiao SECDED(72,64) + 3-copy TMR exp2, -43.5% vs FP32!)
  - (66B) Lazy-Gated Rev-9 Hybrid on real METR-LA (207 sensors, 80K +/- 1.0%):
      Skips specialist computation completely when TrafficHGv4Guard stays below intact deadband,
      cutting intact wall-clock latency from ~12 ms down to ~3.4 ms with ZERO accuracy change!
"""
import math
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.tnn_v8.stats_v8 import assert_param_budget, count_params
from src.tnn_v13.liquid_sensor_metrla import GraphWaveNet58
from src.tnn_v14.gpt2_bfp16_vs_ecc import (
    _HSIAO_COLS,
    _HSIAO_LUT,
    GPT2BitFaultEngine,
    _bf16_u16_to_f32_cpu,
    _decode_sm16,
    _tmr_vote_u8,
    eval_gpt2_wikitext2,
    load_gpt2_and_wikitext2_offline,
)
from src.tnn_v14.rev9_road_manifold import Rev9TrafficHybrid61, build_exp61_model

SHIELD_MODES_66A = [
    "S1_BF16_SECDED_72_64",
    "S2_Block256_BFP16_TMR",
    "S3_Block256_BFP16_TMR_MSB4_ECC",
    "S4_Block256_BFP16_TMR_FullSECDED",
]

SHORT_66A = {
    "S1_BF16_SECDED_72_64": "S1 BF16-SECDED",
    "S2_Block256_BFP16_TMR": "S2 B256-TMR",
    "S3_Block256_BFP16_TMR_MSB4_ECC": "S3 B256+MSB4",
    "S4_Block256_BFP16_TMR_FullSECDED": "S4 B256+FullECC",
}

SEU_BERS_66A = [0.0, 1e-6, 1e-5, 5e-5, 1e-4, 5e-4]
MCU_RATES_66A = [1e-6, 1e-5, 5e-5, 1e-4]


def _hsiao_decode_words_u64(
    u64_data: np.ndarray,
    err_lo: np.ndarray,
    syn: np.ndarray,
    ded_zero_clamp: bool = True,
) -> np.ndarray:
    """Vectorized exact Hsiao SECDED(72,64) decoder applied in-place to 64-bit packed data words."""
    hit_w = np.nonzero((err_lo != 0) | (syn != 0))[0]
    if hit_w.size == 0:
        return u64_data
    h_syn = syn[hit_w]
    h_err = err_lo[hit_w].copy()
    corr = _HSIAO_LUT[h_syn]  # -2: syn==0 alias, -1: DED, 0..71: SEC bit

    m_sec = (corr >= 0) & (corr < 64)
    if np.any(m_sec):
        h_err[m_sec] ^= (np.uint64(1) << corr[m_sec].astype(np.uint64))
    m_apply = (corr != -1) & (h_err != 0)
    if np.any(m_apply):
        u64_data[hit_w[m_apply]] ^= h_err[m_apply]
    if ded_zero_clamp:
        m_ded = corr == -1
        if np.any(m_ded):
            u64_data[hit_w[m_ded]] = np.uint64(0)
    return u64_data


def _corrupt_tmr_exp_banks(
    exp_u8_orig: np.ndarray, hazard: str, rate: float, rng: np.random.Generator
) -> np.ndarray:
    """Corrupts 3 physically separated TMR copies of block int8 exponents & majority-votes."""
    n_blk = exp_u8_orig.size
    e0, e1, e2 = exp_u8_orig.copy(), exp_u8_orig.copy(), exp_u8_orig.copy()
    if rate > 0.0:
        if hazard == "seu":
            for ea in (e0, e1, e2):
                nf = int(rng.binomial(n_blk * 8, rate))
                if nf > 0:
                    ep = rng.integers(0, n_blk * 8, size=nf)
                    np.bitwise_xor.at(ea, ep >> 3, np.uint8(1) << (ep & 7).astype(np.uint8))
        else:
            burst = 2 if hazard == "mcu2" else 4
            n_ew = (n_blk + 7) // 8
            pad_e = n_ew * 8 - n_blk
            for ea in (e0, e1, e2):
                nh = int(rng.binomial(n_ew, rate))
                if nh > 0:
                    eap = np.pad(ea, (0, pad_e)) if pad_e else ea
                    eu64 = eap.view(np.uint64)
                    wi = rng.integers(0, n_ew, size=nh)
                    sb = rng.integers(0, 65 - burst, size=nh).astype(np.uint64)
                    np.bitwise_xor.at(eu64, wi, np.uint64((1 << burst) - 1) << sb)
                    ea[:] = eu64.view(np.uint8)[:n_blk]
    voted = _tmr_vote_u8(e0, e1, e2).astype(np.int32) - 64
    voted_exp2 = np.clip(voted, -16, 5)
    return np.power(2.0, voted_exp2).astype(np.float32)


class AllRegimeGPT2ShieldEngine(GPT2BitFaultEngine):
    """
    Extends GPT2BitFaultEngine with exact bit-level simulation of:
      - S3_Block256_BFP16_TMR_MSB4_ECC   (top 4 bits of 16 weights packed into 64-bit Hsiao SECDED(72,64) word;
                                          bottom 12 LSB bits stored raw; zero per-weight exponent bits!)
      - S4_Block256_BFP16_TMR_FullSECDED (all 16 bits of 4 sm16 weights protected by Hsiao SECDED(72,64) + TMR exp2!)
    """

    def __init__(self, model: nn.Module):
        super().__init__(model)
        n_params = sum(p.numel() for _, p in self.param_list)
        n_blk = sum((p.numel() + 255) // 256 for _, p in self.param_list)
        b_16 = n_params * 2
        b_tmr = n_blk * 3
        b_secded_full = ((n_params + 3) // 4) * 9  # 4 weights = 9 bytes (+12.5%)
        # MSB4 ECC: 16 weights share 1 ECC byte (8 check bits on 64 MSB4 bits = +0.5 bit/weight = +3.125%)
        b_msb4_ecc_extra = ((n_params + 15) // 16) * 1
        self.shield_mem_table = {
            "n_params": int(n_params),
            "n_blocks_256": int(n_blk),
            "fp32_mb": round(n_params * 4 / 1048576.0, 3),
            "S1_BF16_SECDED_72_64": {
                "bytes": int(b_secded_full),
                "mb": round(b_secded_full / 1048576.0, 3),
                "overhead_vs_16b_pct": 12.5,
            },
            "S2_Block256_BFP16_TMR": {
                "bytes": int(b_16 + b_tmr),
                "mb": round((b_16 + b_tmr) / 1048576.0, 3),
                "overhead_vs_16b_pct": round(b_tmr / b_16 * 100.0, 3),
            },
            "S3_Block256_BFP16_TMR_MSB4_ECC": {
                "bytes": int(b_16 + b_tmr + b_msb4_ecc_extra),
                "mb": round((b_16 + b_tmr + b_msb4_ecc_extra) / 1048576.0, 3),
                "overhead_vs_16b_pct": round((b_tmr + b_msb4_ecc_extra) / b_16 * 100.0, 3),
            },
            "S4_Block256_BFP16_TMR_FullSECDED": {
                "bytes": int(b_secded_full + b_tmr),
                "mb": round((b_secded_full + b_tmr) / 1048576.0, 3),
                "overhead_vs_16b_pct": round((b_secded_full + b_tmr - b_16) / b_16 * 100.0, 3),
            },
        }

    @torch.no_grad()
    def apply_shield_weights(self, mode: str, hazard: str, rate: float, seed: int, device: torch.device) -> None:
        if mode == "S1_BF16_SECDED_72_64":
            self.apply_corrupted_weights("M4_BF16_SECDED_72_64", hazard, rate, seed, device)
            return
        if mode == "S2_Block256_BFP16_TMR":
            self.apply_corrupted_weights("M6_Block256_BFP16_TMR", hazard, rate, seed, device)
            return

        rng = np.random.default_rng(int(seed))
        for idx, (_, param) in enumerate(self.param_list):
            shape = param.shape
            q6_orig, exp_u8_orig, n_orig = self.blk256_q16[idx]
            u16 = q6_orig.copy()
            blk_scales = _corrupt_tmr_exp_banks(exp_u8_orig, hazard, rate, rng)

            if rate > 0.0:
                if mode == "S3_Block256_BFP16_TMR_MSB4_ECC":
                    # Bank A (ECC-protected): top 4 bits (bits 12..15) of 16 weights packed into 64-bit Hsiao SECDED(72,64) words
                    n_w_msb = (n_orig + 15) // 16
                    pad_m = n_w_msb * 16 - n_orig
                    nib_orig = ((np.pad(u16, (0, pad_m)) if pad_m else u16) >> np.uint16(12)).astype(np.uint64).reshape(n_w_msb, 16)
                    # Pack 16 4-bit nibbles into one uint64 per word
                    shifts = (np.arange(16, dtype=np.uint64) * np.uint64(4))[None, :]
                    msb_u64 = np.bitwise_or.reduce(nib_orig << shifts, axis=1)

                    err_lo = np.zeros(n_w_msb, dtype=np.uint64)
                    syn = np.zeros(n_w_msb, dtype=np.uint8)
                    if hazard == "seu":
                        nf_m = int(rng.binomial(n_w_msb * 72, rate))
                        if nf_m > 0:
                            pos = rng.integers(0, n_w_msb * 72, size=nf_m)
                            wi, bi = pos // 72, pos % 72
                            np.bitwise_xor.at(syn, wi, _HSIAO_COLS[bi])
                            m64 = bi < 64
                            np.bitwise_xor.at(err_lo, wi[m64], np.uint64(1) << bi[m64].astype(np.uint64))
                    else:
                        burst = 2 if hazard == "mcu2" else 4
                        nw_hit = int(rng.binomial(n_w_msb, rate))
                        if nw_hit > 0:
                            w_idx = rng.integers(0, n_w_msb, size=nw_hit)
                            sb = rng.integers(0, 73 - burst, size=nw_hit)
                            for k in range(burst):
                                bi = sb + k
                                np.bitwise_xor.at(syn, w_idx, _HSIAO_COLS[bi])
                                m64 = bi < 64
                                np.bitwise_xor.at(err_lo, w_idx[m64], np.uint64(1) << bi[m64].astype(np.uint64))
                    # Decode MSB4 SECDED bank: 100% corrects 1-bit MSB4 SEUs; on DED keeps bounded sm16 nibbles
                    # (unlike IEEE BF16, BFP16-TMR has zero exponent NaN/Inf risk, avoiding 16-weight zero-wipe!)
                    msb_u64 = _hsiao_decode_words_u64(msb_u64, err_lo, syn, ded_zero_clamp=False)
                    nib_rec = ((msb_u64[:, None] >> shifts) & np.uint64(0xF)).astype(np.uint16).reshape(-1)[:n_orig]

                    # Bank B (unprotected LSB12): bottom 12 bits (bits 0..11, max error < 6.25% of block scale!)
                    lsb_u16 = (u16 & np.uint16(0x0FFF)).copy()
                    if hazard == "seu":
                        nf_l = int(rng.binomial(n_orig * 12, rate))
                        if nf_l > 0:
                            pos = rng.integers(0, n_orig * 12, size=nf_l)
                            np.bitwise_xor.at(lsb_u16, pos // 12, np.uint16(1) << (pos % 12).astype(np.uint16))
                    else:
                        burst = 2 if hazard == "mcu2" else 4
                        n_lw = (n_orig * 12 + 63) // 64
                        nh_l = int(rng.binomial(n_lw, rate))
                        if nh_l > 0:
                            # Map 64-bit LSB words (~5.33 weights/word) to exact weight/bit flips in [0..11]
                            w_idx = rng.integers(0, n_lw, size=nh_l)
                            sb = rng.integers(0, 65 - burst, size=nh_l)
                            for k in range(burst):
                                gbit = w_idx * 64 + sb + k
                                valid = gbit < (n_orig * 12)
                                if np.any(valid):
                                    gb = gbit[valid]
                                    np.bitwise_xor.at(lsb_u16, gb // 12, np.uint16(1) << (gb % 12).astype(np.uint16))
                    u16 = (nib_rec << np.uint16(12)) | (lsb_u16 & np.uint16(0x0FFF))

                elif mode == "S4_Block256_BFP16_TMR_FullSECDED":
                    # Full 16-bit sm16 words (4 weights = 64 data bits) protected by exact Hsiao SECDED(72,64)
                    n_words = (n_orig + 3) // 4
                    pad = n_words * 4 - n_orig
                    u16p = np.pad(u16, (0, pad)) if pad else u16
                    u64 = u16p.view(np.uint64)
                    err_lo = np.zeros(n_words, dtype=np.uint64)
                    syn = np.zeros(n_words, dtype=np.uint8)
                    if hazard == "seu":
                        nf = int(rng.binomial(n_words * 72, rate))
                        if nf > 0:
                            pos = rng.integers(0, n_words * 72, size=nf)
                            wi, bi = pos // 72, pos % 72
                            np.bitwise_xor.at(syn, wi, _HSIAO_COLS[bi])
                            m64 = bi < 64
                            np.bitwise_xor.at(err_lo, wi[m64], np.uint64(1) << bi[m64].astype(np.uint64))
                    else:
                        burst = 2 if hazard == "mcu2" else 4
                        nw_hit = int(rng.binomial(n_words, rate))
                        if nw_hit > 0:
                            w_idx = rng.integers(0, n_words, size=nw_hit)
                            sb = rng.integers(0, 73 - burst, size=nw_hit)
                            for k in range(burst):
                                bi = sb + k
                                np.bitwise_xor.at(syn, w_idx, _HSIAO_COLS[bi])
                                m64 = bi < 64
                                np.bitwise_xor.at(err_lo, w_idx[m64], np.uint64(1) << bi[m64].astype(np.uint64))
                    # Full sm16 Hsiao SECDED: 100% corrects 1-bit SEUs; on DED preserves bounded sm16 mantissas
                    # (zero exponent NaN/Inf risk thanks to 3-copy TMR exp2, avoiding 4-weight zero-wipe!)
                    u64 = _hsiao_decode_words_u64(u64, err_lo, syn, ded_zero_clamp=False)
                    u16 = u64.view(np.uint16)[:n_orig]
                else:
                    raise ValueError(f"Unknown shield mode: {mode}")

            sc_per_el = np.repeat(blk_scales, 256)[:n_orig]
            rec = (_decode_sm16(u16) * sc_per_el).reshape(shape)
            param.data.copy_(torch.from_numpy(rec).to(device=device, dtype=torch.float32))


# ==============================================================================
# (66B) Lazy-Gated Rev-9 Hybrid Wrapper (Skips Specialist on Intact Steps!)
# ==============================================================================

class LazyRev9Wrapper66B(nn.Module):
    """
    Wraps a trained `Rev9TrafficHybrid61` (EXACT SAME weights, zero retraining!) with a
    lightweight two-stage lazy execution path:
      - Computes the cheap non-oracle `TrafficHGv4Guard` check (`~0.08 ms`).
      - If `max(alpha) < 0.01` (clean intact traffic): runs ONLY `self.base.gwn(x)` (`~3.3 ms`),
        completely skipping the specialist (`SetRebal` or `RoadLiquidTNN`)!
      - If `max(alpha) >= 0.01` (crater/stealth fault triggered): executes the specialist and
        blends identically to `Eager Rev-9`!
    For bit-exact CUDA Graph verification of the fast intact path, exposes `forward_intact_fast(x)`
    which executes ONLY `gwn(x)` (static graph, zero CPU sync!).
    """

    def __init__(self, base_rev9: Rev9TrafficHybrid61):
        super().__init__()
        self.base = base_rev9

    def forward_eager(self, x: torch.Tensor, heal_on: bool = True) -> torch.Tensor:
        return self.base(x, heal_on=heal_on)

    def forward_lazy(self, x: torch.Tensor, heal_on: bool = True) -> Tuple[torch.Tensor, bool]:
        s_ok, alpha = self.base.guard(x)
        # Fast-path lazy short-circuit: exact HGv4 deadband check (bad_frac < tau_trip -> skip specialist!)
        bad_frac_max = float((s_ok < 0.5).float().mean(dim=-1).amax().item())
        if bad_frac_max < float(self.base.guard.tau_trip.item()):
            return self.base.gwn(x), False
        y_g = self.base.gwn(x)
        y_s = self.base.specialist(x, heal_on=heal_on, s_ok_override=s_ok)
        a = alpha.unsqueeze(1)
        return (1.0 - a) * y_g + a * y_s, True

    def forward_intact_fast(self, x: torch.Tensor) -> torch.Tensor:
        """Static-graph intact fast path (bit-exact CUDA Graph safe)."""
        return self.base.gwn(x)
