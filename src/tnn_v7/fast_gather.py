"""
HBM-Free 2-Tap Phase & Complex Bloch Spinor Contraction Kernels for TNN-VII.

Provides:
  1. unfused_2tap_spinor_gather: Reference 2-tap torch.gather materializing (B, N, N, d_h)
     for exact numerical equivalence testing and Exp 33A latency/VRAM benchmarking.
  2. SlotFactorizedSpinorGather: Exact algebraic identity over the flattened slot-sender
     basis R = ring.reshape(B, L_buf * N, d_h), eliminating the (B, N, N, d_h) HBM allocation.
     100% differentiable and static-shape torch.cuda.CUDAGraph compatible across:
       - mode="pos_softmax"    (Q1)
       - mode="cos_wave"       (Q2 / V3 W4)
       - mode="complex_spinor" (Q3 / Q4 / Q5)
  3. probe_and_build_cuda_fused_gather & CudaFusedRegisterSpinorGather:
     Probes WSL Triton and Windows torch.utils.cpp_extension.load_inline (with MSVC vcvars
     environment import if available) to expose a register-resident O(B * N * d_h) CUDA
     forward kernel for Exp 33A inference benchmarking. Gracefully falls back if unavailable.
"""
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn


def _compute_tau_alpha(
    delta: torch.Tensor,
    l_buf: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes floor tap tau0, next tap tau1, and linear interpolation fraction alpha."""
    tau0 = delta.floor().long().clamp(0, l_buf - 1)
    tau1 = (tau0 + 1).clamp(max=l_buf - 1)
    alpha = delta - tau0.to(delta.dtype)
    return tau0, tau1, alpha


def _expand_theta(
    theta_phase: torch.Tensor,
    B: int,
    N: int,
    B_freq: int,
) -> torch.Tensor:
    """Normalizes theta_phase to shape (B, B_freq, N)."""
    if theta_phase.dim() == 2:
        # (N, B_freq) -> (1, B_freq, N)
        return theta_phase.t().unsqueeze(0).expand(B, B_freq, N)
    if theta_phase.dim() == 3:
        # (B, N, B_freq) -> (B, B_freq, N)
        return theta_phase.permute(0, 2, 1)
    raise ValueError(f"Unsupported theta_phase shape: {tuple(theta_phase.shape)}")


def unfused_2tap_spinor_gather(
    ring: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    w_far: torch.Tensor,
    mode: str = "complex_spinor",
    omega: Optional[torch.Tensor] = None,
    theta_phase: Optional[torch.Tensor] = None,
    eta_decohere: Optional[torch.Tensor] = None,
    B_freq: int = 4,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """
    Reference unfused 2-tap torch.gather materializing (B, N_i, N_j, d_h) in HBM.
    Used for numerical equivalence checks (max_abs_diff < 1e-5) and Exp 33A ablation.
    """
    B, l_buf, N, dh = ring.shape
    tau0, tau1, alpha = _compute_tau_alpha(delta, l_buf)

    ring_flat = ring.reshape(B, l_buf * N, dh)
    arange_j = torch.arange(N, device=ring.device, dtype=torch.long).view(1, 1, N)
    flat0 = (tau0 * N + arange_j).reshape(B, N * N)
    flat1 = (tau1 * N + arange_j).reshape(B, N * N)

    m0 = torch.gather(ring_flat, 1, flat0.unsqueeze(-1).expand(-1, -1, dh)).view(B, N, N, dh)
    m1 = torch.gather(ring_flat, 1, flat1.unsqueeze(-1).expand(-1, -1, dh)).view(B, N, N, dh)
    interp = (1.0 - alpha).unsqueeze(-1) * m0 + alpha.unsqueeze(-1) * m1  # (B, N, N, dh)

    W_near_base = A * (1.0 - w_far)
    W_far_base = A * w_far

    if mode == "pos_softmax":
        W_pair = torch.stack([W_near_base, W_far_base], dim=2)  # (B, N, 2, N)
        nf = torch.matmul(W_pair, interp)                       # (B, N, 2, dh)
        return nf[:, :, 0], nf[:, :, 1]

    assert omega is not None and theta_phase is not None, "omega and theta_phase required for wave/spinor modes"
    th = _expand_theta(theta_phase, B, N, B_freq)  # (B, B_freq, N)
    phi = (
        omega.view(1, B_freq, 1, 1) * delta.unsqueeze(1)
        + th.unsqueeze(-1)
        - th.unsqueeze(-2)
    )  # (B, B_freq, N_i, N_j)

    if eta_decohere is not None:
        decay = torch.exp(-eta_decohere.view(1, B_freq, 1, 1) * delta.unsqueeze(1))
    else:
        decay = 1.0

    if mode == "cos_wave":
        C = decay * torch.cos(phi)
        W_near = W_near_base.unsqueeze(1) * C
        W_far = W_far_base.unsqueeze(1) * C
        if dh % B_freq == 0:
            db = dh // B_freq
            interp_b = interp.view(B, N, N, B_freq, db).permute(0, 3, 1, 2, 4)
            arr_near = (W_near.unsqueeze(-1) * interp_b).sum(dim=3).permute(0, 2, 1, 3).reshape(B, N, dh)
            arr_far = (W_far.unsqueeze(-1) * interp_b).sum(dim=3).permute(0, 2, 1, 3).reshape(B, N, dh)
            return arr_near, arr_far
        base_b = dh // B_freq
        sizes = [base_b] * (B_freq - 1) + [dh - base_b * (B_freq - 1)]
        near_parts, far_parts = [], []
        cur = 0
        for b, sz in enumerate(sizes):
            mb = interp[..., cur:cur + sz]
            near_parts.append((W_near[:, b].unsqueeze(-1) * mb).sum(dim=2))
            far_parts.append((W_far[:, b].unsqueeze(-1) * mb).sum(dim=2))
            cur += sz
        return torch.cat(near_parts, dim=-1), torch.cat(far_parts, dim=-1)

    if mode == "complex_spinor":
        assert dh % (2 * B_freq) == 0, f"d_h={dh} must be divisible by 2*B_freq={2*B_freq}"
        cb = dh // (2 * B_freq)
        C = decay * torch.cos(phi)
        S = decay * torch.sin(phi)
        interp_b = interp.view(B, N, N, B_freq, 2 * cb).permute(0, 3, 1, 2, 4)  # (B, B_freq, N, N, 2*cb)
        u_in = interp_b[..., :cb]
        v_in = interp_b[..., cb:]

        Wn_C = (W_near_base.unsqueeze(1) * C).unsqueeze(-1)
        Wn_S = (W_near_base.unsqueeze(1) * S).unsqueeze(-1)
        Wf_C = (W_far_base.unsqueeze(1) * C).unsqueeze(-1)
        Wf_S = (W_far_base.unsqueeze(1) * S).unsqueeze(-1)

        psi_near_u = (Wn_C * u_in - Wn_S * v_in).sum(dim=3)  # (B, B_freq, N, cb)
        psi_near_v = (Wn_S * u_in + Wn_C * v_in).sum(dim=3)
        psi_far_u = (Wf_C * u_in - Wf_S * v_in).sum(dim=3)
        psi_far_v = (Wf_S * u_in + Wf_C * v_in).sum(dim=3)
        return psi_near_u, psi_near_v, psi_far_u, psi_far_v

    raise ValueError(f"Unknown mode: {mode}")


class SlotFactorizedSpinorGather(nn.Module):
    """
    HBM-free Slot-Factorized 2-Tap Phase & Complex Spinor Gather.

    Exploits the exact algebraic identity over the flattened slot-sender basis
    R = ring.reshape(B, L_buf * N, d_h) without ever allocating (B, N, N, d_h).
    100% differentiable and static-shape torch.cuda.CUDAGraph compatible.
    """

    def __init__(self, n_elements: int, l_buf: int, B_freq: int = 4):
        super().__init__()
        self.N = int(n_elements)
        self.l_buf = int(l_buf)
        self.B_freq = int(B_freq)
        self.register_buffer("arange_j", torch.arange(self.N, dtype=torch.long).view(1, 1, self.N))

    def forward(
        self,
        ring: torch.Tensor,
        delta: torch.Tensor,
        A: torch.Tensor,
        w_far: torch.Tensor,
        mode: str = "complex_spinor",
        omega: Optional[torch.Tensor] = None,
        theta_phase: Optional[torch.Tensor] = None,
        eta_decohere: Optional[torch.Tensor] = None,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        B, l_buf, N, dh = ring.shape
        LN = l_buf * N
        tau0, tau1, alpha = _compute_tau_alpha(delta, l_buf)

        idx0 = tau0 * N + self.arange_j  # (B, N, N)
        idx1 = tau1 * N + self.arange_j  # (B, N, N)
        idx_both = torch.cat([idx0, idx1], dim=-1)  # (B, N, 2*N)

        one_minus_a = 1.0 - alpha
        W_near_base = A * (1.0 - w_far)
        W_far_base = A * w_far

        R = ring.reshape(B, LN, dh)

        if mode == "pos_softmax":
            # Stack near and far along row dim -> (B, 2*N, LN)
            w_n0 = W_near_base * one_minus_a
            w_n1 = W_near_base * alpha
            w_f0 = W_far_base * one_minus_a
            w_f1 = W_far_base * alpha

            src = torch.cat(
                [torch.cat([w_n0, w_n1], dim=-1), torch.cat([w_f0, w_f1], dim=-1)],
                dim=1,
            )  # (B, 2*N, 2*N)
            idx_2n = idx_both.repeat(1, 2, 1)  # (B, 2*N, 2*N)
            S = torch.zeros(B, 2 * N, LN, device=ring.device, dtype=ring.dtype)
            S.scatter_add_(dim=-1, index=idx_2n, src=src.to(ring.dtype))
            Y = torch.bmm(S, R)  # (B, 2*N, dh)
            return Y[:, :N], Y[:, N:]

        assert omega is not None and theta_phase is not None, "omega and theta_phase required for wave/spinor modes"
        Bf = self.B_freq
        th = _expand_theta(theta_phase, B, N, Bf)
        phi = (
            omega.view(1, Bf, 1, 1) * delta.unsqueeze(1)
            + th.unsqueeze(-1)
            - th.unsqueeze(-2)
        )  # (B, Bf, N, N)

        if eta_decohere is not None:
            decay = torch.exp(-eta_decohere.view(1, Bf, 1, 1) * delta.unsqueeze(1))
        else:
            decay = 1.0

        C = decay * torch.cos(phi)  # (B, Bf, N, N)
        om_a_b = one_minus_a.unsqueeze(1)
        al_b = alpha.unsqueeze(1)
        Wn_b = W_near_base.unsqueeze(1)
        Wf_b = W_far_base.unsqueeze(1)
        idx_b = idx_both.unsqueeze(1)  # (B, 1, N, 2*N)

        if mode == "cos_wave":
            WnC = Wn_b * C
            WfC = Wf_b * C
            src = torch.cat(
                [
                    torch.cat([WnC * om_a_b, WnC * al_b], dim=-1),
                    torch.cat([WfC * om_a_b, WfC * al_b], dim=-1),
                ],
                dim=2,
            )  # (B, Bf, 2*N, 2*N)
            idx_2n = idx_b.expand(B, Bf, N, 2 * N).repeat(1, 1, 2, 1)
            S = torch.zeros(B, Bf, 2 * N, LN, device=ring.device, dtype=ring.dtype)
            S.scatter_add_(dim=-1, index=idx_2n, src=src.to(ring.dtype))

            if dh % Bf == 0:
                db = dh // Bf
                R_band = R.view(B, LN, Bf, db).permute(0, 2, 1, 3)  # (B, Bf, LN, db)
                Y = torch.matmul(S, R_band)  # (B, Bf, 2*N, db)
                arr_near = Y[:, :, :N].permute(0, 2, 1, 3).reshape(B, N, dh)
                arr_far = Y[:, :, N:].permute(0, 2, 1, 3).reshape(B, N, dh)
                return arr_near, arr_far

            base_b = dh // Bf
            sizes = [base_b] * (Bf - 1) + [dh - base_b * (Bf - 1)]
            near_parts, far_parts = [], []
            cur = 0
            for b, sz in enumerate(sizes):
                Yb = torch.bmm(S[:, b], R[..., cur:cur + sz])
                near_parts.append(Yb[:, :N])
                far_parts.append(Yb[:, N:])
                cur += sz
            return torch.cat(near_parts, dim=-1), torch.cat(far_parts, dim=-1)

        if mode == "complex_spinor":
            assert dh % (2 * Bf) == 0, f"d_h={dh} must be divisible by 2*B_freq={2*Bf}"
            cb = dh // (2 * Bf)
            S_ang = decay * torch.sin(phi)

            WnC = Wn_b * C
            WnS = Wn_b * S_ang
            WfC = Wf_b * C
            WfS = Wf_b * S_ang

            src = torch.cat(
                [
                    torch.cat([WnC * om_a_b, WnC * al_b], dim=-1),
                    torch.cat([WnS * om_a_b, WnS * al_b], dim=-1),
                    torch.cat([WfC * om_a_b, WfC * al_b], dim=-1),
                    torch.cat([WfS * om_a_b, WfS * al_b], dim=-1),
                ],
                dim=2,
            )  # (B, Bf, 4*N, 2*N)
            idx_4n = idx_b.expand(B, Bf, N, 2 * N).repeat(1, 1, 4, 1)
            M = torch.zeros(B, Bf, 4 * N, LN, device=ring.device, dtype=ring.dtype)
            M.scatter_add_(dim=-1, index=idx_4n, src=src.to(ring.dtype))

            R_band = R.view(B, LN, Bf, 2 * cb).permute(0, 2, 1, 3)  # (B, Bf, LN, 2*cb)
            Y = torch.matmul(M, R_band)  # (B, Bf, 4*N, 2*cb)

            Y_nC = Y[:, :, :N]
            Y_nS = Y[:, :, N:2 * N]
            Y_fC = Y[:, :, 2 * N:3 * N]
            Y_fS = Y[:, :, 3 * N:]

            psi_near_u = Y_nC[..., :cb] - Y_nS[..., cb:]
            psi_near_v = Y_nS[..., :cb] + Y_nC[..., cb:]
            psi_far_u = Y_fC[..., :cb] - Y_fS[..., cb:]
            psi_far_v = Y_fS[..., :cb] + Y_fC[..., cb:]
            return psi_near_u, psi_near_v, psi_far_u, psi_far_v

        raise ValueError(f"Unknown mode: {mode}")


# ------------------------------------------------------------------ Optional Inline CUDA Register Kernel Probe
_CUDA_PROBE_CACHE: Dict[str, Any] = {}

_CUDA_FUSED_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_2tap_pos_cos_kernel(
    const float* __restrict__ ring,      // (B, L_buf, N, dh)
    const float* __restrict__ delta,     // (B, N, N)
    const float* __restrict__ A,         // (B, N, N)
    const float* __restrict__ w_far,     // (B, N, N)
    const float* __restrict__ omega,     // (B_freq,) or nullptr
    const float* __restrict__ theta,     // (B, B_freq, N) or nullptr
    const float* __restrict__ eta,       // (B_freq,) or nullptr
    float* __restrict__ arr_near,        // (B, N, dh)
    float* __restrict__ arr_far,         // (B, N, dh)
    int B, int L_buf, int N, int dh, int B_freq, int cos_mode, int has_eta
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N * dh;
    if (idx >= total) return;

    int d = idx % dh;
    int tmp = idx / dh;
    int i = tmp % N;
    int b = tmp / N;

    int band = 0;
    if (cos_mode) {
        int db = dh / B_freq;
        band = d / db;
        if (band >= B_freq) band = B_freq - 1;
    }

    float om = cos_mode ? omega[band] : 0.0f;
    float th_i = cos_mode ? theta[(b * B_freq + band) * N + i] : 0.0f;
    float et = (cos_mode && has_eta) ? eta[band] : 0.0f;

    float acc_n = 0.0f;
    float acc_f = 0.0f;

    int row_off = (b * N + i) * N;
    int ring_b_off = b * L_buf * N * dh;

    for (int j = 0; j < N; ++j) {
        float del = delta[row_off + j];
        int tau0 = (int)floorf(del);
        if (tau0 < 0) tau0 = 0;
        if (tau0 > L_buf - 1) tau0 = L_buf - 1;
        int tau1 = tau0 + 1;
        if (tau1 > L_buf - 1) tau1 = L_buf - 1;
        float alpha = del - (float)tau0;

        float r0 = ring[ring_b_off + (tau0 * N + j) * dh + d];
        float r1 = ring[ring_b_off + (tau1 * N + j) * dh + d];
        float val = (1.0f - alpha) * r0 + alpha * r1;

        float a_ij = A[row_off + j];
        float wf_ij = w_far[row_off + j];
        float mod = 1.0f;
        if (cos_mode) {
            float th_j = theta[(b * B_freq + band) * N + j];
            float phi = om * del + th_i - th_j;
            float dec = has_eta ? expf(-et * del) : 1.0f;
            mod = dec * cosf(phi);
        }
        acc_n += a_ij * (1.0f - wf_ij) * mod * val;
        acc_f += a_ij * wf_ij * mod * val;
    }

    int out_idx = (b * N + i) * dh + d;
    arr_near[out_idx] = acc_n;
    arr_far[out_idx] = acc_f;
}

__global__ void fused_2tap_spinor_kernel(
    const float* __restrict__ ring,      // (B, L_buf, N, dh) with dh = 2 * B_freq * cb
    const float* __restrict__ delta,     // (B, N, N)
    const float* __restrict__ A,         // (B, N, N)
    const float* __restrict__ w_far,     // (B, N, N)
    const float* __restrict__ omega,     // (B_freq,)
    const float* __restrict__ theta,     // (B, B_freq, N)
    const float* __restrict__ eta,       // (B_freq,) or nullptr
    float* __restrict__ psi_n_u,         // (B, B_freq, N, cb)
    float* __restrict__ psi_n_v,         // (B, B_freq, N, cb)
    float* __restrict__ psi_f_u,         // (B, B_freq, N, cb)
    float* __restrict__ psi_f_v,         // (B, B_freq, N, cb)
    int B, int L_buf, int N, int dh, int B_freq, int cb, int has_eta
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * B_freq * N * cb;
    if (idx >= total) return;

    int c = idx % cb;
    int t1 = idx / cb;
    int i = t1 % N;
    int t2 = t1 / N;
    int band = t2 % B_freq;
    int b = t2 / B_freq;

    float om = omega[band];
    float th_i = theta[(b * B_freq + band) * N + i];
    float et = has_eta ? eta[band] : 0.0f;

    int du = band * (2 * cb) + c;
    int dv = du + cb;
    int row_off = (b * N + i) * N;
    int ring_b_off = b * L_buf * N * dh;

    float nu = 0.0f, nv = 0.0f, fu = 0.0f, fv = 0.0f;
    for (int j = 0; j < N; ++j) {
        float del = delta[row_off + j];
        int tau0 = (int)floorf(del);
        if (tau0 < 0) tau0 = 0;
        if (tau0 > L_buf - 1) tau0 = L_buf - 1;
        int tau1 = tau0 + 1;
        if (tau1 > L_buf - 1) tau1 = L_buf - 1;
        float alpha = del - (float)tau0;

        int slot0 = ring_b_off + (tau0 * N + j) * dh;
        int slot1 = ring_b_off + (tau1 * N + j) * dh;
        float u = (1.0f - alpha) * ring[slot0 + du] + alpha * ring[slot1 + du];
        float v = (1.0f - alpha) * ring[slot0 + dv] + alpha * ring[slot1 + dv];

        float a_ij = A[row_off + j];
        float wf_ij = w_far[row_off + j];
        float th_j = theta[(b * B_freq + band) * N + j];
        float phi = om * del + th_i - th_j;
        float dec = has_eta ? expf(-et * del) : 1.0f;
        float C = dec * cosf(phi);
        float S = dec * sinf(phi);

        float rot_u = C * u - S * v;
        float rot_v = S * u + C * v;
        float wn = a_ij * (1.0f - wf_ij);
        float wf = a_ij * wf_ij;
        nu += wn * rot_u;
        nv += wn * rot_v;
        fu += wf * rot_u;
        fv += wf * rot_v;
    }

    psi_n_u[idx] = nu;
    psi_n_v[idx] = nv;
    psi_f_u[idx] = fu;
    psi_f_v[idx] = fv;
}

std::vector<torch::Tensor> launch_pos_cos_fwd(
    torch::Tensor ring, torch::Tensor delta, torch::Tensor A, torch::Tensor w_far,
    torch::Tensor omega, torch::Tensor theta, torch::Tensor eta,
    int B_freq, int cos_mode, int has_eta
) {
    int B = ring.size(0), L_buf = ring.size(1), N = ring.size(2), dh = ring.size(3);
    auto opts = ring.options();
    auto arr_near = torch::empty({B, N, dh}, opts);
    auto arr_far = torch::empty({B, N, dh}, opts);
    int total = B * N * dh;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    fused_2tap_pos_cos_kernel<<<blocks, threads>>>(
        ring.data_ptr<float>(), delta.data_ptr<float>(), A.data_ptr<float>(), w_far.data_ptr<float>(),
        cos_mode ? omega.data_ptr<float>() : nullptr,
        cos_mode ? theta.data_ptr<float>() : nullptr,
        has_eta ? eta.data_ptr<float>() : nullptr,
        arr_near.data_ptr<float>(), arr_far.data_ptr<float>(),
        B, L_buf, N, dh, B_freq, cos_mode, has_eta
    );
    return {arr_near, arr_far};
}

std::vector<torch::Tensor> launch_spinor_fwd(
    torch::Tensor ring, torch::Tensor delta, torch::Tensor A, torch::Tensor w_far,
    torch::Tensor omega, torch::Tensor theta, torch::Tensor eta,
    int B_freq, int has_eta
) {
    int B = ring.size(0), L_buf = ring.size(1), N = ring.size(2), dh = ring.size(3);
    int cb = dh / (2 * B_freq);
    auto opts = ring.options();
    auto pnu = torch::empty({B, B_freq, N, cb}, opts);
    auto pnv = torch::empty({B, B_freq, N, cb}, opts);
    auto pfu = torch::empty({B, B_freq, N, cb}, opts);
    auto pfv = torch::empty({B, B_freq, N, cb}, opts);
    int total = B * B_freq * N * cb;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    fused_2tap_spinor_kernel<<<blocks, threads>>>(
        ring.data_ptr<float>(), delta.data_ptr<float>(), A.data_ptr<float>(), w_far.data_ptr<float>(),
        omega.data_ptr<float>(), theta.data_ptr<float>(),
        has_eta ? eta.data_ptr<float>() : nullptr,
        pnu.data_ptr<float>(), pnv.data_ptr<float>(), pfu.data_ptr<float>(), pfv.data_ptr<float>(),
        B, L_buf, N, dh, B_freq, cb, has_eta
    );
    return {pnu, pnv, pfu, pfv};
}
"""

_CPP_DECL = """
std::vector<torch::Tensor> launch_pos_cos_fwd(
    torch::Tensor ring, torch::Tensor delta, torch::Tensor A, torch::Tensor w_far,
    torch::Tensor omega, torch::Tensor theta, torch::Tensor eta,
    int B_freq, int cos_mode, int has_eta
);
std::vector<torch::Tensor> launch_spinor_fwd(
    torch::Tensor ring, torch::Tensor delta, torch::Tensor A, torch::Tensor w_far,
    torch::Tensor omega, torch::Tensor theta, torch::Tensor eta,
    int B_freq, int has_eta
);
"""


def _import_msvc_env() -> bool:
    """Imports MSVC x64 environment from vcvars64.bat if cl.exe is not already on PATH."""
    if shutil.which("cl") is not None:
        return True
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    candidates = [
        Path(pf) / "Microsoft Visual Studio" / "2022" / "Community" / "VC" / "Auxiliary" / "Build" / "vcvars64.bat",
        Path(pf) / "Microsoft Visual Studio" / "2022" / "BuildTools" / "VC" / "Auxiliary" / "Build" / "vcvars64.bat",
        Path(pf) / "Microsoft Visual Studio" / "2022" / "Professional" / "VC" / "Auxiliary" / "Build" / "vcvars64.bat",
        Path(pf86) / "Microsoft Visual Studio" / "2022" / "BuildTools" / "VC" / "Auxiliary" / "Build" / "vcvars64.bat",
    ]
    vcvars = next((p for p in candidates if p.exists()), None)
    if vcvars is None:
        return False
    try:
        res = subprocess.run(
            f'cmd /c "call "{vcvars}" >nul 2>&1 && set"',
            capture_output=True,
            text=True,
            timeout=25,
            shell=False,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0:
            return False
        for line in res.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                if k:
                    os.environ[k] = v
        os.environ["DISTUTILS_USE_SDK"] = "1"
        os.environ["VSLANG"] = "1033"
        os.environ["PYTHONIOENCODING"] = "utf-8"
        return shutil.which("cl") is not None
    except Exception:
        return False


def _ensure_cuda_toolkit_env() -> bool:
    if shutil.which("nvcc") is not None:
        return True
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    cuda_root = Path(pf) / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if not cuda_root.exists():
        return False
    versions = sorted(cuda_root.glob("v*"), reverse=True)
    for ver in versions:
        nvcc = ver / "bin" / "nvcc.exe"
        if nvcc.exists():
            os.environ["CUDA_HOME"] = str(ver)
            os.environ["PATH"] = str(ver / "bin") + os.pathsep + os.environ.get("PATH", "")
            return True
    return False


def probe_and_build_cuda_fused_gather(try_compile: bool = True) -> Dict[str, Any]:
    """
    Probes WSL Triton and Windows inline CUDA C++ extension availability.
    Returns status dict with 'has_wsl_triton', 'has_inline_cuda', 'ext', and 'reason'.
    """
    if "result" in _CUDA_PROBE_CACHE:
        return _CUDA_PROBE_CACHE["result"]

    has_wsl_triton = False
    try:
        r = subprocess.run(
            ["wsl", "python3", "-c", "import triton; print(triton.__version__)"],
            capture_output=True,
            text=True,
            timeout=5,
            encoding="utf-8",
            errors="replace",
        )
        has_wsl_triton = (r.returncode == 0)
    except Exception:
        has_wsl_triton = False

    res: Dict[str, Any] = {
        "has_wsl_triton": has_wsl_triton,
        "has_inline_cuda": False,
        "ext": None,
        "reason": "",
    }

    if not torch.cuda.is_available():
        res["reason"] = "CUDA not available"
        _CUDA_PROBE_CACHE["result"] = res
        return res

    if not try_compile:
        res["reason"] = "compile skipped"
        _CUDA_PROBE_CACHE["result"] = res
        return res

    try:
        has_nvcc = _ensure_cuda_toolkit_env()
        has_msvc = _import_msvc_env()
        if not has_nvcc:
            res["reason"] = "nvcc not found"
            _CUDA_PROBE_CACHE["result"] = res
            return res
        if not has_msvc:
            res["reason"] = "MSVC cl.exe not found"
            _CUDA_PROBE_CACHE["result"] = res
            return res
        if shutil.which("ninja") is None:
            # torch cpp_extension works with or without ninja if setuptools builds, or ninja may be in PATH via VS
            pass
        from torch.utils.cpp_extension import load_inline
        ext = load_inline(
            name="tnn_v7_fused_spinor_gather",
            cpp_sources=[_CPP_DECL],
            cuda_sources=[_CUDA_FUSED_SRC],
            functions=["launch_pos_cos_fwd", "launch_spinor_fwd"],
            with_cuda=True,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
        res["has_inline_cuda"] = True
        res["ext"] = ext
        res["reason"] = "compiled inline CUDA register kernel"
    except Exception as exc:
        res["reason"] = f"inline CUDA fallback: {type(exc).__name__}: {str(exc)[:180]}"

    _CUDA_PROBE_CACHE["result"] = res
    return res


class CudaFusedRegisterSpinorGather(nn.Module):
    """
    Register-resident O(B * N * d_h) CUDA forward kernel wrapper for Exp 33A inference.
    Automatically delegates to SlotFactorizedSpinorGather if inline CUDA is unavailable
    or inputs require autograd / non-fp32 / non-divisible cos_wave bands.
    """

    def __init__(self, n_elements: int, l_buf: int, B_freq: int = 4, try_compile: bool = True):
        super().__init__()
        self.N = int(n_elements)
        self.l_buf = int(l_buf)
        self.B_freq = int(B_freq)
        self.fallback = SlotFactorizedSpinorGather(n_elements, l_buf, B_freq=B_freq)
        probe = probe_and_build_cuda_fused_gather(try_compile=try_compile)
        self.ext = probe["ext"]
        self.has_cuda_kernel = bool(probe["has_inline_cuda"])

    def forward(
        self,
        ring: torch.Tensor,
        delta: torch.Tensor,
        A: torch.Tensor,
        w_far: torch.Tensor,
        mode: str = "complex_spinor",
        omega: Optional[torch.Tensor] = None,
        theta_phase: Optional[torch.Tensor] = None,
        eta_decohere: Optional[torch.Tensor] = None,
    ):
        can_use_cuda = (
            self.has_cuda_kernel
            and self.ext is not None
            and ring.is_cuda
            and ring.dtype == torch.float32
            and not torch.is_grad_enabled()
        )
        B, _, N, dh = ring.shape
        if can_use_cuda and mode in ("pos_softmax", "cos_wave"):
            if mode == "cos_wave" and dh % self.B_freq != 0:
                can_use_cuda = False
            if can_use_cuda:
                has_eta = 1 if eta_decohere is not None else 0
                cos_mode = 1 if mode == "cos_wave" else 0
                om = omega.contiguous() if omega is not None else torch.empty(0, device=ring.device, dtype=torch.float32)
                th = (
                    _expand_theta(theta_phase, B, N, self.B_freq).contiguous()
                    if theta_phase is not None
                    else torch.empty(0, device=ring.device, dtype=torch.float32)
                )
                et = eta_decohere.contiguous() if eta_decohere is not None else torch.empty(0, device=ring.device, dtype=torch.float32)
                out = self.ext.launch_pos_cos_fwd(
                    ring.contiguous(), delta.contiguous(), A.contiguous(), w_far.contiguous(),
                    om, th, et, self.B_freq, cos_mode, has_eta,
                )
                return out[0], out[1]

        if can_use_cuda and mode == "complex_spinor" and dh % (2 * self.B_freq) == 0:
            has_eta = 1 if eta_decohere is not None else 0
            th = _expand_theta(theta_phase, B, N, self.B_freq).contiguous()
            et = eta_decohere.contiguous() if eta_decohere is not None else torch.empty(0, device=ring.device, dtype=torch.float32)
            out = self.ext.launch_spinor_fwd(
                ring.contiguous(), delta.contiguous(), A.contiguous(), w_far.contiguous(),
                omega.contiguous(), th, et, self.B_freq, has_eta,
            )
            return out[0], out[1], out[2], out[3]

        return self.fallback(
            ring, delta, A, w_far, mode=mode,
            omega=omega, theta_phase=theta_phase, eta_decohere=eta_decohere,
        )
