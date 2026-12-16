"""
Exp 26 (TNN-V): Inference-Time Stochastic Resonance Across Smooth, Subthreshold-Excitable,
4-Bit Quantized, and Lesioned Regimes (8K & 24K Budgets, 10 Seeds, 60 Epochs).

Protocol:
  - Budgets: 8,000 (+/- 1.0%) and 24,000 (+/- 1.0%) parameters
  - Training: N5_SpatialAnneal_Dynamic3D, 60 epochs (val_every=10),
              3-seed inner validation (VAL_SEEDS=[101, 202, 303]) over LR_GRID & SIGMA0_GRID,
              10-seed test evaluation (SEEDS_10)
  - 9 Inference-Time Noise Levels:
      SIGMA_INF_GRID = [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.70]
      (deterministic 1-pass at sigma_inf=0.0; 10 MC draws with averaged predicted
       probabilities at sigma_inf > 0.0 using deterministic per-seed/per-draw RNG)
  - 4 Regimes at BOTH 8K and 24K:
      1. SR1_Smooth_Intact                  : smooth dynamic N5 evaluated intact
      2. SR2_Subthreshold_Excitable         : excitable-gate N5 evaluated on attenuated weak stream
      3. SR3_Quantized_4Bit_Delay           : smooth dynamic N5 evaluated under 4-bit coords & delays
      4. SR4_Lesioned_30_50_ThermalDispersion: smooth dynamic N5 under 30% & 50% mid-inference lesion
                                               with density-deficit thermal dispersion kicks
  - Statistics:
      For every (budget, regime), finds peak sigma* > 0 and tests all 8 sigma > 0 levels vs
      sigma = 0.0 with 8-comparison Holm-Bonferroni correction, paired Student-t, Wilcoxon,
      Cohen's d_z, and TOST (+/- 1.0 pt).
  - Resumable JSON checkpoints: results/exp26_<budget>_<regime>.json
  - Summary JSON: results/exp26_stochastic_resonance.json
  - 2x3 Figure: figures/exp26_tnn_v5_stochastic_resonance.png

Usage:
  python experiments/exp26_stochastic_resonance.py --smoke
  python experiments/exp26_stochastic_resonance.py --run --plot
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn.functional as F
from adjustText import adjust_text

from src.tnn_v5 import (
    DEFAULT_EPOCHS,
    DEFAULT_VAL_EVERY,
    LR_GRID,
    SEEDS_10,
    SIGMA0_GRID,
    VAL_SEEDS,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    build_tnn_v5,
    count_params,
    describe_10seed,
    get_task1_multilag3_loaders,
    get_weak_longlag_loaders,
    paired_test_v5,
    set_seed,
    train_model_v5,
)
from src.tnn_v5.stats_v5 import run_condition_resumable, select_hparams_3seed
from src.tnn_v5.stochastic_core import _quantize_uniform, apply_lesion, make_alive_mask
from src.tnn_v6.metrics_v6 import model_macs

torch.set_float32_matmul_precision("high")

RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
LOG_PATH = RESULTS / "v5_v6_marathon.log"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BUDGETS: List[Tuple[str, int]] = [("8K", 8000), ("24K", 24000)]
COND_MODEL = "N5_SpatialAnneal_Dynamic3D"
SIGMA_INF_GRID: List[float] = [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.70]
MC_DRAWS: int = 10
LESION_STEP: int = 4
LESION_FRACS: Tuple[float, ...] = (0.30, 0.50)

REGIMES: List[str] = [
    "SR1_Smooth_Intact",
    "SR2_Subthreshold_Excitable",
    "SR3_Quantized_4Bit_Delay",
    "SR4_Lesioned_30_50_ThermalDispersion",
]

_LOADER_CACHE: Dict[str, Dict[str, Any]] = {}


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_loaders(kind: str) -> Dict[str, Any]:
    if kind not in _LOADER_CACHE:
        if kind == "t1":
            _LOADER_CACHE[kind] = get_task1_multilag3_loaders(batch_size=512)
        elif kind == "weak":
            _LOADER_CACHE[kind] = get_weak_longlag_loaders(batch_size=512)
        else:
            raise ValueError(f"Unknown loader kind: {kind}")
    return _LOADER_CACHE[kind]


def make_model(target: int, sigma_0: float, excitable_gate: bool) -> torch.nn.Module:
    return build_tnn_v5(
        cond=COND_MODEL,
        d_in=14,
        d_out=4,
        target=target,
        l_buf=12,
        sigma_0=float(sigma_0),
        excitable_gate=excitable_gate,
    ).to(DEV)


@torch.no_grad()
def eval_stream_val(model: torch.nn.Module, ld: Dict[str, Any]) -> float:
    model.eval()
    ok = None
    tot = 0
    for xb, yb in ld["val"]:
        out = model(xb, return_sequence=True)
        c = (out.argmax(-1) == yb).float()
        ok = c.sum(0) if ok is None else ok + c.sum(0)
        tot += yb.size(0)
    acc = (ok / max(1, tot) * 100.0).cpu().numpy()
    return float(acc[2:].mean())


def fit_one(
    target: int,
    excitable_gate: bool,
    loader_kind: str,
    lr: float,
    sigma_0: float,
    seed: int,
    epochs: int = DEFAULT_EPOCHS,
    val_every: int = DEFAULT_VAL_EVERY,
    track_traj: bool = False,
) -> Tuple[torch.nn.Module, float, List[float]]:
    ld = get_loaders(loader_kind)
    set_seed(seed)
    model = make_model(target=target, sigma_0=sigma_0, excitable_gate=excitable_gate)

    def loss_fn(m, xb, yb):
        out = m(xb, return_sequence=True)
        return F.cross_entropy(out[:, 2:].reshape(-1, 4), yb[:, 2:].reshape(-1))

    val_traj: List[float] = []
    if track_traj:
        def val_fn(m):
            s = eval_stream_val(m, ld)
            val_traj.append(s)
            return s
    else:
        val_fn = lambda m: eval_stream_val(m, ld)

    best_val = train_model_v5(
        model=model,
        loader=ld["train"],
        lr=lr,
        epochs=epochs,
        loss_fn=loss_fn,
        val_fn=val_fn,
        val_every=val_every,
    )
    return model, float(best_val), val_traj


@torch.no_grad()
def eval_mc_point(
    model: torch.nn.Module,
    loader,
    lag_tensor: torch.Tensor,
    shift: int,
    lags: Sequence[int],
    regime: str,
    sigma_inf: float,
    sigma_idx: int,
    seed: int,
    mc_draws: int = MC_DRAWS,
    lesion_frac: float = 0.0,
    lesion_step: int = LESION_STEP,
) -> Dict[str, float]:
    """
    Evaluate one sigma_inf level.
    For sigma_inf == 0.0: 1 deterministic forward pass.
    For sigma_inf > 0.0: mc_draws passes with deterministic per-(seed, sigma_idx, draw, batch) RNG,
    averaging predicted softmax probabilities across draws before argmax.
    """
    model.eval()
    n_draws = 1 if sigma_inf == 0.0 else int(mc_draws)
    ok = None
    tot = 0
    preds = []
    lesion_seed = 9000 + int(seed)

    for b_idx, (xb, yb) in enumerate(loader):
        probs_sum = None
        for d in range(n_draws):
            if n_draws > 1:
                eval_seed = int(seed) * 10000 + int(sigma_idx) * 100 + int(d) + int(b_idx) * 1000000
                set_seed(eval_seed)
            out = model(
                xb,
                return_sequence=True,
                lesion_frac=float(lesion_frac),
                lesion_step=int(lesion_step),
                lesion_seed=lesion_seed,
                reconfig_on=True,
                sr_regime=regime,
                sigma_inf=float(sigma_inf),
            )
            pr = F.softmax(out, dim=-1)
            probs_sum = pr if probs_sum is None else probs_sum + pr
        pred = (probs_sum / float(n_draws)).argmax(-1)
        c = (pred == yb).float()
        ok = c.sum(0) if ok is None else ok + c.sum(0)
        tot += yb.size(0)
        preds.append(c)

    acc = (ok / max(1, tot) * 100.0).cpu().numpy()
    correct = torch.cat(preds, 0)
    lag_idx = lag_tensor.to(correct.device)
    res: Dict[str, float] = {
        "overall": float(acc[2:].mean()),
        "pre": float(acc[4:shift].mean()),
        "shock": float(acc[shift:shift + 2].mean()),
        "post": float(acc[shift + 2:].mean()),
    }
    if lesion_frac > 0.0:
        res["post_lesion"] = float(acc[lesion_step:].mean())
    for li, lag in enumerate(lags):
        m_post = lag_idx[:, shift + 2:] == li
        res[f"lag{lag}"] = float(correct[:, shift + 2:][m_post].mean().item() * 100.0) if m_post.any() else float("nan")
        m_all = lag_idx[:, 2:] == li
        res[f"lag{lag}_all"] = float(correct[:, 2:][m_all].mean().item() * 100.0) if m_all.any() else float("nan")
    return res


@torch.no_grad()
def measure_sr2_diagnostics(
    model: torch.nn.Module,
    xb: torch.Tensor,
    sigma_grid: Sequence[float],
    seed: int,
    mc_draws: int = MC_DRAWS,
) -> List[Dict[str, float]]:
    """
    Exact step-mirrored measurement of pre-gate far-channel amplitude u_far,
    excitable gate activation g_exc, and threshold-crossing rate (u_far > theta_c)
    across sigma_inf levels.
    """
    model.eval()
    core = model.core
    xb = xb[: min(256, xb.shape[0])]
    B, T, _ = xb.shape
    ext_all = core.encode(xb)

    # First collect deterministic trajectory states (same base inputs up to far channel)
    # and run exact SR2 threshold crossing per sigma_inf.
    out_rows: List[Dict[str, float]] = []
    for si, s_inf in enumerate(sigma_grid):
        n_draws = 1 if s_inf == 0.0 else int(mc_draws)
        u_vals = []
        g_vals = []
        cross_vals = []
        for d in range(n_draws):
            if n_draws > 1:
                set_seed(int(seed) * 10000 + int(si) * 100 + int(d) + 555)
            st = core.init_state(B)
            for t in range(T):
                h, uf, us, ring = st["h"], st["uf"], st["us"], st["ring"]
                hn = core.norm(h)
                q_lin, k_lin = core.Wq_Wk(hn).chunk(2, dim=-1)
                q = q_lin + core.Eq.unsqueeze(0)
                k = k_lin + core.Ek.unsqueeze(0)
                lg = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(core.d_r)
                A = F.softmax(lg, dim=-1)

                rawp, ml = st["rawp"], st["ml"]
                ext = ext_all[:, t]
                if core.pos_mode == "dynamic":
                    mh = core.motion_head(hn + 0.5 * torch.tanh(ext))
                    mob = torch.sigmoid(core.mob_raw).view(1, core.N, 1)
                    rawp = 0.90 * rawp + 0.10 * core.raw_p0.unsqueeze(0) + mob * 0.85 * torch.tanh(mh[..., :3])
                    ml = 0.85 * ml + 0.15 * core.ml0.unsqueeze(0) + 0.5 * mh[..., 3:]

                p = core.box * torch.tanh(rawp / core.box)
                _, delta = core._delays_from_p(p, ml)

                tau0 = delta.floor().long().clamp(0, core.l_buf - 2)
                alpha = delta - tau0.to(delta.dtype)
                ring_flat = ring.reshape(B, core.l_buf * core.N, core.dh)
                flat0 = (tau0 * core.N + core.arange_n).reshape(B, core.N * core.N)
                m0 = torch.gather(ring_flat, 1, flat0.unsqueeze(-1).expand(-1, -1, core.dh)).view(B, core.N, core.N, core.dh)
                m1 = torch.gather(ring_flat, 1, (flat0 + core.N).unsqueeze(-1).expand(-1, -1, core.dh)).view(B, core.N, core.N, core.dh)
                interp = (1.0 - alpha).unsqueeze(-1) * m0 + alpha.unsqueeze(-1) * m1

                w_far = torch.sigmoid(2.0 * (delta - 1.5))
                W_pair = torch.stack([A * (1.0 - w_far), A * w_far], dim=2)
                nf = torch.matmul(W_pair, interp)
                arr_near, arr_far = nf[:, :, 0], nf[:, :, 1]

                if s_inf > 0.0:
                    arr_far = arr_far + float(s_inf) * torch.randn_like(arr_far)
                u_far = arr_far.norm(dim=-1, keepdim=True) / math.sqrt(core.dh)
                g_exc = torch.sigmoid(core.exc_beta * (u_far - core.exc_theta))

                if t >= 2:
                    u_vals.append(float(u_far.mean().item()))
                    g_vals.append(float(g_exc.mean().item()))
                    cross_vals.append(float((u_far > core.exc_theta).float().mean().item() * 100.0))

                arr_far_gated = arr_far * g_exc
                uf_new = 0.30 * uf + 0.70 * torch.tanh(arr_near + arr_far_gated + ext)
                beta = torch.sigmoid(core.beta_raw)
                us_new = beta * us + (1.0 - beta) * uf_new
                far_in = arr_far_gated + 0.25 * us_new

                zh, rh, nh = core.gru_h(h).chunk(3, dim=-1)
                zef, ref, nef = core.gru_ef(torch.cat([ext + 0.5 * arr_near, far_in], dim=-1)).chunk(3, dim=-1)
                zg = torch.sigmoid(zh + zef)
                rg = torch.sigmoid(rh + ref)
                cand = torch.tanh(nef + rg * nh)

                m = core.mass().view(1, core.N)
                surp = (ext - arr_near).norm(dim=-1) / math.sqrt(core.dh)
                plast = ((1.0 - m) * 0.86 + 0.06 + 0.45 * m * torch.tanh(surp)).clamp(0.05, 1.0)
                z_eff = plast.unsqueeze(-1) * zg
                h_new = (1.0 - z_eff) * h + z_eff * cand
                msg = core.msg_proj(core.norm(h_new))
                ring_new = torch.cat([msg.unsqueeze(1), ring[:, :-1]], dim=1)
                st = {"h": h_new, "uf": uf_new, "us": us_new, "ring": ring_new, "rawp": rawp, "ml": ml}

        out_rows.append({
            "sigma_inf": float(s_inf),
            "u_far_mean": float(np.mean(u_vals)),
            "g_exc_mean": float(np.mean(g_vals)),
            "pct_above_theta": float(np.mean(cross_vals)),
        })
    return out_rows


@torch.no_grad()
def measure_sr3_diagnostics(
    model: torch.nn.Module,
    xb: torch.Tensor,
    sigma_grid: Sequence[float],
    seed: int,
    mc_draws: int = MC_DRAWS,
) -> List[Dict[str, float]]:
    """
    Measures 4-bit coordinate & delay quantization error (raw single-draw vs 10-draw MC-averaged
    effective dithering recovery) across sigma_inf levels.
    """
    model.eval()
    core = model.core
    xb = xb[: min(256, xb.shape[0])]
    B, T, _ = xb.shape
    ext_all = core.encode(xb)
    st = core.init_state(B)
    off_mask = ~torch.eye(core.N, dtype=torch.bool, device=xb.device)

    p_traj = []
    ml_traj = []
    delta_traj = []
    for t in range(T):
        st = core.step(st, ext_all[:, t], t_step=t, sr_regime="SR1_Smooth_Intact", sigma_inf=0.0)
        if t >= 2:
            p = core.box * torch.tanh(st["rawp"] / core.box)
            _, delta = core._delays_from_p(p, st["ml"])
            p_traj.append(p)
            ml_traj.append(st["ml"])
            delta_traj.append(delta)

    p_all = torch.stack(p_traj, dim=0)
    ml_all = torch.stack(ml_traj, dim=0)
    delta_all = torch.stack(delta_traj, dim=0)

    rows: List[Dict[str, float]] = []
    for si, s_inf in enumerate(sigma_grid):
        n_draws = 1 if s_inf == 0.0 else int(mc_draws)
        raw_maes = []
        p_sum = torch.zeros_like(p_all)
        d_sum = torch.zeros_like(delta_all)
        for d in range(n_draws):
            if n_draws > 1:
                set_seed(int(seed) * 10000 + int(si) * 100 + int(d) + 777)
            p_in = p_all + float(s_inf) * torch.randn_like(p_all) if s_inf > 0.0 else p_all
            p_q = _quantize_uniform(p_in, -core.box, core.box, levels=16)
            _, d_from_pq = core._delays_from_p(p_q.reshape(-1, core.N, 3), ml_all.reshape(-1, core.N, 5))
            d_from_pq = d_from_pq.view_as(delta_all)
            if s_inf > 0.0:
                d_from_pq = d_from_pq + (0.5 * float(s_inf)) * torch.randn_like(d_from_pq)
            d_q = _quantize_uniform(d_from_pq, 0.0, core.l_buf - 1.001, levels=16)
            raw_maes.append(float((d_q - delta_all)[..., off_mask].abs().mean().item()))
            p_sum += p_q
            d_sum += d_q
        p_mc = p_sum / float(n_draws)
        d_mc = d_sum / float(n_draws)
        mc_mae = float((d_mc - delta_all)[..., off_mask].abs().mean().item())
        p_mc_mae = float((p_mc - p_all).abs().mean().item())
        rows.append({
            "sigma_inf": float(s_inf),
            "quant_delta_mae_raw": float(np.mean(raw_maes)),
            "quant_delta_mae_mc": mc_mae,
            "quant_p_mae_mc": p_mc_mae,
        })
    return rows


@torch.no_grad()
def measure_sr4_diagnostics(
    model: torch.nn.Module,
    xb: torch.Tensor,
    seed: int,
    diag_sigma: float = 0.25,
    lesion_step: int = LESION_STEP,
) -> Dict[str, Any]:
    """
    Measures local receptor-density deficit vs post-lesion 3D thermal dispersion displacement
    profile for both 30% and 50% mid-inference element destruction.
    """
    model.eval()
    core = model.core
    xb = xb[: min(256, xb.shape[0])]
    B, T, _ = xb.shape
    ext_all = core.encode(xb)
    lesion_seed = 9000 + int(seed)

    out: Dict[str, Any] = {}
    for lfrac in LESION_FRACS:
        ltag = f"L{int(round(lfrac * 100))}"
        st = core.init_state(B)
        alive = None
        deficits_onset: List[float] = []
        disps_onset: List[float] = []
        all_deficits: List[float] = []
        all_disps: List[float] = []
        step_disp: List[float] = []
        step_deficit: List[float] = []

        for t in range(T):
            if alive is None and t >= lesion_step:
                alive = make_alive_mask(B, core.N, lfrac, lesion_seed, xb.device, xb.dtype)
                st = apply_lesion(st, alive)
            ext = ext_all[:, t]
            if alive is not None:
                ext = ext * alive.unsqueeze(-1)

            if alive is not None:
                hn = core.norm(st["h"])
                q_lin, k_lin = core.Wq_Wk(hn).chunk(2, dim=-1)
                q = q_lin + core.Eq.unsqueeze(0)
                k = k_lin + core.Ek.unsqueeze(0)
                lg = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(core.d_r)
                A_pre = F.softmax(lg, dim=-1)
                deficit = F.relu(1.0 - (A_pre * alive.unsqueeze(1)).sum(-1))

                st_det = core.step(
                    st, ext, alive=alive, reconfig_on=True, t_step=t,
                    lesion_step=lesion_step, sr_regime="SR4_Lesioned_30_50_ThermalDispersion",
                    sigma_inf=0.0,
                )
                set_seed(int(seed) * 1000 + t * 17 + int(round(lfrac * 100)))
                st_pert = core.step(
                    st, ext, alive=alive, reconfig_on=True, t_step=t,
                    lesion_step=lesion_step, sr_regime="SR4_Lesioned_30_50_ThermalDispersion",
                    sigma_inf=float(diag_sigma),
                )
                p_det = core.box * torch.tanh(st_det["rawp"] / core.box)
                p_pert = core.box * torch.tanh(st_pert["rawp"] / core.box)
                disp = (p_pert - p_det).norm(dim=-1)

                alive_mask = alive[0] > 0.5
                def_elem = deficit[:, alive_mask].mean(0).cpu().numpy()
                disp_elem = disp[:, alive_mask].mean(0).cpu().numpy()
                step_deficit.append(float(def_elem.mean()))
                step_disp.append(float(disp_elem.mean()))
                all_deficits.extend(def_elem.tolist())
                all_disps.extend(disp_elem.tolist())
                if t == lesion_step:
                    deficits_onset.extend(def_elem.tolist())
                    disps_onset.extend(disp_elem.tolist())
                st = st_det
            else:
                st = core.step(
                    st, ext, alive=None, reconfig_on=True, t_step=t,
                    lesion_step=lesion_step, sr_regime="SR1_Smooth_Intact",
                    sigma_inf=0.0,
                )

        r_onset = float(np.corrcoef(deficits_onset, disps_onset)[0, 1]) if len(deficits_onset) > 2 else 0.0
        out[ltag] = {
            "diag_sigma": float(diag_sigma),
            "deficits_onset": deficits_onset,
            "disps_onset": disps_onset,
            "all_deficits": all_deficits,
            "all_disps": all_disps,
            "post_steps": list(range(T - lesion_step)),
            "step_disp": step_disp,
            "step_deficit": step_deficit,
            "pearson_r_onset": r_onset if math.isfinite(r_onset) else 0.0,
        }
    return out


def ensure_smooth_models(
    b_tag: str,
    target: int,
    logger: MarathonLogger,
    epochs: int = DEFAULT_EPOCHS,
    val_every: int = DEFAULT_VAL_EVERY,
) -> Dict[str, Any]:
    """
    Trains (or resumes) the shared smooth N5_SpatialAnneal_Dynamic3D model on T1_MultiLag_2_5_9
    for budget b_tag, storing 3-seed val selection and 10-seed weights so SR1, SR3, and SR4
    evaluate the exact same trained networks (zero retraining variance across regimes).
    """
    cache_pt = RESULTS / f"exp26_smooth_models_{b_tag}.pt"
    val_json = RESULTS / f"exp26_smooth_val_{b_tag}.json"
    ld = get_loaders("t1")

    if val_json.exists():
        with open(val_json, "r", encoding="utf-8") as f:
            vstate = json.load(f)
    else:
        vstate = {"val_configs": {}, "best_lr": None, "best_sigma0": None, "best_obj": None}

    def _on_cfg(k: str, rec: Dict[str, Any]) -> None:
        vstate["val_configs"][k] = rec
        atomic_write_json(val_json, vstate)

    sel = select_hparams_3seed(
        run_fn=lambda lr, s0, vs: fit_one(target, False, "t1", lr, s0, vs, epochs, val_every, False)[1],
        has_sigma=True,
        lr_grid=LR_GRID,
        sigma0_grid=SIGMA0_GRID,
        val_seeds=VAL_SEEDS,
        default_sigma0=0.35,
        cached_configs=vstate.get("val_configs", {}),
        on_config_done=_on_cfg,
        logger=logger,
        tag=f"{b_tag}/smooth_N5",
    )
    vstate["val_configs"] = sel["configs"]
    vstate["best_lr"] = sel["best_lr"]
    vstate["best_sigma0"] = sel["best_sigma0"]
    vstate["best_obj"] = sel["best_obj"]
    atomic_write_json(val_json, vstate)

    if cache_pt.exists():
        ckpt_bundle = torch.load(cache_pt, map_location="cpu", weights_only=False)
    else:
        ckpt_bundle = {"models": {}, "meta": {}}

    best_lr = float(vstate["best_lr"])
    best_s0 = float(vstate["best_sigma0"])
    ckpt_bundle["val_configs"] = vstate["val_configs"]
    ckpt_bundle["best_lr"] = best_lr
    ckpt_bundle["best_sigma0"] = best_s0
    ckpt_bundle["best_obj"] = float(vstate["best_obj"])

    probe = make_model(target, best_s0, excitable_gate=False)
    ckpt_bundle["meta"] = {
        "budget_tag": b_tag,
        "budget_target": int(target),
        "params": int(count_params(probe)),
        "macs": float(model_macs(probe, T=int(ld["T"]), per_step_readout=True)),
        "epochs": int(epochs),
        "val_every": int(val_every),
        "l_buf": int(ld["l_buf"]),
        "T": int(ld["T"]),
    }
    del probe
    free_cuda()

    for seed in SEEDS_10:
        skey = int(seed)
        if skey in ckpt_bundle["models"]:
            continue
        model, best_val, val_traj = fit_one(
            target=target,
            excitable_gate=False,
            loader_kind="t1",
            lr=best_lr,
            sigma_0=best_s0,
            seed=skey,
            epochs=epochs,
            val_every=val_every,
            track_traj=True,
        )
        sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        ckpt_bundle["models"][skey] = {
            "state_dict": sd_cpu,
            "val": float(best_val),
            "val_traj": val_traj,
        }
        del model
        free_cuda()
        tmp_pt = cache_pt.with_suffix(".pt.tmp")
        torch.save(ckpt_bundle, tmp_pt)
        tmp_pt.replace(cache_pt)
        logger.log(f"[train {b_tag}/smooth_N5] seed={skey} val={best_val:.2f}")

    return ckpt_bundle


def eval_smooth_regime_resumable(
    b_tag: str,
    target: int,
    regime: str,
    smooth_bundle: Dict[str, Any],
    logger: MarathonLogger,
) -> Dict[str, Any]:
    ckpt_path = RESULTS / f"exp26_{b_tag}_{regime}.json"
    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            state = json.load(f)
    else:
        state = {
            "cond": f"{b_tag}/{regime}",
            "has_sigma": True,
            "meta": dict(smooth_bundle["meta"], regime=regime, sigma_inf_grid=SIGMA_INF_GRID, mc_draws=MC_DRAWS),
            "val_configs": smooth_bundle["val_configs"],
            "best_lr": smooth_bundle["best_lr"],
            "best_sigma0": smooth_bundle["best_sigma0"],
            "best_obj": smooth_bundle["best_obj"],
            "seeds": [],
            "completed": False,
        }

    if state.get("completed") and len(state.get("seeds", [])) >= len(SEEDS_10):
        logger.log(f"[skip] {b_tag}/{regime} ({ckpt_path.name})", to_stdout=True)
        return state

    ld = get_loaders("t1")
    xb_diag, _ = next(iter(ld["test"]))
    done_seeds = {int(r["seed"]) for r in state.get("seeds", [])}
    best_lr = float(smooth_bundle["best_lr"])
    best_s0 = float(smooth_bundle["best_sigma0"])
    t0 = time.time()

    for seed in SEEDS_10:
        skey = int(seed)
        if skey in done_seeds:
            continue
        entry = smooth_bundle["models"][skey]
        model = make_model(target=target, sigma_0=best_s0, excitable_gate=False)
        model.load_state_dict(entry["state_dict"])
        model.eval()

        rec: Dict[str, Any] = {
            "seed": skey,
            "lr": best_lr,
            "sigma_0": best_s0,
            "val": float(entry["val"]),
            "val_traj": entry["val_traj"],
            "curve": [],
        }

        if regime in ("SR1_Smooth_Intact", "SR3_Quantized_4Bit_Delay"):
            for si, s_inf in enumerate(SIGMA_INF_GRID):
                pt = eval_mc_point(
                    model=model,
                    loader=ld["test"],
                    lag_tensor=ld["test_lags"],
                    shift=int(ld["shift"]),
                    lags=ld["lags"],
                    regime=regime,
                    sigma_inf=s_inf,
                    sigma_idx=si,
                    seed=skey,
                )
                pt["sigma_inf"] = float(s_inf)
                rec["curve"].append(pt)
            if regime == "SR3_Quantized_4Bit_Delay":
                rec["sr3_diag"] = measure_sr3_diagnostics(model, xb_diag, SIGMA_INF_GRID, skey)
        elif regime == "SR4_Lesioned_30_50_ThermalDispersion":
            for si, s_inf in enumerate(SIGMA_INF_GRID):
                pt30 = eval_mc_point(
                    model=model,
                    loader=ld["test"],
                    lag_tensor=ld["test_lags"],
                    shift=int(ld["shift"]),
                    lags=ld["lags"],
                    regime=regime,
                    sigma_inf=s_inf,
                    sigma_idx=si,
                    seed=skey,
                    lesion_frac=0.30,
                )
                pt50 = eval_mc_point(
                    model=model,
                    loader=ld["test"],
                    lag_tensor=ld["test_lags"],
                    shift=int(ld["shift"]),
                    lags=ld["lags"],
                    regime=regime,
                    sigma_inf=s_inf,
                    sigma_idx=si,
                    seed=skey,
                    lesion_frac=0.50,
                )
                row = {"sigma_inf": float(s_inf)}
                for k, v in pt30.items():
                    row[f"{k}_30"] = float(v)
                for k, v in pt50.items():
                    row[f"{k}_50"] = float(v)
                rec["curve"].append(row)
            rec["sr4_diag"] = measure_sr4_diagnostics(model, xb_diag, skey, diag_sigma=0.25)
        else:
            raise ValueError(f"Unexpected smooth regime: {regime}")

        state["seeds"].append(rec)
        done_seeds.add(skey)
        atomic_write_json(ckpt_path, state)
        del model
        free_cuda()
        if regime == "SR4_Lesioned_30_50_ThermalDispersion":
            logger.log(
                f"[eval {b_tag}/{regime}] seed={skey} "
                f"L30(0)={rec['curve'][0]['overall_30']:.2f} L50(0)={rec['curve'][0]['overall_50']:.2f}"
            )
        else:
            logger.log(
                f"[eval {b_tag}/{regime}] seed={skey} "
                f"s0={rec['curve'][0]['overall']:.2f} best={max(p['overall'] for p in rec['curve']):.2f}"
            )

    state["completed"] = True
    state["elapsed_sec"] = round(time.time() - t0, 2)
    atomic_write_json(ckpt_path, state)
    logger.log(f"[done] {b_tag}/{regime}", to_stdout=True)
    return state


def run_sr2_resumable(
    b_tag: str,
    target: int,
    logger: MarathonLogger,
    epochs: int = DEFAULT_EPOCHS,
    val_every: int = DEFAULT_VAL_EVERY,
) -> Dict[str, Any]:
    ld = get_loaders("weak")
    ckpt_path = RESULTS / f"exp26_{b_tag}_SR2_Subthreshold_Excitable.json"
    probe = make_model(target, 0.35, excitable_gate=True)
    meta = {
        "budget_tag": b_tag,
        "budget_target": int(target),
        "regime": "SR2_Subthreshold_Excitable",
        "params": int(count_params(probe)),
        "macs": float(model_macs(probe, T=int(ld["T"]), per_step_readout=True)),
        "epochs": int(epochs),
        "val_every": int(val_every),
        "l_buf": int(ld["l_buf"]),
        "T": int(ld["T"]),
        "sym_scale": float(ld["sym_scale"]),
        "sigma_inf_grid": SIGMA_INF_GRID,
        "mc_draws": MC_DRAWS,
    }
    del probe
    free_cuda()

    xb_diag, _ = next(iter(ld["test_weak"]))

    def _test_fn(lr: float, s0: float, seed: int) -> Dict[str, Any]:
        model, best_val, val_traj = fit_one(
            target=target,
            excitable_gate=True,
            loader_kind="weak",
            lr=lr,
            sigma_0=s0,
            seed=seed,
            epochs=epochs,
            val_every=val_every,
            track_traj=True,
        )
        ref_normal = eval_mc_point(
            model=model,
            loader=ld["test_normal"],
            lag_tensor=ld["test_lags"],
            shift=int(ld["shift"]),
            lags=ld["lags"],
            regime="SR2_Subthreshold_Excitable",
            sigma_inf=0.0,
            sigma_idx=0,
            seed=seed,
        )
        curve = []
        for si, s_inf in enumerate(SIGMA_INF_GRID):
            pt = eval_mc_point(
                model=model,
                loader=ld["test_weak"],
                lag_tensor=ld["weak_lags"],
                shift=int(ld["shift"]),
                lags=ld["lags"],
                regime="SR2_Subthreshold_Excitable",
                sigma_inf=s_inf,
                sigma_idx=si,
                seed=seed,
            )
            pt["sigma_inf"] = float(s_inf)
            curve.append(pt)
        diag = measure_sr2_diagnostics(model, xb_diag, SIGMA_INF_GRID, seed)
        del model
        free_cuda()
        return {
            "val": float(best_val),
            "val_traj": val_traj,
            "test_normal_s0": ref_normal,
            "curve": curve,
            "sr2_diag": diag,
            "weak_s0": float(curve[0]["overall"]),
        }

    return run_condition_resumable(
        ckpt_path=ckpt_path,
        val_fn=lambda lr, s0, vs: fit_one(target, True, "weak", lr, s0, vs, epochs, val_every, False)[1],
        test_fn=_test_fn,
        has_sigma=True,
        cond_name=f"{b_tag}/SR2_Subthreshold_Excitable",
        meta=meta,
        val_seeds=VAL_SEEDS,
        test_seeds=SEEDS_10,
        lr_grid=LR_GRID,
        sigma0_grid=SIGMA0_GRID,
        default_sigma0=0.35,
        logger=logger,
        summary_metric="weak_s0",
    )


def run_smoke(logger: MarathonLogger) -> None:
    logger.log("EXP26 SMOKE TEST START (8K & 24K, 2 epochs, all 4 SR regimes)", to_stdout=True)
    ld1 = get_loaders("t1")
    ldw = get_loaders("weak")
    xb1, _ = next(iter(ld1["test"]))
    xbw, _ = next(iter(ldw["test_weak"]))

    for b_tag, target in BUDGETS:
        for exc in (False, True):
            m_probe = make_model(target, 0.35, excitable_gate=exc)
            np_cnt = count_params(m_probe)
            assert abs(np_cnt - target) / float(target) <= 0.01, f"Budget error {b_tag} exc={exc}: {np_cnt}"
            del m_probe
        free_cuda()

        m_sm, v_sm, _ = fit_one(target, False, "t1", lr=1e-2, sigma_0=0.35, seed=137, epochs=2, val_every=2)
        m_ex, v_ex, _ = fit_one(target, True, "weak", lr=1e-2, sigma_0=0.35, seed=137, epochs=2, val_every=2)
        assert math.isfinite(v_sm) and math.isfinite(v_ex)

        for reg in ("SR1_Smooth_Intact", "SR3_Quantized_4Bit_Delay"):
            p0 = eval_mc_point(m_sm, ld1["test"], ld1["test_lags"], int(ld1["shift"]), ld1["lags"], reg, 0.0, 0, 137, mc_draws=2)
            p1 = eval_mc_point(m_sm, ld1["test"], ld1["test_lags"], int(ld1["shift"]), ld1["lags"], reg, 0.05, 3, 137, mc_draws=2)
            assert math.isfinite(p0["overall"]) and math.isfinite(p1["overall"])
            logger.log(f"  [smoke {b_tag}] {reg}: s0={p0['overall']:.2f} s0.05={p1['overall']:.2f}", to_stdout=True)

        p_sr2 = eval_mc_point(m_ex, ldw["test_weak"], ldw["weak_lags"], int(ldw["shift"]), ldw["lags"], "SR2_Subthreshold_Excitable", 0.05, 3, 137, mc_draws=2)
        assert math.isfinite(p_sr2["overall"])
        d_sr2 = measure_sr2_diagnostics(m_ex, xbw, [0.0, 0.05, 0.25], 137, mc_draws=2)
        d_sr3 = measure_sr3_diagnostics(m_sm, xb1, [0.0, 0.05, 0.25], 137, mc_draws=2)
        d_sr4 = measure_sr4_diagnostics(m_sm, xb1, 137, diag_sigma=0.25)
        assert all(math.isfinite(r["u_far_mean"]) for r in d_sr2)
        assert all(math.isfinite(r["quant_delta_mae_mc"]) for r in d_sr3)
        assert math.isfinite(d_sr4["L30"]["pearson_r_onset"]) and math.isfinite(d_sr4["L50"]["pearson_r_onset"])
        logger.log(
            f"  [smoke {b_tag}] SR2_weak={p_sr2['overall']:.2f} g_exc={d_sr2[1]['g_exc_mean']:.3f} "
            f"SR3_mc_mae={d_sr3[1]['quant_delta_mae_mc']:.3f} SR4_r30={d_sr4['L30']['pearson_r_onset']:.3f}",
            to_stdout=True,
        )
        del m_sm, m_ex
        free_cuda()
    logger.log("EXP26 SMOKE TEST PASS", to_stdout=True)


def run_all(logger: MarathonLogger) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    logger.log("=== Exp 26 START (8K & 24K x 4 SR regimes, 60 epochs, 3 val + 10 test seeds) ===", to_stdout=True)
    for b_tag, target in BUDGETS:
        smooth_bundle = ensure_smooth_models(b_tag, target, logger)
        for reg in ("SR1_Smooth_Intact", "SR3_Quantized_4Bit_Delay", "SR4_Lesioned_30_50_ThermalDispersion"):
            eval_smooth_regime_resumable(b_tag, target, reg, smooth_bundle, logger)
        del smooth_bundle
        free_cuda()
        run_sr2_resumable(b_tag, target, logger)
        free_cuda()
    logger.log("=== Exp 26 RUN COMPLETE ===", to_stdout=True)


def _analyze_series(
    seeds_sorted: List[Dict[str, Any]],
    metric_key: str,
) -> Dict[str, Any]:
    """
    Computes per-sigma_inf 10-seed summary, peak sigma* > 0, and 8-comparison Holm-Bonferroni
    paired statistical tests (paired t, Wilcoxon, Cohen's d_z, TOST +/- 1.0 pt) vs sigma_inf = 0.0.
    """
    n_sig = len(SIGMA_INF_GRID)
    per_seed_mat = np.array(
        [[float(r["curve"][si][metric_key]) for si in range(n_sig)] for r in seeds_sorted],
        dtype=np.float64,
    )
    desc_by_sigma = [describe_10seed(per_seed_mat[:, si]) for si in range(n_sig)]
    means = [d["mean"] for d in desc_by_sigma]

    base_vec = per_seed_mat[:, 0]
    tests_vs_zero: Dict[str, Dict[str, Any]] = {}
    for si in range(1, n_sig):
        s_val = SIGMA_INF_GRID[si]
        s_key = f"{s_val:.2f}"
        res = paired_test_v5(per_seed_mat[:, si], base_vec, tost_margin=1.0)
        res["sigma_inf"] = float(s_val)
        tests_vs_zero[s_key] = res
    add_holm(tests_vs_zero, key="p_t", out_key="p_holm")

    best_nz_idx = int(1 + np.argmax(means[1:]))
    best_all_idx = int(np.argmax(means))
    sigma_star_nz = float(SIGMA_INF_GRID[best_nz_idx])
    sigma_star_all = float(SIGMA_INF_GRID[best_all_idx])
    peak_key = f"{sigma_star_nz:.2f}"
    peak_test = tests_vs_zero[peak_key]

    has_sig_sr = bool(peak_test["mean_diff"] > 0.0 and peak_test["p_holm"] < 0.05)
    any_sig_gain = any(
        (v["mean_diff"] > 0.0 and v["p_holm"] < 0.05) for v in tests_vs_zero.values()
    )
    if has_sig_sr and means[-1] < means[best_nz_idx]:
        regime_class = "inverted_u_sr"
    elif any_sig_gain:
        regime_class = "stochastic_gain"
    elif all(means[si] <= means[0] + 1e-9 for si in range(1, n_sig)):
        regime_class = "monotonic_degradation"
    else:
        regime_class = "non_significant_null"

    return {
        "metric": metric_key,
        "sigma_grid": SIGMA_INF_GRID,
        "per_seed_matrix": per_seed_mat.tolist(),
        "desc_by_sigma": desc_by_sigma,
        "means": means,
        "sds": [d["sd"] for d in desc_by_sigma],
        "sigma_star_nonzero": sigma_star_nz,
        "sigma_star_all": sigma_star_all,
        "peak_test": peak_test,
        "tests_vs_zero": tests_vs_zero,
        "has_significant_sr": has_sig_sr,
        "regime_class": regime_class,
    }


def aggregate(logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    out_budgets: Dict[str, Any] = {}
    for b_tag, target in BUDGETS:
        reg_out: Dict[str, Any] = {}
        for reg in REGIMES:
            p = RESULTS / f"exp26_{b_tag}_{reg}.json"
            if not p.exists():
                raise FileNotFoundError(f"Missing checkpoint: {p}")
            with open(p, "r", encoding="utf-8") as f:
                st = json.load(f)
            seeds_sorted = sorted(st["seeds"], key=lambda r: int(r["seed"]))
            hparams = {
                "best_lr": float(st["best_lr"]),
                "best_sigma0": float(st["best_sigma0"]),
                "best_obj": float(st["best_obj"]),
                "params": int(st["meta"]["params"]),
                "macs": float(st["meta"]["macs"]),
            }

            if reg == "SR4_Lesioned_30_50_ThermalDispersion":
                series = {
                    "overall_30": _analyze_series(seeds_sorted, "overall_30"),
                    "overall_50": _analyze_series(seeds_sorted, "overall_50"),
                    "post_lesion_30": _analyze_series(seeds_sorted, "post_lesion_30"),
                    "post_lesion_50": _analyze_series(seeds_sorted, "post_lesion_50"),
                    "lag9_30": _analyze_series(seeds_sorted, "lag9_30"),
                    "lag9_50": _analyze_series(seeds_sorted, "lag9_50"),
                }
                # Aggregate SR4 diagnostic profiles across 10 seeds
                diag_agg: Dict[str, Any] = {}
                for ltag in ("L30", "L50"):
                    all_def = np.concatenate([np.asarray(r["sr4_diag"][ltag]["deficits_onset"]) for r in seeds_sorted])
                    all_dsp = np.concatenate([np.asarray(r["sr4_diag"][ltag]["disps_onset"]) for r in seeds_sorted])
                    step_dsp_mat = np.array([r["sr4_diag"][ltag]["step_disp"] for r in seeds_sorted], dtype=np.float64)
                    step_def_mat = np.array([r["sr4_diag"][ltag]["step_deficit"] for r in seeds_sorted], dtype=np.float64)
                    r_vals = [float(r["sr4_diag"][ltag]["pearson_r_onset"]) for r in seeds_sorted]
                    diag_agg[ltag] = {
                        "deficits_onset": all_def.tolist(),
                        "disps_onset": all_dsp.tolist(),
                        "post_steps": seeds_sorted[0]["sr4_diag"][ltag]["post_steps"],
                        "step_disp_mean": step_dsp_mat.mean(axis=0).tolist(),
                        "step_disp_sd": step_dsp_mat.std(axis=0, ddof=1).tolist(),
                        "step_deficit_mean": step_def_mat.mean(axis=0).tolist(),
                        "pearson_r_mean": float(np.mean(r_vals)),
                        "pearson_r_sd": float(np.std(r_vals, ddof=1)),
                    }
                extra = {"sr4_diag": diag_agg}
            else:
                series = {
                    "overall": _analyze_series(seeds_sorted, "overall"),
                    "post": _analyze_series(seeds_sorted, "post"),
                    "lag9": _analyze_series(seeds_sorted, "lag9"),
                }
                extra = {}
                if reg == "SR2_Subthreshold_Excitable":
                    u_mat = np.array([[d["u_far_mean"] for d in r["sr2_diag"]] for r in seeds_sorted], dtype=np.float64)
                    g_mat = np.array([[d["g_exc_mean"] for d in r["sr2_diag"]] for r in seeds_sorted], dtype=np.float64)
                    c_mat = np.array([[d["pct_above_theta"] for d in r["sr2_diag"]] for r in seeds_sorted], dtype=np.float64)
                    extra["sr2_diag"] = {
                        "sigma_grid": SIGMA_INF_GRID,
                        "u_far_mean": u_mat.mean(axis=0).tolist(),
                        "g_exc_mean": g_mat.mean(axis=0).tolist(),
                        "g_exc_sd": g_mat.std(axis=0, ddof=1).tolist(),
                        "pct_above_theta_mean": c_mat.mean(axis=0).tolist(),
                        "pct_above_theta_sd": c_mat.std(axis=0, ddof=1).tolist(),
                    }
                elif reg == "SR3_Quantized_4Bit_Delay":
                    raw_mat = np.array([[d["quant_delta_mae_raw"] for d in r["sr3_diag"]] for r in seeds_sorted], dtype=np.float64)
                    mc_mat = np.array([[d["quant_delta_mae_mc"] for d in r["sr3_diag"]] for r in seeds_sorted], dtype=np.float64)
                    pmc_mat = np.array([[d["quant_p_mae_mc"] for d in r["sr3_diag"]] for r in seeds_sorted], dtype=np.float64)
                    extra["sr3_diag"] = {
                        "sigma_grid": SIGMA_INF_GRID,
                        "delta_mae_raw_mean": raw_mat.mean(axis=0).tolist(),
                        "delta_mae_mc_mean": mc_mat.mean(axis=0).tolist(),
                        "delta_mae_mc_sd": mc_mat.std(axis=0, ddof=1).tolist(),
                        "p_mae_mc_mean": pmc_mat.mean(axis=0).tolist(),
                    }

            reg_out[reg] = {
                "hparams": hparams,
                "series": series,
                **extra,
            }
        out_budgets[b_tag] = reg_out

    summary = {
        "experiment": "exp26_stochastic_resonance",
        "budgets": [b for b, _ in BUDGETS],
        "regimes": REGIMES,
        "sigma_inf_grid": SIGMA_INF_GRID,
        "mc_draws": MC_DRAWS,
        "epochs": DEFAULT_EPOCHS,
        "val_seeds": VAL_SEEDS,
        "test_seeds": SEEDS_10,
        "results": out_budgets,
    }
    atomic_write_json(RESULTS / "exp26_stochastic_resonance.json", summary)
    if logger is not None:
        logger.log("Saved results/exp26_stochastic_resonance.json", to_stdout=True)
    return summary


def _sig_stars(p: float, mean_diff: float) -> str:
    if mean_diff <= 0.0:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def plot_results(summary: Dict[str, Any]) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
    })

    fig = plt.figure(figsize=(19.5, 11.4))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.33)
    res = summary["results"]
    x_idx = np.arange(len(SIGMA_INF_GRID), dtype=float)
    x_lbls = ["0", ".01", ".02", ".05", ".10", ".15", ".25", ".40", ".70"]
    n_seeds = float(len(SEEDS_10))

    def _plot_curve(ax, ser: Dict[str, Any], color: str, ls: str, marker: str, label: str):
        mn = np.array(ser["means"], dtype=float)
        se = np.array(ser["sds"], dtype=float) / math.sqrt(n_seeds)
        ax.plot(x_idx, mn, linestyle=ls, marker=marker, ms=4.5, lw=1.9, color=color, label=label, zorder=3)
        ax.fill_between(x_idx, mn - se, mn + se, color=color, alpha=0.13, zorder=2)
        if ser["has_significant_sr"]:
            pk = ser["sigma_star_nonzero"]
            pi = SIGMA_INF_GRID.index(pk)
            ax.scatter([x_idx[pi]], [mn[pi]], s=95, marker="*", color=color, edgecolor="k", lw=0.6, zorder=5)

    # (a) SR1_Smooth_Intact vs SR2_Subthreshold_Excitable (8K & 24K)
    ax = fig.add_subplot(gs[0, 0])
    _plot_curve(ax, res["8K"]["SR1_Smooth_Intact"]["series"]["overall"], "#2980B9", "-", "o", "SR1 Intact (8K)")
    _plot_curve(ax, res["24K"]["SR1_Smooth_Intact"]["series"]["overall"], "#1B4F72", "--", "s", "SR1 Intact (24K)")
    _plot_curve(ax, res["8K"]["SR2_Subthreshold_Excitable"]["series"]["overall"], "#E67E22", "-", "^", "SR2 Excitable Weak (8K)")
    _plot_curve(ax, res["24K"]["SR2_Subthreshold_Excitable"]["series"]["overall"], "#A04000", "--", "D", "SR2 Excitable Weak (24K)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_lbls)
    ax.set_xlabel("Inference Noise sigma_inf")
    ax.set_ylabel("Overall Test Accuracy (%)")
    ax.set_title("(a) SR1 Intact vs SR2 Subthreshold Excitable", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.95)
    ax.grid(ls="--", alpha=0.35)

    # (b) SR3_Quantized_4Bit_Delay dithering resonance (8K & 24K)
    ax = fig.add_subplot(gs[0, 1])
    _plot_curve(ax, res["8K"]["SR3_Quantized_4Bit_Delay"]["series"]["overall"], "#16A085", "-", "o", "SR3 4-Bit Quant (8K)")
    _plot_curve(ax, res["24K"]["SR3_Quantized_4Bit_Delay"]["series"]["overall"], "#0E6251", "--", "s", "SR3 4-Bit Quant (24K)")
    ref8 = res["8K"]["SR1_Smooth_Intact"]["series"]["overall"]["means"][0]
    ref24 = res["24K"]["SR1_Smooth_Intact"]["series"]["overall"]["means"][0]
    ax.axhline(ref8, color="#2980B9", ls=":", lw=1.1, alpha=0.8, label=f"SR1 8K intact ({ref8:.1f}%)")
    ax.axhline(ref24, color="#1B4F72", ls="-.", lw=1.1, alpha=0.8, label=f"SR1 24K intact ({ref24:.1f}%)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_lbls)
    ax.set_xlabel("Dithering Noise sigma_inf")
    ax.set_ylabel("Overall Test Accuracy (%)")
    ax.set_title("(b) SR3 4-Bit Quantized Delay Dithering (* p_holm<0.05)", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.95)
    ax.grid(ls="--", alpha=0.35)

    # (c) SR4_Lesioned 30% & 50% thermal dispersion curves (8K & 24K)
    ax = fig.add_subplot(gs[0, 2])
    _plot_curve(ax, res["8K"]["SR4_Lesioned_30_50_ThermalDispersion"]["series"]["overall_30"], "#8E44AD", "-", "o", "SR4 30% Lesion (8K)")
    _plot_curve(ax, res["24K"]["SR4_Lesioned_30_50_ThermalDispersion"]["series"]["overall_30"], "#4A235A", "--", "s", "SR4 30% Lesion (24K)")
    _plot_curve(ax, res["8K"]["SR4_Lesioned_30_50_ThermalDispersion"]["series"]["overall_50"], "#C0392B", "-", "^", "SR4 50% Lesion (8K)")
    _plot_curve(ax, res["24K"]["SR4_Lesioned_30_50_ThermalDispersion"]["series"]["overall_50"], "#78281F", "--", "D", "SR4 50% Lesion (24K)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_lbls)
    ax.set_xlabel("Thermal Dispersion sigma_inf")
    ax.set_ylabel("Overall Test Accuracy (%)")
    ax.set_title("(c) SR4 Lesioned (30% & 50%) Thermal Dispersion", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.95)
    ax.grid(ls="--", alpha=0.35)

    # (d) Paired resonance gain Acc(sigma*) - Acc(0) with 95% CIs & Holm stars
    ax = fig.add_subplot(gs[1, 0])
    forest_items = [
        ("SR1 Intact", "SR1_Smooth_Intact", "overall"),
        ("SR2 Excitable", "SR2_Subthreshold_Excitable", "overall"),
        ("SR3 Quant 4-bit", "SR3_Quantized_4Bit_Delay", "overall"),
        ("SR4 Lesion 30%", "SR4_Lesioned_30_50_ThermalDispersion", "overall_30"),
        ("SR4 Lesion 50%", "SR4_Lesioned_30_50_ThermalDispersion", "overall_50"),
    ]
    ys = (np.arange(len(forest_items))[::-1] * 1.25).astype(float)
    texts = []
    for b_idx, (b_tag, col, yoff) in enumerate([("8K", "#2980B9", +0.22), ("24K", "#C0392B", -0.22)]):
        for ri, (_, reg, mkey) in enumerate(forest_items):
            pk = res[b_tag][reg]["series"][mkey]["peak_test"]
            diff = float(pk["mean_diff"])
            lo, hi = pk["ci95"] if pk["ci95"] else (diff, diff)
            yy = ys[ri] + yoff
            ax.errorbar(
                diff, yy,
                xerr=[[max(0.0, diff - lo)], [max(0.0, hi - diff)]],
                fmt="o" if b_tag == "8K" else "s",
                ms=5, lw=1.5, capsize=2.8, color=col,
                label=f"{b_tag} budget" if ri == 0 else None,
                zorder=3,
            )
            star = _sig_stars(pk["p_holm"], diff)
            s_pk = res[b_tag][reg]["series"][mkey]["sigma_star_nonzero"]
            texts.append(
                ax.text(
                    diff, yy + 0.04,
                    f"{diff:+.2f}{star} (@{s_pk:.2f})",
                    fontsize=7.0, color=col, ha="center", va="bottom",
                    fontweight="bold" if star else "normal",
                    bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.80),
                    zorder=5,
                )
            )
    ax.axvline(0.0, color="k", lw=0.9)
    ax.set_yticks(ys)
    ax.set_yticklabels([lb for lb, _, _ in forest_items], fontweight="bold", fontsize=8.8)
    ax.set_ylim(-0.7, ys[0] + 0.7)
    ax.set_xlabel("Paired Gain Acc(sigma*) - Acc(0) (pt, 95% CI)")
    ax.set_title("(d) Peak Resonance Gain (* p_holm<0.05, ** <0.01, *** <0.001)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.95)
    ax.grid(axis="x", ls="--", alpha=0.35)
    adjust_text(texts, ax=ax, only_move={"texts": "x"}, expand=(1.05, 1.0), force_text=(0.25, 0.0))

    # (e) Local receptor-density deficit vs post-lesion 3D dispersion displacement profile
    ax = fig.add_subplot(gs[1, 1])
    diag8 = res["8K"]["SR4_Lesioned_30_50_ThermalDispersion"]["sr4_diag"]
    diag24 = res["24K"]["SR4_Lesioned_30_50_ThermalDispersion"]["sr4_diag"]
    for label, d_obj, col, mk in [
        (f"8K L30 (r={diag8['L30']['pearson_r_mean']:.2f})", diag8["L30"], "#8E44AD", "o"),
        (f"8K L50 (r={diag8['L50']['pearson_r_mean']:.2f})", diag8["L50"], "#C0392B", "^"),
        (f"24K L30 (r={diag24['L30']['pearson_r_mean']:.2f})", diag24["L30"], "#2980B9", "s"),
        (f"24K L50 (r={diag24['L50']['pearson_r_mean']:.2f})", diag24["L50"], "#16A085", "D"),
    ]:
        xs_d = np.asarray(d_obj["deficits_onset"], dtype=float)
        ys_d = np.asarray(d_obj["disps_onset"], dtype=float)
        ax.scatter(xs_d, ys_d, s=16, color=col, marker=mk, alpha=0.38, zorder=2)
        bins = np.linspace(max(0.0, float(xs_d.min())), float(xs_d.max()) + 1e-6, 7)
        bx, by = [], []
        for bi in range(len(bins) - 1):
            mask = (xs_d >= bins[bi]) & (xs_d < bins[bi + 1])
            if mask.any():
                bx.append(float(xs_d[mask].mean()))
                by.append(float(ys_d[mask].mean()))
        ax.plot(bx, by, "-o", ms=4.5, lw=1.8, color=col, label=label, zorder=4)

    ax.set_xlabel("Local Receptor-Density Deficit (1 - sum A_pre * alive)")
    ax.set_ylabel("3D Dispersion Displacement ||dp||_2 (sigma=0.25)")
    ax.set_title("(e) SR4 Density Deficit vs 3D Dispersion Profile", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.95)
    ax.grid(ls="--", alpha=0.35)

    # (f) Threshold crossing (SR2) & quantization dithering MAE (SR3) across sigma_inf
    ax = fig.add_subplot(gs[1, 2])
    sr2_8 = res["8K"]["SR2_Subthreshold_Excitable"]["sr2_diag"]
    sr2_24 = res["24K"]["SR2_Subthreshold_Excitable"]["sr2_diag"]
    sr3_8 = res["8K"]["SR3_Quantized_4Bit_Delay"]["sr3_diag"]
    sr3_24 = res["24K"]["SR3_Quantized_4Bit_Delay"]["sr3_diag"]

    l1, = ax.plot(x_idx, sr2_8["pct_above_theta_mean"], "-^", ms=4.5, lw=1.8, color="#E67E22", label="SR2 Crossings > theta_c (8K, %)")
    l2, = ax.plot(x_idx, sr2_24["pct_above_theta_mean"], "--D", ms=4.2, lw=1.8, color="#A04000", label="SR2 Crossings > theta_c (24K, %)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_lbls)
    ax.set_xlabel("Inference Noise sigma_inf")
    ax.set_ylabel("SR2 Above-Threshold Rate (%)", color="#A04000")
    ax.tick_params(axis="y", labelcolor="#A04000")
    ax.grid(ls="--", alpha=0.35)

    ax2 = ax.twinx()
    l3, = ax2.plot(x_idx, sr3_8["delta_mae_mc_mean"], "-o", ms=4.5, lw=1.8, color="#16A085", label="SR3 MC Delay Error (8K)")
    l4, = ax2.plot(x_idx, sr3_24["delta_mae_mc_mean"], "--s", ms=4.2, lw=1.8, color="#0E6251", label="SR3 MC Delay Error (24K)")
    ax2.set_ylabel("SR3 MC-Averaged Delay Quant MAE", color="#0E6251")
    ax2.tick_params(axis="y", labelcolor="#0E6251")

    ax.set_title("(f) SR2 Threshold Crossing & SR3 Dither Error", fontweight="bold")
    lines = [l1, l2, l3, l4]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7.4, framealpha=0.95)

    fig.suptitle(
        "Exp 26 (TNN-V): Inference-Time Stochastic Resonance Across Smooth, Excitable, 4-Bit Quantized, and Lesioned Regimes (8K & 24K, 10 Seeds)",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )
    out_png = FIGS / "exp26_tnn_v5_stochastic_resonance.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def print_summary(summary: Dict[str, Any]) -> None:
    res = summary["results"]
    for b_tag in summary["budgets"]:
        print(f"\n=== Budget {b_tag} ===")
        for reg in REGIMES:
            robj = res[b_tag][reg]
            hp = robj["hparams"]
            print(f"  [{reg}] params={hp['params']} lr*={hp['best_lr']:.0e} s0*={hp['best_sigma0']:.2f}")
            for skey, ser in robj["series"].items():
                pk = ser["peak_test"]
                print(
                    f"    {skey:15s}: acc(0)={ser['means'][0]:.2f}+/-{ser['sds'][0]:.2f} "
                    f"sigma*={ser['sigma_star_nonzero']:.2f} acc(sigma*)={pk['mean_a']:.2f}+/-{pk['sd_a']:.2f} "
                    f"diff={pk['mean_diff']:+.2f} p_t={pk['p_t']:.4f} p_holm={pk['p_holm']:.4f} "
                    f"p_w={pk['p_wilcoxon']:.4f} dz={pk['cohen_dz']:+.2f} p_tost={pk['p_tost']:.4f} "
                    f"class={ser['regime_class']}"
                )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run 2-epoch smoke verification only")
    ap.add_argument("--run", action="store_true", help="Run full resumable 10-seed experiment")
    ap.add_argument("--plot", action="store_true", help="Aggregate JSONs and generate 2x3 figure")
    args = ap.parse_args()

    if not (args.smoke or args.run or args.plot):
        args.run = True
        args.plot = True

    logger = MarathonLogger(LOG_PATH)
    if args.smoke:
        run_smoke(logger)
        return
    if args.run:
        run_all(logger)
    if args.plot:
        summary = aggregate(logger)
        plot_results(summary)
        print_summary(summary)


if __name__ == "__main__":
    main()
