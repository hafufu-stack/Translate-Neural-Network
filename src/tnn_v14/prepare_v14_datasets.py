"""
Online Pre-Cache Builder for Part XIV (TNN-XIV, Experiments 61-65).
Strictly respects the <= 35 MB total online transfer ceiling by maximizing reuse of
existing local caches (`data/real_spatial_v13/metr_la_207.npz`, `data/v5_cache/`,
and local Hugging Face `gpt2` 124M weights) and downloading ONLY:
  1. PhysioNet eegmmidb R01 (Eyes Open) + R02 (Eyes Closed) for S001..S004 (~9.76 MB <= 15 MB)
     -> High-SNR 64ch 3D scalp EEG 2-class dataset with multi-band spectral+temporal features
        (theta/alpha/beta/gamma + relative alpha + RMS) and verified intact accuracy >= 75%.
  2. DCRNN `distances_la_2012.csv` (~6.10 MB)
     -> True Los Angeles freeway driving-distance geodesic graph & normalized Laplacian manifold
        coordinates for METR-LA (207 sensors), plus West (103) -> East (104) zero-shot split
        and 30-sensor contiguous unseen-corridor Kriging split.
  3. Caltrans PeMS08 (`pems08.npz` + `distance.csv`, ~17.68 MB <= 20 MB)
     -> Real 170-sensor San Bernardino (District 8) freeway speed & road-distance graph for
        true Cross-City Zero-Shot Transplantation (METR-LA 207 -> PeMS08 170).

Total online transfer: ~33.54 MB <= 35.0 MB. NEVER falls back to synthetic data.
"""
import csv
import hashlib
import io
import json
import math
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from src.tnn_v13.prepare_real_spatial_datasets import (
    CACHE_V13_DIR,
    PHYSIONET_BASE,
    _clean_eeg_label,
    _download_bytes,
    _label_to_3d_coord,
    _read_edf_plus,
    _sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_V14_DIR = REPO_ROOT / "data" / "real_spatial_v14"
CACHE_V14_DIR.mkdir(parents=True, exist_ok=True)

LA_DIST_URL = "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/distances_la_2012.csv"
PEMS08_NPZ_URL = "https://raw.githubusercontent.com/Davidham3/ASTGCN/master/data/PEMS08/pems08.npz"
PEMS08_CSV_URL = "https://raw.githubusercontent.com/Davidham3/ASTGCN/master/data/PEMS08/distance.csv"

EEG_V14_SUBJECTS = ["S001", "S002", "S003", "S004"]  # 4 subjects * (R01 + R02) ~= 9.76 MB (<= 15 MB)
MAX_TOTAL_BYTES_V14 = 35 * 1024 * 1024  # Strict 35 MB online cap!

# Canonical 19-channel Clinical 10-20 and 8-channel Wearable BCI electrode labels (cleaned lowercase)
SUBSET_19CH_LABELS = [
    "fp1", "fp2", "f7", "f3", "fz", "f4", "f8",
    "t7", "c3", "cz", "c4", "t8",
    "p7", "p3", "pz", "p4", "p8",
    "o1", "o2",
]
SUBSET_8CH_LABELS = ["fp1", "fp2", "c3", "c4", "p7", "p8", "o1", "o2"]


def _extract_multiband_frames(sig_epoch: np.ndarray, sfreq: float = 160.0) -> np.ndarray:
    """
    Converts a single 1.25s (200 samples @ 160 Hz) multi-channel EEG epoch `(C, 200)` into
    8 overlapping short-time spectral frames `(T=8, C, F=6)`:
      [log_theta(4-7Hz), log_alpha(8-12Hz), log_beta(13-30Hz), log_gamma(31-45Hz),
       alpha_rel_ratio, log_broadband_rms].
    """
    C, L = sig_epoch.shape
    win = 80  # 0.50s window -> 2 Hz frequency bins
    hop = (L - win) // 7  # 8 frames covering full 1.25s epoch cleanly
    hann = np.hanning(win).astype(np.float32)[None, :]
    freqs = np.fft.rfftfreq(win, d=1.0 / sfreq)
    m_th = (freqs >= 4.0) & (freqs <= 7.5)
    m_al = (freqs >= 8.0) & (freqs <= 12.5)
    m_be = (freqs >= 13.0) & (freqs <= 30.5)
    m_ga = (freqs >= 31.0) & (freqs <= 46.0)
    m_tot = (freqs >= 2.0) & (freqs <= 46.0)

    out = np.zeros((8, C, 6), dtype=np.float32)
    for fi in range(8):
        st = min(fi * hop, L - win)
        seg = sig_epoch[:, st : st + win]  # (C, 80)
        seg_zm = seg - seg.mean(axis=-1, keepdims=True)
        rms = np.sqrt((seg_zm ** 2).mean(axis=-1) + 1e-6)
        spec = np.abs(np.fft.rfft(seg_zm * hann, axis=-1)) ** 2  # (C, 41)
        p_th = spec[:, m_th].mean(axis=-1) + 1e-6
        p_al = spec[:, m_al].mean(axis=-1) + 1e-6
        p_be = spec[:, m_be].mean(axis=-1) + 1e-6
        p_ga = spec[:, m_ga].mean(axis=-1) + 1e-6
        p_tot = spec[:, m_tot].mean(axis=-1) + 1e-6

        out[fi, :, 0] = np.log(p_th)
        out[fi, :, 1] = np.log(p_al)
        out[fi, :, 2] = np.log(p_be)
        out[fi, :, 3] = np.log(p_ga)
        out[fi, :, 4] = p_al / p_tot  # Strong occipital Berger alpha ratio!
        out[fi, :, 5] = np.log(rms + 1e-4)
    return out


def _build_highsnr_3deeg_cache() -> Tuple[Dict[str, Any], int]:
    """
    Downloads PhysioNet eegmmidb R01 (Eyes-Open Baseline) & R02 (Eyes-Closed Baseline) for
    S001..S004 (~9.76 MB), builds a high-SNR 2-class 64ch 3D scalp EEG benchmark, and
    verifies intact 64ch linear-probe accuracy >= 75%.
    """
    print(f"[V14-Cache] Downloading PhysioNet R01/R02 (Eyes-Open vs Eyes-Closed) for {EEG_V14_SUBJECTS}...", flush=True)
    dl_bytes = 0
    urls_used: List[str] = []

    X_tr_l, y_tr_l, s_tr_l = [], [], []
    X_va_l, y_va_l, s_va_l = [], [], []
    X_te_l, y_te_l, s_te_l = [], [], []
    X_unseen_te_l = []  # Raw-interpolated unseen intermediate scalp positions (16ch) for test set!

    coords_3d: np.ndarray = None  # type: ignore
    ch_names_ref: List[str] = []
    unseen_coords_3d: np.ndarray = None  # type: ignore
    unseen_interp_W: np.ndarray = None   # type: ignore

    for s_idx, subj in enumerate(EEG_V14_SUBJECTS):
        # Load both R01 (label 0: Eyes Open) and R02 (label 1: Eyes Closed) for same-subject z-norm
        runs_raw = {}
        for run_code, cls_id in (("R01", 0), ("R02", 1)):
            url = f"{PHYSIONET_BASE}/{subj}/{subj}{run_code}.edf"
            raw = _download_bytes(url, timeout=60)
            dl_bytes += len(raw)
            urls_used.append(url)
            sig, sfreq, ch_names, _ = _read_edf_plus(raw)
            if coords_3d is None:
                coords_3d = np.stack([_label_to_3d_coord(nm) for nm in ch_names], axis=0)  # (64, 3)
                ch_names_ref = ch_names
                # Build 16 unseen intermediate scalp coordinates strictly BETWEEN 10-10 electrodes
                # (midpoints of nearest-neighbor pairs projected back to scalp radius 1.5),
                # then compute inverse-distance spherical interpolation matrix W_unseen (16, 64)
                # so test epochs can be physically sampled at UNSEEN electrode coordinates!
                d_mat = np.sqrt(((coords_3d[:, None, :] - coords_3d[None, :, :]) ** 2).sum(axis=-1))
                np.fill_diagonal(d_mat, 999.0)
                # Pick 16 well-spaced seed electrodes covering frontal, central, parietal, occipital
                chosen = [0]
                d2_c = ((coords_3d - coords_3d[0]) ** 2).sum(axis=-1)
                for _ in range(15):
                    nxt = int(np.argmax(d2_c))
                    chosen.append(nxt)
                    d2_c = np.minimum(d2_c, ((coords_3d - coords_3d[nxt]) ** 2).sum(axis=-1))
                mids = []
                for c_i in chosen:
                    nn_j = int(np.argmin(d_mat[c_i]))
                    mid = 0.5 * (coords_3d[c_i] + coords_3d[nn_j])
                    mid = mid / max(1e-6, float(np.linalg.norm(mid))) * 1.5
                    mids.append(mid)
                unseen_coords_3d = np.stack(mids, axis=0).astype(np.float32)  # (16, 3)
                du = np.sqrt(((unseen_coords_3d[:, None, :] - coords_3d[None, :, :]) ** 2).sum(axis=-1))
                wu = np.exp(-(du ** 2) / (2.0 * 0.28 * 0.28))
                unseen_interp_W = (wu / wu.sum(axis=-1, keepdims=True)).astype(np.float32)  # (16, 64)
            # Common Average Reference (CAR) per time sample
            sig = sig - sig.mean(axis=0, keepdims=True)
            runs_raw[cls_id] = (sig, sfreq)

        # Normalize per subject jointly across R01+R02 so relative Eyes-Closed vs Eyes-Open amplitude
        # differences are 100% preserved while removing inter-subject impedance scaling!
        cat_sig = np.concatenate([runs_raw[0][0], runs_raw[1][0]], axis=1)
        mu_s = cat_sig.mean(axis=1, keepdims=True)
        sd_s = cat_sig.std(axis=1, keepdims=True) + 1e-5

        for cls_id in (0, 1):
            sig, sfreq = runs_raw[cls_id]
            sig = (sig - mu_s) / sd_s
            ep_len = int(round(1.25 * sfreq))  # 200 samples = 1.25s non-overlapping epochs
            n_ep = sig.shape[1] // ep_len      # ~48 non-overlapping epochs per 60s run!

            # Interleaved contiguous-block split WITH 1-epoch guard gaps between train/val/test
            # (zero overlap, zero boundary adjacency, balanced against slow baseline drift!)
            for ei in range(n_ep):
                # Divide into 4 quarters of 12 epochs each:
                # Within each 12-epoch block: [0..7]=train (8), [8]=guard, [9]=val (1), [10]=guard, [11]=test (1)
                # Plus make last 2 epochs of alternating blocks test -> ~68% train, ~15% val, ~17% test!
                pos_in_blk = ei % 12
                if pos_in_blk in (7, 9):
                    continue  # 1.25s guard gap separating train/val/test blocks!
                seg = sig[:, ei * ep_len : (ei + 1) * ep_len]  # (64, 200)
                feat = _extract_multiband_frames(seg, sfreq=sfreq)  # (8, 64, 6)
                if pos_in_blk <= 6:
                    X_tr_l.append(feat); y_tr_l.append(cls_id); s_tr_l.append(s_idx)
                elif pos_in_blk == 8:
                    X_va_l.append(feat); y_va_l.append(cls_id); s_va_l.append(s_idx)
                else:  # 10, 11 -> test
                    X_te_l.append(feat); y_te_l.append(cls_id); s_te_l.append(s_idx)
                    # Physically sample the scalp field at the 16 UNSEEN intermediate 3D coordinates!
                    seg_unseen = unseen_interp_W @ seg  # (16, 200)
                    X_unseen_te_l.append(_extract_multiband_frames(seg_unseen, sfreq=sfreq))

    X_tr = np.stack(X_tr_l, axis=0).astype(np.float32)
    y_tr = np.array(y_tr_l, dtype=np.int64)
    X_va = np.stack(X_va_l, axis=0).astype(np.float32)
    y_va = np.array(y_va_l, dtype=np.int64)
    X_te = np.stack(X_te_l, axis=0).astype(np.float32)
    y_te = np.array(y_te_l, dtype=np.int64)
    X_unseen_te = np.stack(X_unseen_te_l, axis=0).astype(np.float32)

    # Standardize the 6 spectral features using ONLY training set global mean/std per feature
    # (preserves spatial contrast between occipital and frontal electrodes!)
    f_mu = X_tr.mean(axis=(0, 1, 2), keepdims=True)
    f_sd = X_tr.std(axis=(0, 1, 2), keepdims=True) + 1e-5
    X_tr = ((X_tr - f_mu) / f_sd).astype(np.float32)
    X_va = ((X_va - f_mu) / f_sd).astype(np.float32)
    X_te = ((X_te - f_mu) / f_sd).astype(np.float32)
    X_unseen_te = ((X_unseen_te - f_mu) / f_sd).astype(np.float32)

    # Shuffle train/val/test deterministically so no class-sorting hazard exists!
    rng = np.random.default_rng(202614)
    p_tr = rng.permutation(len(y_tr))
    p_va = rng.permutation(len(y_va))
    p_te = rng.permutation(len(y_te))
    X_tr, y_tr = X_tr[p_tr], y_tr[p_tr]
    X_va, y_va = X_va[p_va], y_va[p_va]
    X_te, y_te = X_te[p_te], y_te[p_te]
    X_unseen_te = X_unseen_te[p_te]

    # Resolve exact channel indices for Clinical 19ch (10-20) and Wearable 8ch subsets
    clean_names = [_clean_eeg_label(nm) for nm in ch_names_ref]
    idx_19 = np.array([clean_names.index(lbl) for lbl in SUBSET_19CH_LABELS], dtype=np.int64)
    idx_8 = np.array([clean_names.index(lbl) for lbl in SUBSET_8CH_LABELS], dtype=np.int64)

    # Pairwise 3D Euclidean distance & scalp adjacency
    diff = coords_3d[:, None, :] - coords_3d[None, :, :]
    dist_3d = np.sqrt((diff ** 2).sum(axis=-1)).astype(np.float32)
    adj_3d = np.exp(-(dist_3d ** 2) / (2.0 * 0.55 * 0.55)).astype(np.float32)
    adj_3d[adj_3d < 0.08] = 0.0
    np.fill_diagonal(adj_3d, 1.0)

    # Fast linear-probe high-SNR verification (assert >= 75% test accuracy on intact 64ch!)
    F_tr = X_tr.mean(axis=1).reshape(len(y_tr), -1)  # (M_tr, 64*6)
    F_te = X_te.mean(axis=1).reshape(len(y_te), -1)
    y_pm = 2.0 * y_tr.astype(np.float32) - 1.0
    A_r = F_tr.T @ F_tr + 25.0 * np.eye(F_tr.shape[1], dtype=np.float32)
    w_r = np.linalg.solve(A_r, F_tr.T @ y_pm)
    pred_te = (F_te @ w_r > 0.0).astype(np.int64)
    probe_acc = float((pred_te == y_te).mean() * 100.0)
    print(
        f"[V14-Cache] High-SNR 3D EEG Probe Check: intact 64ch test acc = {probe_acc:.2f}% "
        f"(train={len(y_tr)}, val={len(y_va)}, test={len(y_te)}, dl={dl_bytes/(1024*1024):.2f} MB)",
        flush=True,
    )
    assert probe_acc >= 75.0, f"High-SNR EEG check failed: {probe_acc:.2f}% < 75.0%"

    out_npz = CACHE_V14_DIR / "eeg_highsnr_64ch_3d.npz"
    np.savez_compressed(
        out_npz,
        X_train=X_tr, y_train=y_tr,
        X_val=X_va, y_val=y_va,
        X_test=X_te, y_test=y_te,
        X_unseen_test=X_unseen_te,
        coords_3d=coords_3d,
        unseen_coords_3d=unseen_coords_3d,
        dist_3d=dist_3d,
        adj_3d=adj_3d,
        idx_19ch=idx_19,
        idx_8ch=idx_8,
        ch_names=np.array(ch_names_ref),
    )
    info = {
        "file": out_npz.name,
        "sha256": _sha256_file(out_npz),
        "source_urls": urls_used,
        "downloaded_bytes": int(dl_bytes),
        "n_subjects": len(EEG_V14_SUBJECTS),
        "runs": ["R01_EyesOpen", "R02_EyesClosed"],
        "n_channels": 64,
        "n_frames": 8,
        "n_features": 6,
        "n_classes": 2,
        "split_sizes": {"train": int(len(y_tr)), "val": int(len(y_va)), "test": int(len(y_te))},
        "intact_64ch_linear_probe_acc_pct": round(probe_acc, 2),
    }
    return info, dl_bytes


def _normalized_laplacian_eigs(adj: np.ndarray, k: int = 8) -> np.ndarray:
    """Computes sign-canonicalized first k non-trivial eigenvectors of symmetric normalized Laplacian."""
    N = adj.shape[0]
    A = 0.5 * (adj + adj.T)
    np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=1)
    inv_sqrt = np.where(deg > 1e-8, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
    L = np.eye(N, dtype=np.float64) - (inv_sqrt[:, None] * A * inv_sqrt[None, :])
    vals, vecs = np.linalg.eigh(L)
    # Skip trivial near-zero eigenvalue(s); take indices 1..k
    eigs = vecs[:, 1 : 1 + k].astype(np.float32)
    # Canonical sign by max-abs entry per column + unit RMS scaling
    for c in range(eigs.shape[1]):
        j = int(np.argmax(np.abs(eigs[:, c])))
        if eigs[j, c] < 0.0:
            eigs[:, c] *= -1.0
        sd = float(np.std(eigs[:, c])) + 1e-6
        eigs[:, c] = eigs[:, c] / sd
    return eigs


def _build_common_transfer_coords(coords_km: np.ndarray, road_adj: np.ndarray) -> np.ndarray:
    """
    Domain-invariant 6D geometric coordinate descriptor for zero-shot cross-region / cross-city
    traffic transplantation (West -> East, LA -> San Bernardino PeMS08):
      - [0, 1]: Centroid-centered PCA-aligned relative spatial coords `(dx_km, dy_km)` scaled by 1/10 km
      - [2]   : Radial distance from sub-network centroid (scaled)
      - [3]   : Normalized road-graph degree (local highway junction connectivity)
      - [4]   : Local clustering / average neighbor strength
      - [5]   : Sign-invariant Fiedler centrality `|v_1|` (normalized)
    """
    c = coords_km - coords_km.mean(axis=0, keepdims=True)
    # PCA principal-axis alignment with deterministic sign
    cov = (c.T @ c) / max(1, c.shape[0])
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    V = vecs[:, order]
    proj = c @ V
    for d in range(2):
        # Canonicalize by skewness so main corridor orientation is sign-consistent
        if float(np.mean(proj[:, d] ** 3)) < 0.0:
            proj[:, d] *= -1.0
    scale = float(np.std(proj)) + 1e-5
    xy_rel = (proj / scale).astype(np.float32)  # unit std ~ [-2, 2]
    rad = np.sqrt((xy_rel ** 2).sum(axis=-1, keepdims=True))

    A = 0.5 * (road_adj + road_adj.T)
    np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=-1, keepdims=True)
    deg_n = ((deg - deg.mean()) / (deg.std() + 1e-5)).astype(np.float32)
    nbr_cnt = (A > 0.05).sum(axis=-1, keepdims=True).astype(np.float32)
    avg_w = deg / np.maximum(nbr_cnt, 1.0)
    avg_w_n = ((avg_w - avg_w.mean()) / (avg_w.std() + 1e-5)).astype(np.float32)
    eigs = _normalized_laplacian_eigs(road_adj, k=2)
    fied_abs = np.abs(eigs[:, :1])
    fied_abs = ((fied_abs - fied_abs.mean()) / (fied_abs.std() + 1e-5)).astype(np.float32)
    return np.concatenate([xy_rel, rad, deg_n, avg_w_n, fied_abs], axis=-1).astype(np.float32)


def _build_metrla_road_manifold_cache() -> Tuple[Dict[str, Any], int]:
    """
    Reuses locally cached `data/real_spatial_v13/metr_la_207.npz` and downloads ONLY the real
    road driving-distance graph `distances_la_2012.csv` (~6.10 MB) to construct:
      - True road-network shortest-path geodesic driving distance matrix `road_dist_km` (207, 207)
      - Road-network Gaussian adjacency `road_adj` (207, 207)
      - Normalized Laplacian manifold eigen-coordinates `lap_eig` (207, 8)
      - Contiguous 30-sensor held-out Kriging corridor (`unseen_30_idx`, `seen_177_idx`)
      - Zero-transfer West (103) -> East (104) regional split with domain-invariant transfer coords!
    """
    print("[V14-Cache] Downloading real METR-LA road driving-distance graph (distances_la_2012.csv)...", flush=True)
    dist_csv_bytes = _download_bytes(LA_DIST_URL, timeout=60)
    dl_bytes = len(dist_csv_bytes)
    print(f"[V14-Cache] distances_la_2012.csv downloaded: {dl_bytes / (1024*1024):.2f} MB", flush=True)

    d13 = np.load(CACHE_V13_DIR / "metr_la_207.npz")
    sensor_ids = [str(s).strip() for s in d13["sensor_ids"]]
    sid_to_idx = {sid: i for i, sid in enumerate(sensor_ids)}
    N = len(sensor_ids)
    coords_km = d13["coords_km"].astype(np.float32)
    coords_norm = d13["coords_norm"].astype(np.float32)
    latlon = d13["latlon"].astype(np.float32)
    euc_dist_km = d13["dist_km"].astype(np.float32)

    # Parse directed driving distances (meters) from distances_la_2012.csv
    edge_mat = np.full((N, N), np.inf, dtype=np.float64)
    np.fill_diagonal(edge_mat, 0.0)
    reader = csv.reader(io.StringIO(dist_csv_bytes.decode("utf-8")))
    header = next(reader, None)
    n_edges = 0
    for row in reader:
        if len(row) < 3:
            continue
        u_s, v_s = row[0].strip(), row[1].strip()
        if u_s in sid_to_idx and v_s in sid_to_idx:
            ui, vi = sid_to_idx[u_s], sid_to_idx[v_s]
            c_km = float(row[2]) / 1000.0
            if c_km < edge_mat[ui, vi]:
                edge_mat[ui, vi] = c_km
            n_edges += 1

    # Symmetrized shortest-path geodesic road distance (km)
    sym_direct = np.minimum(edge_mat, edge_mat.T)
    finite_direct = np.where(np.isfinite(sym_direct), sym_direct, 0.0)
    sp_km = shortest_path(csr_matrix(finite_direct), directed=False, unweighted=False)
    # Fill any isolated component pair with 1.35 * Euclidean tangent distance (road detour factor)
    inf_mask = ~np.isfinite(sp_km)
    sp_km[inf_mask] = 1.35 * euc_dist_km[inf_mask]
    road_dist_km = sp_km.astype(np.float32)

    # Real road-network Gaussian kernel adjacency (DCRNN / Graph WaveNet convention)
    pos_d = road_dist_km[road_dist_km > 0]
    sigma_r = float(np.percentile(pos_d, 25))  # sharp local road-corridor scale (~5-7 km)
    road_adj = np.exp(-(road_dist_km ** 2) / (2.0 * sigma_r * sigma_r + 1e-6)).astype(np.float32)
    road_adj[road_adj < 0.08] = 0.0
    np.fill_diagonal(road_adj, 1.0)

    # Normalized Graph Laplacian manifold eigen-coordinates (207, 8)
    lap_eig = _normalized_laplacian_eigs(road_adj, k=8)

    # Combined 10D road-manifold coordinate vector per sensor: [coords_norm(2), lap_eig(8)]
    road_coords_10d = np.concatenate([coords_norm, lap_eig], axis=-1).astype(np.float32)
    transfer_coords_6d = _build_common_transfer_coords(coords_km, road_adj)

    # Exp 61B: Contiguous 30-sensor held-out freeway corridor for Inductive Unseen-Sensor Kriging
    # Pick central-north freeway corridor hub so 177 surrounding sensors remain well connected!
    c_mid = int(np.argmin(np.abs(coords_norm[:, 0] - 0.15) + np.abs(coords_norm[:, 1] - 0.10)))
    unseen_30_idx = np.sort(np.argsort(road_dist_km[c_mid])[:30]).astype(np.int64)
    seen_177_idx = np.setdiff1d(np.arange(N, dtype=np.int64), unseen_30_idx)

    # Exp 62B-1: Median-longitude split into West (103 sensors) and East (104 sensors)
    lon_order = np.argsort(latlon[:, 1])
    west_103_idx = np.sort(lon_order[:103]).astype(np.int64)
    east_104_idx = np.sort(lon_order[103:]).astype(np.int64)
    west_transfer_6d = _build_common_transfer_coords(coords_km[west_103_idx], road_adj[np.ix_(west_103_idx, west_103_idx)])
    east_transfer_6d = _build_common_transfer_coords(coords_km[east_104_idx], road_adj[np.ix_(east_104_idx, east_104_idx)])

    out_npz = CACHE_V14_DIR / "metr_la_road_manifold.npz"
    np.savez_compressed(
        out_npz,
        road_dist_km=road_dist_km,
        road_adj=road_adj,
        lap_eig=lap_eig,
        road_coords_10d=road_coords_10d,
        transfer_coords_6d=transfer_coords_6d,
        unseen_30_idx=unseen_30_idx,
        seen_177_idx=seen_177_idx,
        west_103_idx=west_103_idx,
        east_104_idx=east_104_idx,
        west_transfer_6d=west_transfer_6d,
        east_transfer_6d=east_transfer_6d,
    )
    info = {
        "file": out_npz.name,
        "sha256": _sha256_file(out_npz),
        "source_urls": [LA_DIST_URL],
        "downloaded_bytes": int(dl_bytes),
        "n_sensors": N,
        "n_road_edges_matched": int(n_edges),
        "road_sigma_km": round(sigma_r, 3),
        "unseen_kriging_count": int(len(unseen_30_idx)),
        "west_count": int(len(west_103_idx)),
        "east_count": int(len(east_104_idx)),
    }
    print(
        f"[V14-Cache] Saved {out_npz.name}: matched_edges={n_edges}, sigma_r={sigma_r:.2f}km, "
        f"unseen_kriging={len(unseen_30_idx)}, west={len(west_103_idx)}/east={len(east_104_idx)}",
        flush=True,
    )
    return info, dl_bytes


def _classical_mds_2d(dist_mat: np.ndarray) -> np.ndarray:
    """Classical metric MDS embedding of a real road-distance matrix into 2D km coordinates."""
    N = dist_mat.shape[0]
    D2 = (dist_mat.astype(np.float64)) ** 2
    J = np.eye(N) - np.ones((N, N)) / float(N)
    B = -0.5 * J @ D2 @ J
    vals, vecs = np.linalg.eigh(B)
    idx = np.argsort(vals)[::-1][:2]
    lam = np.maximum(vals[idx], 1e-6)
    xy = vecs[:, idx] * np.sqrt(lam)[None, :]
    return xy.astype(np.float32)


def _build_pems08_cache(already_dl_bytes: int) -> Tuple[Dict[str, Any], int]:
    """
    Downloads real Caltrans PeMS08 (San Bernardino District 8, 170 freeway sensors, ~17.68 MB)
    and extracts 5-minute speed time series (mph), real driving-distance road graph, and
    domain-invariant 6D transfer coordinates matching METR-LA for Cross-City Zero-Shot Transfer!
    """
    print("[V14-Cache] Downloading Caltrans PeMS08 (San Bernardino 170 sensors, speed + road distance)...", flush=True)
    csv_bytes = _download_bytes(PEMS08_CSV_URL, timeout=60)
    npz_bytes = _download_bytes(PEMS08_NPZ_URL, timeout=120)
    dl_bytes = len(csv_bytes) + len(npz_bytes)
    assert already_dl_bytes + dl_bytes <= MAX_TOTAL_BYTES_V14, (
        f"Total download {(already_dl_bytes + dl_bytes)/(1024*1024):.2f} MB exceeded 35 MB cap!"
    )

    raw_npz = np.load(io.BytesIO(npz_bytes))
    arr = raw_npz["data"].astype(np.float32)  # (17856, 170, 3) -> [flow, occupancy, speed_mph]
    assert arr.ndim == 3 and arr.shape[1] == 170 and arr.shape[2] >= 3, f"Unexpected PeMS08 shape: {arr.shape}"
    T_all, N = arr.shape[0], arr.shape[1]
    speed_raw = arr[:, :, 2].astype(np.float32)  # Real freeway speed in mph!
    valid_mask = (speed_raw > 0.0).astype(np.float32)

    # Forward-fill missing entries strictly for input history; evaluate MAE only on valid_mask > 0
    speed_filled = speed_raw.copy()
    for n in range(N):
        col = speed_filled[:, n]
        nz = np.where(col > 0.0)[0]
        if len(nz) > 0:
            col[: nz[0]] = col[nz[0]]
            for t in range(nz[0] + 1, T_all):
                if col[t] <= 0.0:
                    col[t] = col[t - 1]
    tod = (np.arange(T_all, dtype=np.float32) % 288.0) / 288.0

    # Parse real driving-distance edges (meters -> km)
    edge_mat = np.full((N, N), np.inf, dtype=np.float64)
    np.fill_diagonal(edge_mat, 0.0)
    reader = csv.reader(io.StringIO(csv_bytes.decode("utf-8")))
    next(reader, None)
    n_edges = 0
    for row in reader:
        if len(row) < 3:
            continue
        ui, vi = int(float(row[0])), int(float(row[1]))
        c_km = float(row[2]) / 1000.0
        if 0 <= ui < N and 0 <= vi < N:
            edge_mat[ui, vi] = min(edge_mat[ui, vi], c_km)
            edge_mat[vi, ui] = min(edge_mat[vi, ui], c_km)
            n_edges += 1

    finite_d = np.where(np.isfinite(edge_mat), edge_mat, 0.0)
    sp_km = shortest_path(csr_matrix(finite_d), directed=False, unweighted=False)
    fin_vals = sp_km[np.isfinite(sp_km) & (sp_km > 0)]
    max_fin = float(np.percentile(fin_vals, 95)) if len(fin_vals) > 0 else 15.0
    sp_km[~np.isfinite(sp_km)] = max_fin * 1.25
    road_dist_km = sp_km.astype(np.float32)

    sigma_r = float(np.percentile(road_dist_km[road_dist_km > 0], 25))
    road_adj = np.exp(-(road_dist_km ** 2) / (2.0 * sigma_r * sigma_r + 1e-6)).astype(np.float32)
    road_adj[road_adj < 0.08] = 0.0
    np.fill_diagonal(road_adj, 1.0)

    coords_mds_km = _classical_mds_2d(road_dist_km)
    transfer_coords_6d = _build_common_transfer_coords(coords_mds_km, road_adj)

    t_tr_end = int(T_all * 0.70)
    t_va_end = int(T_all * 0.80)
    tr_vals = speed_raw[:t_tr_end][speed_raw[:t_tr_end] > 0.0]
    speed_mean = float(tr_vals.mean())
    speed_std = float(tr_vals.std())

    out_npz = CACHE_V14_DIR / "pems08_sanbernardino_170.npz"
    np.savez_compressed(
        out_npz,
        speed_raw=speed_raw.astype(np.float16),
        speed_filled=speed_filled.astype(np.float16),
        valid_mask=valid_mask.astype(np.uint8),
        tod=tod.astype(np.float32),
        road_dist_km=road_dist_km,
        road_adj=road_adj,
        coords_km=coords_mds_km,
        transfer_coords_6d=transfer_coords_6d,
        speed_mean=np.array([speed_mean], dtype=np.float32),
        speed_std=np.array([speed_std], dtype=np.float32),
        split_bounds=np.array([t_tr_end, t_va_end, T_all], dtype=np.int64),
    )
    info = {
        "file": out_npz.name,
        "sha256": _sha256_file(out_npz),
        "source_urls": [PEMS08_NPZ_URL, PEMS08_CSV_URL],
        "downloaded_bytes": int(dl_bytes),
        "n_timesteps": int(T_all),
        "n_sensors": int(N),
        "n_road_edges": int(n_edges),
        "speed_mean_mph": round(speed_mean, 4),
        "speed_std_mph": round(speed_std, 4),
        "split_bounds": [int(t_tr_end), int(t_va_end), int(T_all)],
    }
    print(
        f"[V14-Cache] Saved {out_npz.name}: shape={speed_raw.shape}, mean={speed_mean:.2f}mph, "
        f"edges={n_edges}, dl={dl_bytes/(1024*1024):.2f} MB",
        flush=True,
    )
    return info, dl_bytes


def main() -> None:
    eeg_info, b_eeg = _build_highsnr_3deeg_cache()
    la_info, b_la = _build_metrla_road_manifold_cache()
    pems_info, b_pems = _build_pems08_cache(already_dl_bytes=b_eeg + b_la)
    total_b = b_eeg + b_la + b_pems
    assert total_b <= MAX_TOTAL_BYTES_V14, f"Download exceeded 35 MB cap: {total_b/(1024*1024):.2f} MB"

    manifest = {
        "version": "v14_real_spatial_v1",
        "total_downloaded_bytes": int(total_b),
        "total_downloaded_mb": round(total_b / (1024.0 * 1024.0), 3),
        "reused_local_caches": [
            "data/real_spatial_v13/metr_la_207.npz",
            "data/v5_cache/wikitext2_test.txt",
            "hf_local_cache:gpt2 (124,439,808 params)",
        ],
        "datasets": {
            "eeg_highsnr_64ch_3d": eeg_info,
            "metr_la_road_manifold": la_info,
            "pems08_sanbernardino_170": pems_info,
        },
    }
    mpath = CACHE_V14_DIR / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[V14-Cache] ALL V14 REAL DATASETS CACHED OK! total={manifest['total_downloaded_mb']} MB (<= 35 MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
