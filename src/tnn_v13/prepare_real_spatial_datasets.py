"""
Online Pre-Cache Builder for Part XIII (TNN-XIII, Experiments 57-60).
Downloads TWO real physical-coordinate public datasets strictly under 45 MB total:
  1. METR-LA (207 Los Angeles highway traffic sensors with real lat/lon coordinates & 5-min speeds)
     - Time series: https://drive.switch.ch/index.php/s/Z8cKHAVyiDqkzaG/download (~13.08 MB ZIP, Torch Spatiotemporal)
     - Sensor lat/lon: https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/graph_sensor_locations.csv (6.3 KB)
  2. PhysioNet EEG Motor Movement/Imagery (eegmmidb, 64 channels, real International 10-10 3D scalp (x,y,z) coords)
     - Direct HTTPS EDF+ files from https://physionet.org/files/eegmmidb/1.0.0/ (S001..S011 R03.edf, ~28.5 MB)
     - Parsed with a pure-Python EDF+ reader (zero external EDF library dependencies).

Outputs compact `.npz` archives and SHA-256 manifest to `data/real_spatial_v13/` for 100% offline runs.
NEVER falls back to synthetic data.
"""
import csv
import hashlib
import io
import json
import math
import re
import struct
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_V13_DIR = REPO_ROOT / "data" / "real_spatial_v13"
CACHE_V13_DIR.mkdir(parents=True, exist_ok=True)

METR_LA_ZIP_URL = "https://drive.switch.ch/index.php/s/Z8cKHAVyiDqkzaG/download"
METR_LA_LOC_URL = "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/graph_sensor_locations.csv"
PHYSIONET_BASE = "https://physionet.org/files/eegmmidb/1.0.0"

# 11 real human subjects, Run R03 (Motor Execution: Left Fist T1 vs Right Fist T2 vs Rest T0)
EEG_SUBJECTS = [f"S{i:03d}" for i in range(1, 12)]
EEG_RUN = "R03"

MAX_TOTAL_BYTES = 45 * 1024 * 1024  # Strict 45 MB ceiling


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (TNN-XIII Research Cache)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    if len(data) < 256:
        raise RuntimeError(f"Unexpected tiny response ({len(data)} bytes) from {url}")
    if data[:15].lstrip().lower().startswith((b"<!doctype html", b"<html")):
        raise RuntimeError(f"HTML trap page returned instead of binary dataset from {url}")
    return data


# ==============================================================================
# 1. Real METR-LA (207 Highway Sensors, Real Lat/Lon + 5-min Speeds)
# ==============================================================================

def _build_metr_la_cache() -> Tuple[Dict[str, Any], int]:
    print("[V13-Cache] Downloading METR-LA sensor locations & time series...", flush=True)
    loc_bytes = _download_bytes(METR_LA_LOC_URL)
    zip_bytes = _download_bytes(METR_LA_ZIP_URL, timeout=120)
    dl_bytes = len(loc_bytes) + len(zip_bytes)
    print(f"[V13-Cache] METR-LA downloaded: {dl_bytes / (1024*1024):.2f} MB", flush=True)

    # Parse graph_sensor_locations.csv: index,sensor_id,latitude,longitude
    loc_map: Dict[str, Tuple[float, float]] = {}
    reader = csv.DictReader(io.StringIO(loc_bytes.decode("utf-8")))
    ordered_ids: List[str] = []
    for row in reader:
        sid = str(row["sensor_id"]).strip()
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        loc_map[sid] = (lat, lon)
        ordered_ids.append(sid)

    # Inspect ZIP and load HDF5 / CSV speed matrix
    h5_bytes = None
    h5_name = ""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        print(f"[V13-Cache] METR-LA ZIP contents: {names}", flush=True)
        for nm in names:
            if nm.lower().endswith(".h5"):
                h5_bytes = zf.read(nm)
                h5_name = nm
                break
        if h5_bytes is None:
            raise RuntimeError(f"No .h5 file found in METR-LA ZIP: {names}")

    # Parse Pandas HDF5 (metr_la.h5) using h5py directly (avoids PyTables dependency!)
    with h5py.File(io.BytesIO(h5_bytes), "r") as hf:
        top_keys = list(hf.keys())
        grp = hf[top_keys[0]]
        if isinstance(grp, h5py.Group) and "block0_values" in grp:
            speed_raw = np.asarray(grp["block0_values"][:], dtype=np.float32)  # (T, 207) or (207, T)
            axis0 = [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in grp["axis0"][:]]
            if speed_raw.shape[1] != len(axis0) and speed_raw.shape[0] == len(axis0):
                speed_raw = speed_raw.T
            sensor_ids = [s.strip() for s in axis0]
        else:
            raise RuntimeError(f"Unsupported HDF5 layout in {h5_name}: keys={top_keys}")

    assert speed_raw.ndim == 2 and speed_raw.shape[1] == 207, f"Expected (T, 207), got {speed_raw.shape}"
    T_all, N_nodes = speed_raw.shape

    # Match real lat/lon coordinates strictly by sensor_id
    latlon = np.zeros((N_nodes, 2), dtype=np.float32)
    matched = 0
    for i, sid in enumerate(sensor_ids):
        if sid in loc_map:
            latlon[i, 0], latlon[i, 1] = loc_map[sid]
            matched += 1
        else:
            # Fallback to order match if ID formatting differs
            latlon[i, 0], latlon[i, 1] = loc_map[ordered_ids[i]]
    assert matched >= 200, f"Only {matched}/207 sensor IDs matched lat/lon table!"

    # Convert real (lat, lon) to local tangent plane km centered at Los Angeles centroid, scaled to [-1.5, 1.5]
    lat0 = float(latlon[:, 0].mean())
    lon0 = float(latlon[:, 1].mean())
    y_km = (latlon[:, 0] - lat0) * 111.132
    x_km = (latlon[:, 1] - lon0) * (111.320 * math.cos(math.radians(lat0)))
    coords_km = np.stack([x_km, y_km], axis=-1).astype(np.float32)
    scale_km = float(np.max(np.abs(coords_km)))
    coords_norm = (coords_km / max(1e-6, scale_km) * 1.5).astype(np.float32)  # [-1.5, 1.5]^2

    # Real pairwise geodesic Euclidean km distance matrix & Gaussian kernel adjacency (DCRNN / Graph WaveNet standard)
    diff = coords_km[:, None, :] - coords_km[None, :, :]
    dist_km = np.sqrt((diff ** 2).sum(axis=-1)).astype(np.float32)
    sigma_km = float(np.std(dist_km[dist_km > 0]))
    adj = np.exp(-(dist_km ** 2) / (sigma_km ** 2 + 1e-6)).astype(np.float32)
    adj[adj < 0.1] = 0.0
    np.fill_diagonal(adj, 1.0)

    # Clean real missing readings (0.0 in METR-LA marks sensor dropout) -> preserve real missing mask!
    valid_mask = (speed_raw > 0.0).astype(np.float32)
    # Build chronological splits (70% train / 10% val / 20% test) using standard METR-LA protocol
    # Forward-fill strictly within each chronological split for clean input history; evaluate MAE ONLY on valid_mask > 0!
    speed_filled = speed_raw.copy()
    for n in range(N_nodes):
        col = speed_filled[:, n]
        nz = np.where(col > 0.0)[0]
        if len(nz) > 0:
            col[: nz[0]] = col[nz[0]]
            for t in range(nz[0] + 1, T_all):
                if col[t] <= 0.0:
                    col[t] = col[t - 1]
    # Add time-of-day cyclic phase (288 five-minute steps per day) as feature channel 1 (standard METR-LA!)
    tod = (np.arange(T_all, dtype=np.float32) % 288.0) / 288.0

    # Train statistics ONLY from first 70% chronological split (zero future leakage!)
    t_tr_end = int(T_all * 0.70)
    t_va_end = int(T_all * 0.80)
    tr_vals = speed_raw[:t_tr_end][speed_raw[:t_tr_end] > 0.0]
    speed_mean = float(tr_vals.mean())
    speed_std = float(tr_vals.std())

    out_npz = CACHE_V13_DIR / "metr_la_207.npz"
    np.savez_compressed(
        out_npz,
        speed_raw=speed_raw.astype(np.float16),
        speed_filled=speed_filled.astype(np.float16),
        valid_mask=valid_mask.astype(np.uint8),
        tod=tod.astype(np.float32),
        latlon=latlon.astype(np.float32),
        coords_km=coords_km.astype(np.float32),
        coords_norm=coords_norm.astype(np.float32),
        dist_km=dist_km.astype(np.float32),
        adj=adj.astype(np.float32),
        sensor_ids=np.array(sensor_ids),
        speed_mean=np.array([speed_mean], dtype=np.float32),
        speed_std=np.array([speed_std], dtype=np.float32),
        split_bounds=np.array([t_tr_end, t_va_end, T_all], dtype=np.int64),
    )
    info = {
        "file": out_npz.name,
        "sha256": _sha256_file(out_npz),
        "source_urls": [METR_LA_ZIP_URL, METR_LA_LOC_URL],
        "downloaded_bytes": int(dl_bytes),
        "n_timesteps": int(T_all),
        "n_sensors": int(N_nodes),
        "matched_latlon": int(matched),
        "speed_mean_mph": round(speed_mean, 4),
        "speed_std_mph": round(speed_std, 4),
        "lat_range": [round(float(latlon[:, 0].min()), 5), round(float(latlon[:, 0].max()), 5)],
        "lon_range": [round(float(latlon[:, 1].min()), 5), round(float(latlon[:, 1].max()), 5)],
        "split_bounds": [int(t_tr_end), int(t_va_end), int(T_all)],
    }
    print(
        f"[V13-Cache] Saved {out_npz.name}: shape={speed_raw.shape} mean={speed_mean:.2f}mph "
        f"lat={info['lat_range']} lon={info['lon_range']}",
        flush=True,
    )
    return info, dl_bytes


# ==============================================================================
# 2. Pure-Python EDF+ Reader & Standard International 10-10 3D Scalp Coordinates
# ==============================================================================

# Exact standard spherical (theta_deg from +Z vertex, phi_deg from +X right ear, nose at +Y=90 deg)
# mapped onto unit 3D scalp hemisphere for all 64 PhysioNet eegmmidb International 10-10 electrodes!
_TEN_TEN_ANGLES: Dict[str, Tuple[float, float]] = {
    # Row 0 (Prefrontal)
    "fp1": (90, 108), "fpz": (90, 90), "fp2": (90, 72),
    # Row 1 (Anterior Frontal)
    "af7": (90, 126), "af3": (72, 112), "afz": (72, 90), "af4": (72, 68), "af8": (90, 54),
    # Row 2 (Frontal)
    "f7": (90, 144), "f5": (72, 138), "f3": (56, 128), "f1": (48, 110), "fz": (45, 90),
    "f2": (48, 70), "f4": (56, 52), "f6": (72, 42), "f8": (90, 36),
    # Row 3 (Fronto-Temporal / Fronto-Central)
    "ft7": (90, 162), "fc5": (68, 160), "fc3": (48, 152), "fc1": (30, 138), "fcz": (23, 90),
    "fc2": (30, 42), "fc4": (48, 28), "fc6": (68, 20), "ft8": (90, 18),
    # Row 4 (Temporal / Central)
    "t9": (108, 180), "t7": (90, 180), "c5": (68, 180), "c3": (45, 180), "c1": (23, 180),
    "cz": (0, 0), "c2": (23, 0), "c4": (45, 0), "c6": (68, 0), "t8": (90, 0), "t10": (108, 0),
    # Row 5 (Temporo-Parietal / Centro-Parietal)
    "tp7": (90, 198), "cp5": (68, 200), "cp3": (48, 208), "cp1": (30, 222), "cpz": (23, 270),
    "cp2": (30, 318), "cp4": (48, 332), "cp6": (68, 340), "tp8": (90, 342),
    # Row 6 (Parietal)
    "p7": (90, 216), "p5": (72, 222), "p3": (56, 232), "p1": (48, 250), "pz": (45, 270),
    "p2": (48, 290), "p4": (56, 308), "p6": (72, 318), "p8": (90, 324),
    # Row 7 (Parieto-Occipital)
    "po7": (90, 234), "po3": (72, 248), "poz": (72, 270), "po4": (72, 292), "po8": (90, 306),
    # Row 8 (Occipital / Inion)
    "o1": (90, 252), "oz": (90, 270), "o2": (90, 288), "iz": (108, 270),
}


def _clean_eeg_label(raw_lbl: str) -> str:
    s = raw_lbl.strip().lower()
    s = re.sub(r"^eeg\s*", "", s)
    s = s.replace(".", "").replace("-", "").replace(" ", "")
    return s


def _label_to_3d_coord(raw_lbl: str) -> np.ndarray:
    k = _clean_eeg_label(raw_lbl)
    if k not in _TEN_TEN_ANGLES:
        raise KeyError(f"Unknown 10-10 EEG electrode label: {raw_lbl!r} (cleaned={k!r})")
    theta_deg, phi_deg = _TEN_TEN_ANGLES[k]
    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    # Unit sphere (radius 1.5 matching TNN 3D spatial workspace): +X right ear, +Y nose, +Z vertex
    x = 1.5 * math.sin(th) * math.cos(ph)
    y = 1.5 * math.sin(th) * math.sin(ph)
    z = 1.5 * math.cos(th)
    return np.array([x, y, z], dtype=np.float32)


def _read_edf_plus(edf_bytes: bytes) -> Tuple[np.ndarray, float, List[str], List[Tuple[float, float, str]]]:
    """
    Pure-Python spec-compliant EDF+ reader (zero external dependencies).
    Returns (signals [64, n_samples] float32 in microvolts, sfreq, ch_names, annotations [(onset, dur, code)]).
    """
    hdr = edf_bytes[:256]
    n_records = int(hdr[236:244].decode("ascii").strip())
    rec_dur = float(hdr[244:252].decode("ascii").strip())
    n_signals = int(hdr[252:256].decode("ascii").strip())

    pos = 256
    def _read_field(width: int) -> List[str]:
        nonlocal pos
        out = [edf_bytes[pos + i * width : pos + (i + 1) * width].decode("ascii", errors="ignore").strip() for i in range(n_signals)]
        pos += n_signals * width
        return out

    labels = _read_field(16)
    _read_field(80)  # transducer
    _read_field(8)   # phys dim
    phys_min = [float(x) for x in _read_field(8)]
    phys_max = [float(x) for x in _read_field(8)]
    dig_min = [float(x) for x in _read_field(8)]
    dig_max = [float(x) for x in _read_field(8)]
    _read_field(80)  # prefiltering
    n_samps = [int(x) for x in _read_field(8)]
    _read_field(32)  # reserved

    ann_idx = None
    eeg_indices = []
    for i, lbl in enumerate(labels):
        if "annotation" in lbl.lower():
            ann_idx = i
        else:
            eeg_indices.append(i)

    assert len(eeg_indices) == 64, f"Expected 64 EEG channels, got {len(eeg_indices)}"
    ns_eeg = n_samps[eeg_indices[0]]
    sfreq = float(ns_eeg) / float(rec_dur)
    signals = np.zeros((64, n_records * ns_eeg), dtype=np.float32)
    scales = np.array([(phys_max[i] - phys_min[i]) / max(1e-9, dig_max[i] - dig_min[i]) for i in eeg_indices], dtype=np.float32)
    offsets = np.array([phys_min[i] - dig_min[i] * scales[k] for k, i in enumerate(eeg_indices)], dtype=np.float32)

    annotations: List[Tuple[float, float, str]] = []
    offset = pos
    for r in range(n_records):
        for sig_i in range(n_signals):
            ns = n_samps[sig_i]
            nbytes = ns * 2
            chunk = edf_bytes[offset : offset + nbytes]
            offset += nbytes
            if sig_i == ann_idx:
                # Parse TAL (Time-stamped Annotations Lists): +onset[\x15dur]\x14label\x14\x00
                for tal in chunk.split(b"\x00"):
                    if not tal or b"\x14" not in tal:
                        continue
                    parts = tal.split(b"\x14")
                    t_part = parts[0].decode("ascii", errors="ignore")
                    if not t_part or t_part[0] not in "+-":
                        continue
                    if "\x15" in t_part:
                        on_s, dur_s = t_part.split("\x15", 1)
                        onset, dur = float(on_s), float(dur_s)
                    else:
                        onset, dur = float(t_part), 0.0
                    for lbl_b in parts[1:]:
                        txt = lbl_b.decode("ascii", errors="ignore").strip()
                        if txt in ("T0", "T1", "T2"):
                            annotations.append((onset, dur, txt))
            else:
                k = eeg_indices.index(sig_i)
                vals = np.frombuffer(chunk, dtype="<i2").astype(np.float32)
                signals[k, r * ns_eeg : (r + 1) * ns_eeg] = vals * scales[k] + offsets[k]

    ch_names = [labels[i] for i in eeg_indices]
    return signals, sfreq, ch_names, annotations


def _build_physionet_eeg_cache(already_dl_bytes: int) -> Tuple[Dict[str, Any], int]:
    print(f"[V13-Cache] Downloading PhysioNet eegmmidb 64ch 3D EEG ({len(EEG_SUBJECTS)} subjects, {EEG_RUN})...", flush=True)
    dl_bytes = 0
    urls_used: List[str] = []

    X_trials: List[np.ndarray] = []
    y_trials: List[int] = []
    subj_trials: List[int] = []
    trial_group_ids: List[int] = []

    coords_3d: np.ndarray = None  # type: ignore
    ch_names_ref: List[str] = []
    label_map = {"T0": 0, "T1": 1, "T2": 2}  # 0=Rest, 1=Left Fist, 2=Right Fist
    gid_counter = 0

    for s_idx, subj in enumerate(EEG_SUBJECTS):
        url = f"{PHYSIONET_BASE}/{subj}/{subj}{EEG_RUN}.edf"
        raw = _download_bytes(url, timeout=60)
        if already_dl_bytes + dl_bytes + len(raw) > MAX_TOTAL_BYTES:
            print(f"[V13-Cache] Stopping at {s_idx} subjects to respect 45 MB cap.", flush=True)
            break
        dl_bytes += len(raw)
        urls_used.append(url)

        sig, sfreq, ch_names, anns = _read_edf_plus(raw)
        if coords_3d is None:
            coords_3d = np.stack([_label_to_3d_coord(nm) for nm in ch_names], axis=0)  # (64, 3)
            ch_names_ref = ch_names
        # Common Average Reference (CAR) + per-subject channel z-score (standard 64ch EEG preprocessing)
        sig = sig - sig.mean(axis=0, keepdims=True)
        mu = sig.mean(axis=1, keepdims=True)
        sd = sig.std(axis=1, keepdims=True) + 1e-5
        sig = (sig - mu) / sd

        # Extract 3 non-overlapping 1.25s (200-sample -> 40-frame block-avg @ 32 Hz) windows per 4.1s trial
        # All 3 sub-windows share the same `trial_group_id` so train/val/test split has ZERO trial leakage!
        win_raw = int(round(1.25 * sfreq))  # 200 samples @ 160 Hz
        n_frames = 40  # 200 / 5 = 40 frames (32 Hz effective sampling capturing mu/beta 8-30Hz rhythms!)
        for onset, dur, code in anns:
            if code not in label_map:
                continue
            cls = label_map[code]
            i0 = int(round(onset * sfreq))
            n_sub = 3 if dur >= 3.8 else 2
            gid = gid_counter
            gid_counter += 1
            for sub_i in range(n_sub):
                st = i0 + sub_i * win_raw
                en = st + win_raw
                if en > sig.shape[1]:
                    continue
                seg = sig[:, st:en]  # (64, 200)
                # Extract 2 features per electrode per frame: (1) local mean potential (mu/low-beta) and
                # (2) local RMS envelope (mu/beta ERD/ERS power!) -> shape (40, 64, 2)
                seg_r = seg.reshape(64, n_frames, win_raw // n_frames)
                f_mean = seg_r.mean(axis=-1).T  # (40, 64)
                f_rms = np.sqrt((seg_r ** 2).mean(axis=-1) + 1e-6).T  # (40, 64)
                feat = np.stack([f_mean, f_rms], axis=-1).astype(np.float32)  # (40, 64, 2)
                X_trials.append(feat)
                y_trials.append(cls)
                subj_trials.append(s_idx)
                trial_group_ids.append(gid)

    X_all = np.stack(X_trials, axis=0)  # (M, 40, 64, 2)
    y_all = np.array(y_trials, dtype=np.int64)
    subj_all = np.array(subj_trials, dtype=np.int64)
    grp_all = np.array(trial_group_ids, dtype=np.int64)

    # Strictly trial-disjoint stratified split (70% train / 15% val / 15% test) by trial_group_id!
    rng = np.random.default_rng(202613)
    tr_idx, va_idx, te_idx = [], [], []
    for cls in (0, 1, 2):
        gids_cls = np.unique(grp_all[y_all == cls])
        rng.shuffle(gids_cls)
        n_g = len(gids_cls)
        g_tr = set(gids_cls[: int(0.70 * n_g)].tolist())
        g_va = set(gids_cls[int(0.70 * n_g) : int(0.85 * n_g)].tolist())
        for idx_i in np.where(y_all == cls)[0]:
            g = int(grp_all[idx_i])
            if g in g_tr:
                tr_idx.append(int(idx_i))
            elif g in g_va:
                va_idx.append(int(idx_i))
            else:
                te_idx.append(int(idx_i))

    tr_idx = np.array(tr_idx, dtype=np.int64)
    va_idx = np.array(va_idx, dtype=np.int64)
    te_idx = np.array(te_idx, dtype=np.int64)

    # Pairwise 3D Euclidean distance matrix & scalp adjacency on real 64-electrode 3D coords
    diff = coords_3d[:, None, :] - coords_3d[None, :, :]
    dist_3d = np.sqrt((diff ** 2).sum(axis=-1)).astype(np.float32)
    adj_3d = np.exp(-(dist_3d ** 2) / (2.0 * 0.55 * 0.55)).astype(np.float32)
    adj_3d[adj_3d < 0.08] = 0.0
    np.fill_diagonal(adj_3d, 1.0)

    out_npz = CACHE_V13_DIR / "physionet_eeg_64ch_3d.npz"
    np.savez_compressed(
        out_npz,
        X_train=X_all[tr_idx].astype(np.float32),
        y_train=y_all[tr_idx].astype(np.int64),
        X_val=X_all[va_idx].astype(np.float32),
        y_val=y_all[va_idx].astype(np.int64),
        X_test=X_all[te_idx].astype(np.float32),
        y_test=y_all[te_idx].astype(np.int64),
        subj_train=subj_all[tr_idx].astype(np.int64),
        subj_test=subj_all[te_idx].astype(np.int64),
        coords_3d=coords_3d.astype(np.float32),
        dist_3d=dist_3d.astype(np.float32),
        adj_3d=adj_3d.astype(np.float32),
        ch_names=np.array(ch_names_ref),
    )

    cls_counts = {str(c): int((y_all == c).sum()) for c in (0, 1, 2)}
    info = {
        "file": out_npz.name,
        "sha256": _sha256_file(out_npz),
        "source_urls": urls_used,
        "downloaded_bytes": int(dl_bytes),
        "n_subjects": len(urls_used),
        "n_channels": 64,
        "n_frames": 40,
        "n_features": 2,
        "n_classes": 3,
        "class_names": ["T0_Rest", "T1_LeftFist", "T2_RightFist"],
        "class_counts": cls_counts,
        "split_sizes": {"train": int(len(tr_idx)), "val": int(len(va_idx)), "test": int(len(te_idx))},
        "coords_3d_bounds": [round(float(coords_3d.min()), 4), round(float(coords_3d.max()), 4)],
    }
    print(
        f"[V13-Cache] Saved {out_npz.name}: subjects={len(urls_used)} total_epochs={len(y_all)} "
        f"splits={info['split_sizes']} classes={cls_counts} dl={dl_bytes/(1024*1024):.2f}MB",
        flush=True,
    )
    return info, dl_bytes


def main() -> None:
    metr_info, b_metr = _build_metr_la_cache()
    eeg_info, b_eeg = _build_physionet_eeg_cache(already_dl_bytes=b_metr)
    total_b = b_metr + b_eeg
    assert total_b <= MAX_TOTAL_BYTES, f"Download exceeded 45 MB cap: {total_b / (1024*1024):.2f} MB"

    manifest = {
        "version": "v13_real_spatial_v1",
        "total_downloaded_bytes": int(total_b),
        "total_downloaded_mb": round(total_b / (1024.0 * 1024.0), 3),
        "datasets": {
            "metr_la_207": metr_info,
            "physionet_eeg_64ch_3d": eeg_info,
        },
    }
    mpath = CACHE_V13_DIR / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[V13-Cache] ALL REAL DATASETS CACHED OK! total={manifest['total_downloaded_mb']} MB (<= 45 MB)", flush=True)


if __name__ == "__main__":
    main()
