"""
Phase 0-A: Download, validate, and freeze all real datasets for TNN V5 (Part VIII, Exp 37-41)
into `data/v5_cache/` with `manifest.json` (counts, shapes, SHA256).

Datasets:
  (a) WikiText-2 (wikitext-2-raw-v1): raw UTF-8 text splits + fast byte-level uint8 .npz
  (b) UCI-HAR (raw Inertial Signals, 9 channels x T=128, 6 classes): uci_har_9ch_128.npz
  (c) ECG5000 (T=140, 1 channel, 5 classes, stratified train/val/test): ecg5000_140.npz
"""
import argparse
import hashlib
import io
import json
import os
import sys
import tempfile
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
CACHE_DIR = REPO_ROOT / "data" / "v5_cache"
MANIFEST_PATH = CACHE_DIR / "manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_bytes(urls: List[str], timeout: int = 90) -> Tuple[bytes, str]:
    last_err = None
    headers = {"User-Agent": "Mozilla/5.0 (Translate-Neural-Network/V5 Dataset Prep)"}
    for url in urls:
        try:
            print(f"  [DL] Trying {url}", flush=True)
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) > 1024:
                print(f"  [DL] OK ({len(data) / (1024 * 1024):.2f} MB) from {url}", flush=True)
                return data, url
        except Exception as exc:
            last_err = exc
            print(f"  [DL] Failed {url}: {exc}", flush=True)
    raise RuntimeError(f"All download URLs failed. Last error: {last_err}")


def prepare_wikitext2() -> Dict[str, Any]:
    print("[1/3] Preparing WikiText-2 (wikitext-2-raw-v1)...", flush=True)
    from datasets import load_dataset

    ds = None
    source_used = ""
    for repo_name in ["Salesforce/wikitext", "wikitext"]:
        try:
            ds = load_dataset(repo_name, "wikitext-2-raw-v1")
            source_used = f"huggingface:{repo_name}/wikitext-2-raw-v1"
            break
        except Exception as exc:
            print(f"  [WT2] load_dataset({repo_name}) failed: {exc}", flush=True)
    if ds is None:
        raise RuntimeError("Could not load WikiText-2 from HuggingFace datasets.")

    split_map = {"train": "train", "val": "validation", "test": "test"}
    texts: Dict[str, str] = {}
    byte_arrays: Dict[str, np.ndarray] = {}
    files_info: Dict[str, Any] = {}

    for short, hf_split in split_map.items():
        lines = [ln for ln in ds[hf_split]["text"] if isinstance(ln, str)]
        raw_text = "\n".join(lines)
        txt_path = CACHE_DIR / f"wikitext2_{short}.txt"
        txt_path.write_text(raw_text, encoding="utf-8")
        raw_bytes = raw_text.encode("utf-8")
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).copy()
        texts[short] = raw_text
        byte_arrays[short] = arr
        files_info[txt_path.name] = {
            "bytes": int(txt_path.stat().st_size),
            "n_lines": int(len(lines)),
            "n_utf8_bytes": int(arr.size),
            "sha256": sha256_file(txt_path),
        }

    npz_path = CACHE_DIR / "wikitext2_bytes.npz"
    np.savez_compressed(
        npz_path,
        train=byte_arrays["train"],
        val=byte_arrays["val"],
        test=byte_arrays["test"],
    )
    files_info[npz_path.name] = {
        "bytes": int(npz_path.stat().st_size),
        "shapes": {k: list(v.shape) for k, v in byte_arrays.items()},
        "dtype": "uint8",
        "sha256": sha256_file(npz_path),
    }
    print(
        f"  [WT2] Saved train={byte_arrays['train'].size:,}B, val={byte_arrays['val'].size:,}B, "
        f"test={byte_arrays['test'].size:,}B",
        flush=True,
    )
    return {"source": source_used, "files": files_info}


def _extract_uci_har_from_zip(raw_zip: bytes) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    zf = zipfile.ZipFile(io.BytesIO(raw_zip))
    names = zf.namelist()
    # Handle nested "UCI HAR Dataset.zip" inside UCI public archive
    nested = [n for n in names if n.lower().endswith("uci har dataset.zip")]
    if nested:
        inner_bytes = zf.read(nested[0])
        zf = zipfile.ZipFile(io.BytesIO(inner_bytes))
        names = zf.namelist()

    def _find(suffix: str) -> str:
        suf = suffix.lower()
        for n in names:
            if n.lower().endswith(suf) and "__macosx" not in n.lower():
                return n
        raise FileNotFoundError(f"Could not find {suffix} in UCI-HAR archive")

    channels = [
        "body_acc_x", "body_acc_y", "body_acc_z",
        "body_gyro_x", "body_gyro_y", "body_gyro_z",
        "total_acc_x", "total_acc_y", "total_acc_z",
    ]

    def _load_split(split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mats = []
        for ch in channels:
            member = _find(f"{split}/Inertial Signals/{ch}_{split}.txt")
            with zf.open(member) as f:
                arr = np.loadtxt(f, dtype=np.float32)
            mats.append(arr)  # (N, 128)
        X = np.stack(mats, axis=-1).astype(np.float32)  # (N, 128, 9)
        with zf.open(_find(f"{split}/y_{split}.txt")) as f:
            y = np.loadtxt(f, dtype=np.int64) - 1  # 0..5
        with zf.open(_find(f"{split}/subject_{split}.txt")) as f:
            subj = np.loadtxt(f, dtype=np.int64)
        return X, y, subj

    X_tr, y_tr, s_tr = _load_split("train")
    X_te, y_te, s_te = _load_split("test")
    return X_tr, y_tr, s_tr, X_te, y_te, s_te


def prepare_uci_har() -> Dict[str, Any]:
    print("[2/3] Preparing UCI-HAR (raw Inertial Signals 9ch x T=128, 6 classes)...", flush=True)
    urls = [
        "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
    ]
    raw_zip, src_url = download_bytes(urls, timeout=120)
    X_tr_full, y_tr_full, s_tr_full, X_te, y_te, s_te = _extract_uci_har_from_zip(raw_zip)

    # Subject-disjoint validation split (4 subjects held out from 21 train subjects ~19%)
    uniq_subjs = sorted(set(int(s) for s in s_tr_full))
    val_subjs = set(uniq_subjs[-4:])
    val_mask = np.isin(s_tr_full, list(val_subjs))
    tr_mask = ~val_mask

    X_tr, y_tr, s_tr = X_tr_full[tr_mask], y_tr_full[tr_mask], s_tr_full[tr_mask]
    X_va, y_va, s_va = X_tr_full[val_mask], y_tr_full[val_mask], s_tr_full[val_mask]

    # Per-channel standardization statistics fitted strictly on X_tr
    ch_mean = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    ch_std = (X_tr.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)

    npz_path = CACHE_DIR / "uci_har_9ch_128.npz"
    np.savez_compressed(
        npz_path,
        X_train=X_tr,
        y_train=y_tr,
        subj_train=s_tr,
        X_val=X_va,
        y_val=y_va,
        subj_val=s_va,
        X_test=X_te,
        y_test=y_te,
        subj_test=s_te,
        ch_mean=ch_mean,
        ch_std=ch_std,
        channel_names=np.array([
            "body_acc_x", "body_acc_y", "body_acc_z",
            "body_gyro_x", "body_gyro_y", "body_gyro_z",
            "total_acc_x", "total_acc_y", "total_acc_z",
        ]),
        class_names=np.array([
            "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
            "SITTING", "STANDING", "LAYING",
        ]),
    )
    print(
        f"  [UCI-HAR] Saved train={X_tr.shape}, val={X_va.shape}, test={X_te.shape}, "
        f"classes={sorted(set(y_tr.tolist()))}",
        flush=True,
    )
    return {
        "source": src_url,
        "files": {
            npz_path.name: {
                "bytes": int(npz_path.stat().st_size),
                "shapes": {
                    "X_train": list(X_tr.shape),
                    "X_val": list(X_va.shape),
                    "X_test": list(X_te.shape),
                },
                "class_counts": {
                    "train": [int((y_tr == c).sum()) for c in range(6)],
                    "val": [int((y_va == c).sum()) for c in range(6)],
                    "test": [int((y_te == c).sum()) for c in range(6)],
                },
                "val_subjects": sorted(int(v) for v in val_subjs),
                "sha256": sha256_file(npz_path),
            }
        },
    }


def _parse_ts_or_arff_or_txt(zf: zipfile.ZipFile) -> Tuple[np.ndarray, np.ndarray]:
    names = zf.namelist()
    # Option 1: standard UCR TSV/TXT files ECG5000_TRAIN.txt & ECG5000_TEST.txt
    tr_txt = [n for n in names if n.lower().endswith("ecg5000_train.txt")]
    te_txt = [n for n in names if n.lower().endswith("ecg5000_test.txt")]
    if tr_txt and te_txt:
        with zf.open(tr_txt[0]) as f:
            d1 = np.loadtxt(f, dtype=np.float32)
        with zf.open(te_txt[0]) as f:
            d2 = np.loadtxt(f, dtype=np.float32)
        d = np.concatenate([d1, d2], axis=0)
        y = d[:, 0].astype(np.int64)
        X = d[:, 1:].astype(np.float32)
        return X, y

    # Option 2: ARFF files ECG5000_TRAIN.arff & ECG5000_TEST.arff
    from scipy.io import arff

    tr_arff = [n for n in names if n.lower().endswith("ecg5000_train.arff")]
    te_arff = [n for n in names if n.lower().endswith("ecg5000_test.arff")]
    if tr_arff and te_arff:
        xs, ys = [], []
        for fn in [tr_arff[0], te_arff[0]]:
            raw = zf.read(fn).decode("utf-8", errors="replace")
            data, _meta = arff.loadarff(io.StringIO(raw))
            cols = list(data.dtype.names)
            feat_cols = cols[:-1]
            tgt_col = cols[-1]
            mat = np.column_stack([data[c].astype(np.float32) for c in feat_cols])
            lbl = np.array([int(float(v.decode("utf-8") if isinstance(v, bytes) else v)) for v in data[tgt_col]], dtype=np.int64)
            xs.append(mat)
            ys.append(lbl)
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    # Option 3: .ts files
    tr_ts = [n for n in names if n.lower().endswith("ecg5000_train.ts")]
    te_ts = [n for n in names if n.lower().endswith("ecg5000_test.ts")]
    if tr_ts and te_ts:
        xs, ys = [], []
        for fn in [tr_ts[0], te_ts[0]]:
            raw = zf.read(fn).decode("utf-8", errors="replace")
            in_data = False
            for ln in raw.splitlines():
                s = ln.strip()
                if not s or s.startswith("#"):
                    continue
                if s.lower().startswith("@data"):
                    in_data = True
                    continue
                if not in_data:
                    continue
                parts = s.split(":")
                vals = [float(v) for v in parts[0].split(",")]
                lbl = int(float(parts[-1]))
                xs.append(vals)
                ys.append(lbl)
        return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)

    raise RuntimeError(f"Unrecognized ECG5000 zip layout: {names[:10]}")


def prepare_ecg5000() -> Dict[str, Any]:
    print("[3/3] Preparing ECG5000 (T=140, 1ch, 5 classes, stratified split)...", flush=True)
    X_all = None
    y_all = None
    source_used = ""

    # Attempt 1: timeseriesclassification.com official UCR/UEA archive (fast zip)
    try:
        raw_zip, src_url = download_bytes(
            [
                "https://www.timeseriesclassification.com/aeon-toolkit/ECG5000.zip",
                "https://www.timeseriesclassification.com/Downloads/ECG5000.zip",
            ],
            timeout=60,
        )
        X_all, y_all = _parse_ts_or_arff_or_txt(zipfile.ZipFile(io.BytesIO(raw_zip)))
        source_used = src_url
    except Exception as exc:
        print(f"  [ECG5000] UCR zip attempt failed: {exc}", flush=True)

    # Attempt 2: OpenML via scikit-learn fetch_openml
    if X_all is None:
        from sklearn.datasets import fetch_openml

        for kwargs in [{"data_id": 44792}, {"name": "ECG5000", "version": 1}]:
            try:
                print(f"  [ECG5000] Trying OpenML {kwargs}...", flush=True)
                bunch = fetch_openml(as_frame=False, parser="auto", **kwargs)
                X_all = np.asarray(bunch.data, dtype=np.float32)
                raw_y = bunch.target
                y_all = np.array([int(float(v)) for v in raw_y], dtype=np.int64)
                source_used = f"openml:{kwargs}"
                break
            except Exception as exc:
                print(f"  [ECG5000] OpenML {kwargs} failed: {exc}", flush=True)

    # Attempt 3: TensorFlow / Keras public mirror of ECG5000 csv (http://storage.googleapis.com/download.tensorflow.org/data/ecg.csv -> note that's binary; check first)
    if X_all is None:
        try:
            raw_csv, src_url = download_bytes(
                ["https://storage.googleapis.com/download.tensorflow.org/data/ecg.csv"],
                timeout=45,
            )
            arr = np.loadtxt(io.BytesIO(raw_csv), delimiter=",", dtype=np.float32)
            X_all = arr[:, :-1].astype(np.float32)
            y_all = arr[:, -1].astype(np.int64)
            source_used = src_url
        except Exception as exc:
            print(f"  [ECG5000] GCS ecg.csv fallback failed: {exc}", flush=True)

    if X_all is None or y_all is None:
        raise RuntimeError("Could not obtain ECG5000 from any remote source.")

    # Remap labels cleanly to 0..C-1 preserving order
    uniq = sorted(set(int(v) for v in y_all))
    remap = {old: idx for idx, old in enumerate(uniq)}
    y_mapped = np.array([remap[int(v)] for v in y_all], dtype=np.int64)
    n_classes = len(uniq)
    X_3d = X_all[:, :, None].astype(np.float32)  # (N, T, 1)

    # Stratified 60% train / 20% val / 20% test (deterministic seed=42)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=42)
    tr_idx, tmp_idx = next(sss1.split(X_3d, y_mapped))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    va_rel, te_rel = next(sss2.split(X_3d[tmp_idx], y_mapped[tmp_idx]))
    va_idx = tmp_idx[va_rel]
    te_idx = tmp_idx[te_rel]

    X_tr, y_tr = X_3d[tr_idx], y_mapped[tr_idx]
    X_va, y_va = X_3d[va_idx], y_mapped[va_idx]
    X_te, y_te = X_3d[te_idx], y_mapped[te_idx]

    ch_mean = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    ch_std = (X_tr.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)

    npz_path = CACHE_DIR / "ecg5000_140.npz"
    np.savez_compressed(
        npz_path,
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        X_test=X_te,
        y_test=y_te,
        ch_mean=ch_mean,
        ch_std=ch_std,
        n_classes=np.int64(n_classes),
        original_labels=np.array(uniq, dtype=np.int64),
    )
    print(
        f"  [ECG5000] Saved train={X_tr.shape}, val={X_va.shape}, test={X_te.shape}, "
        f"n_classes={n_classes}, train_counts={[int((y_tr == c).sum()) for c in range(n_classes)]}",
        flush=True,
    )
    return {
        "source": source_used,
        "n_classes": int(n_classes),
        "files": {
            npz_path.name: {
                "bytes": int(npz_path.stat().st_size),
                "shapes": {
                    "X_train": list(X_tr.shape),
                    "X_val": list(X_va.shape),
                    "X_test": list(X_te.shape),
                },
                "class_counts": {
                    "train": [int((y_tr == c).sum()) for c in range(n_classes)],
                    "val": [int((y_va == c).sum()) for c in range(n_classes)],
                    "test": [int((y_te == c).sum()) for c in range(n_classes)],
                },
                "sha256": sha256_file(npz_path),
            }
        },
    }


def verify_manifest() -> bool:
    if not MANIFEST_PATH.exists():
        print(f"[VERIFY] Missing {MANIFEST_PATH}", flush=True)
        return False
    m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for ds_name, info in m["datasets"].items():
        for fname, finfo in info["files"].items():
            p = CACHE_DIR / fname
            if not p.exists():
                print(f"[VERIFY] Missing {p}", flush=True)
                return False
            actual = sha256_file(p)
            if actual != finfo["sha256"]:
                print(f"[VERIFY] SHA256 mismatch on {fname}: {actual} != {finfo['sha256']}", flush=True)
                return False
    print("[VERIFY] ALL cached files in data/v5_cache/ passed SHA256 integrity check.", flush=True)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.assert_offline:
        from src.tnn_v8.stats_v8 import enable_offline_guard
        enable_offline_guard()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if args.verify_only:
        raise SystemExit(0 if verify_manifest() else 1)

    if (not args.force) and MANIFEST_PATH.exists() and verify_manifest():
        print("[Phase 0-A] Cache already present and verified. Use --force to re-download.", flush=True)
        return

    wt2 = prepare_wikitext2()
    har = prepare_uci_har()
    ecg = prepare_ecg5000()

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "cache_dir": "data/v5_cache",
        "datasets": {
            "wikitext2": wt2,
            "uci_har": har,
            "ecg5000": ecg,
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    assert verify_manifest()
    print(f"[Phase 0-A] Complete. Manifest written to {MANIFEST_PATH}", flush=True)


if __name__ == "__main__":
    main()
