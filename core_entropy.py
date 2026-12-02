"""Modul perhitungan matematika & pengolahan citra untuk deteksi anomali tekstur.

Mengimplementasikan preprocessing citra, perhitungan Shannon Entropy global,
ekstraksi fitur Gray-Level Co-occurrence Matrix (GLCM) termasuk GLCM Entropy
manual, peta panas entropi lokal (Local Entropy Heatmap), kalibrasi statistik
otomatis dari data `train/good`, serta evaluasi batch pada folder `test/`.
"""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any, Callable, Optional

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from skimage.filters.rank import entropy as rank_entropy
from skimage.morphology import disk

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
GLCM_ANGLES = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]


DEFAULT_GDRIVE_FOLDER_URL = (
    "https://drive.google.com/drive/folders/1gIj9eoyaPwA-5SMlSttzxAfBxWJiJGfd?usp=sharing"
)


def _is_valid_grid_dir(path: Path) -> bool:
    """Return True if path contains both `train/good` and `test` directories."""
    return (path / "train" / "good").is_dir() and (path / "test").is_dir()


def _normalize_downloaded_dataset(target_path: Path) -> None:
    """Flatten nested subfolder structures (e.g. Dataset/grid/grid/...) into target_path."""
    if _is_valid_grid_dir(target_path):
        return

    candidates = [
        p.parent
        for p in sorted(target_path.rglob("train"))
        if p.is_dir() and (p / "good").is_dir() and (p.parent / "test").is_dir()
    ]
    if not candidates:
        return

    nested_root = min(candidates, key=lambda p: len(p.parts))
    if nested_root == target_path:
        return

    for child in list(nested_root.iterdir()):
        dest_child = target_path / child.name
        if dest_child.exists():
            if dest_child.is_dir():
                shutil.rmtree(dest_child)
            else:
                dest_child.unlink()
        shutil.move(str(child), str(dest_child))

    # Remove empty intermediate directories created by nested folder download
    curr = nested_root
    while curr != target_path and curr.exists():
        parent = curr.parent
        try:
            curr.rmdir()
        except OSError:
            break
        curr = parent


def ensure_dataset_from_gdrive(
    folder_url: str = DEFAULT_GDRIVE_FOLDER_URL,
    target_dir: str | Path = "Dataset/grid",
) -> Path:
    """Download MVTec `grid` dataset from public Google Drive folder if missing."""
    target_path = Path(target_dir)
    if _is_valid_grid_dir(target_path):
        return target_path

    alt_parts = list(target_path.parts)
    if alt_parts and alt_parts[0].lower() == "dataset":
        for first_part in ("Dataset", "dataset"):
            alt_path = Path(first_part, *alt_parts[1:])
            if _is_valid_grid_dir(alt_path):
                return alt_path

    import gdown

    target_path.mkdir(parents=True, exist_ok=True)
    gdown.download_folder(
        url=folder_url,
        output=str(target_path),
        quiet=False,
        use_cookies=False,
        remaining_ok=True,
    )
    _normalize_downloaded_dataset(target_path)
    return target_path


def resolve_dataset_dir(dataset_path: str | Path) -> Path:
    """Ensure dataset is downloaded from Google Drive and resolve Dataset/grid path."""
    ensure_dataset_from_gdrive()

    candidate = Path(dataset_path)
    if candidate.exists():
        return candidate

    alt_parts = list(candidate.parts)
    if alt_parts and alt_parts[0].lower() == "dataset":
        for first_part in ("Dataset", "dataset"):
            alt_candidate = Path(first_part, *alt_parts[1:])
            if alt_candidate.exists():
                return alt_candidate
    return candidate


def load_image_from_path(image_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load an image from disk and return (display_rgb, raw_image)."""
    path = Path(image_path)
    data = np.fromfile(str(path), dtype=np.uint8)
    raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Gagal membaca file citra: {path}")

    display_rgb = to_display_rgb(raw)
    return display_rgb, raw


def load_image_from_bytes(file_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Decode uploaded image bytes and return (display_rgb, raw_image)."""
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    raw = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError("Gagal mendekode file citra yang diunggah.")

    display_rgb = to_display_rgb(raw)
    return display_rgb, raw


def to_display_rgb(image: np.ndarray) -> np.ndarray:
    """Convert raw OpenCV image (Gray, BGR, or BGRA) to RGB for display."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a 2D, 3-channel BGR, or 4-channel BGRA image to 2D grayscale."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image[:, :, 0]


def preprocess_image(
    image: np.ndarray,
    target_size: tuple[int, int] = (512, 512),
    blur_ksize: tuple[int, int] = (3, 3),
    blur_sigma: float = 0.5,
) -> np.ndarray:
    """Preprocess image: grayscale conversion, resize 512x512, normalize 0-255, Gaussian filter."""
    gray = to_grayscale(image)
    resized = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)

    if np.ptp(resized) > 0:
        normalized = cv2.normalize(resized, None, 0, 255, cv2.NORM_MINMAX)
    else:
        normalized = np.zeros_like(resized, dtype=np.uint8)
    normalized_u8 = normalized.astype(np.uint8)

    filtered = cv2.GaussianBlur(normalized_u8, blur_ksize, sigmaX=blur_sigma)
    return filtered.astype(np.uint8)


def compute_shannon_entropy(
    gray_img: np.ndarray,
    return_probs: bool = False,
) -> float | tuple[float, np.ndarray]:
    """Compute global Shannon Entropy H = -sum(p(i) * log2(p(i))) from 256-bin histogram."""
    hist = np.bincount(gray_img.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    total_pixels = hist.sum()
    if total_pixels == 0:
        probs = np.zeros(256, dtype=np.float64)
        return (0.0, probs) if return_probs else 0.0
    probs = hist / total_pixels
    nonzero_probs = probs[probs > 0.0]
    entropy_val = float(-np.sum(nonzero_probs * np.log2(nonzero_probs)))
    return (entropy_val, probs) if return_probs else entropy_val


def compute_glcm_features(
    gray_img: np.ndarray,
    levels: int = 64,
    distances: Optional[list[int]] = None,
    angles: Optional[list[float]] = None,
) -> dict[str, Any]:
    """Compute GLCM (d=1, angles=[0, 45, 90, 135 deg], 64 levels), features, and mean 2D matrix."""
    if distances is None:
        distances = [1]
    if angles is None:
        angles = GLCM_ANGLES

    # Quantize 0-255 intensity into [0, levels - 1]
    bin_width = 256.0 / float(levels)
    quantized = np.floor(gray_img.astype(np.float64) / bin_width).astype(np.uint8)
    quantized = np.clip(quantized, 0, levels - 1)

    glcm = graycomatrix(
        quantized,
        distances=distances,
        angles=angles,
        levels=levels,
        symmetric=True,
        normed=True,
    )

    # Manual GLCM Entropy across distances and angles: H_GLCM = -sum(P(i,j) * log2(P(i,j)))
    angle_entropies: list[float] = []
    for d_idx in range(glcm.shape[2]):
        for a_idx in range(glcm.shape[3]):
            prob_matrix = glcm[:, :, d_idx, a_idx]
            nonzero = prob_matrix[prob_matrix > 0.0]
            h_val = -np.sum(nonzero * np.log2(nonzero))
            angle_entropies.append(float(h_val))

    glcm_entropy = float(np.mean(angle_entropies))
    contrast = float(np.mean(graycoprops(glcm, "contrast")))
    homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))
    energy = float(np.mean(graycoprops(glcm, "energy")))
    glcm_matrix_2d = np.mean(glcm, axis=(2, 3)).astype(np.float64)

    return {
        "glcm_entropy": glcm_entropy,
        "contrast": contrast,
        "homogeneity": homogeneity,
        "energy": energy,
        "glcm_matrix_2d": glcm_matrix_2d,
    }


def compute_local_entropy_heatmap(gray_img: np.ndarray, radius: int = 7) -> np.ndarray:
    """Compute local Shannon entropy map using a circular sliding window (disk radius 7)."""
    selem = disk(radius)
    local_ent = rank_entropy(gray_img.astype(np.uint8), selem)
    return local_ent.astype(np.float64)


def _extract_preprocessed_and_distributions(
    image: np.ndarray,
    radius: int = 7,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], np.ndarray, np.ndarray]:
    """Preprocess image, compute local entropy heatmap, scalar features, and 1D/2D distributions."""
    preprocessed = preprocess_image(image)
    shannon_h, probs = compute_shannon_entropy(preprocessed, return_probs=True)
    glcm_feats = compute_glcm_features(preprocessed, levels=64)
    heatmap = compute_local_entropy_heatmap(preprocessed, radius=radius)
    max_local_entropy = float(np.max(heatmap))

    features: dict[str, float] = {
        "shannon_entropy": float(shannon_h),
        "glcm_entropy": float(glcm_feats["glcm_entropy"]),
        "max_local_entropy": max_local_entropy,
        "contrast": float(glcm_feats["contrast"]),
        "homogeneity": float(glcm_feats["homogeneity"]),
        "energy": float(glcm_feats["energy"]),
    }
    return preprocessed, heatmap, features, probs, glcm_feats["glcm_matrix_2d"]


def extract_scalar_features(image: np.ndarray, radius: int = 7) -> tuple[np.ndarray, dict[str, float]]:
    """Preprocess image and extract Shannon Entropy, GLCM, and max_local_entropy features."""
    preprocessed, _, features, _, _ = _extract_preprocessed_and_distributions(image, radius=radius)
    return preprocessed, features


def analyze_image(image: np.ndarray, radius: int = 7) -> dict:
    """Run full mathematical pipeline including Local Entropy Heatmap and probability matrices."""
    preprocessed, heatmap, features, probs, glcm_matrix_2d = _extract_preprocessed_and_distributions(
        image,
        radius=radius,
    )
    return {
        "preprocessed": preprocessed,
        "heatmap": heatmap,
        "features": features,
        "probs": probs,
        "glcm_matrix_2d": glcm_matrix_2d,
    }


def _collect_image_files(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def calibrate_from_train_good(
    dataset_dir: str | Path,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> dict:
    """Calibrate mean & std of GLCM Entropy and Shannon Entropy from `train/good`."""
    root = resolve_dataset_dir(dataset_dir)
    train_good_dir = root / "train" / "good"
    image_files = _collect_image_files(train_good_dir)
    if not image_files:
        raise FileNotFoundError(
            f"Tidak ditemukan citra pada folder kalibrasi: {train_good_dir}"
        )

    shannon_vals: list[float] = []
    glcm_vals: list[float] = []
    max_local_vals: list[float] = []
    contrast_vals: list[float] = []
    homogeneity_vals: list[float] = []
    energy_vals: list[float] = []

    total = len(image_files)
    for idx, img_path in enumerate(image_files, start=1):
        _, raw = load_image_from_path(img_path)
        _, feats = extract_scalar_features(raw)
        shannon_vals.append(feats["shannon_entropy"])
        glcm_vals.append(feats["glcm_entropy"])
        max_local_vals.append(feats["max_local_entropy"])
        contrast_vals.append(feats["contrast"])
        homogeneity_vals.append(feats["homogeneity"])
        energy_vals.append(feats["energy"])
        if progress_callback is not None:
            progress_callback(idx, total)

    def _stats(values: list[float]) -> dict[str, float]:
        arr = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    return {
        "dataset_dir": str(root),
        "sample_count": total,
        "shannon_entropy": _stats(shannon_vals),
        "glcm_entropy": _stats(glcm_vals),
        "max_local_entropy": _stats(max_local_vals),
        "contrast": _stats(contrast_vals),
        "homogeneity": _stats(homogeneity_vals),
        "energy": _stats(energy_vals),
        "glcm_values": glcm_vals,
        "shannon_values": shannon_vals,
        "max_local_values": max_local_vals,
    }


def compute_thresholds(calibration: dict, k: float) -> dict[str, dict[str, float]]:
    """Compute statistical normal bounds (Mean +/- k * Std) for calibrated entropy features."""
    thresholds: dict[str, dict[str, float]] = {}
    for metric in ("glcm_entropy", "shannon_entropy", "max_local_entropy"):
        if metric not in calibration:
            continue
        mean = calibration[metric]["mean"]
        std = calibration[metric]["std"]
        thresholds[metric] = {
            "mean": mean,
            "std": std,
            "lower": mean - k * std,
            "upper": mean + k * std,
        }
    return thresholds


def evaluate_alarm(
    features: dict[str, float],
    calibration: dict,
    k: float,
    mode: str = "glcm_and_shannon",
) -> dict:
    """Determine NORMAL vs ANOMALI (ALARM AKTIF) using Mean +/- k * Std thresholds."""
    thresholds = compute_thresholds(calibration, k)

    glcm_val = features["glcm_entropy"]
    glcm_bounds = thresholds["glcm_entropy"]
    glcm_out = (glcm_val < glcm_bounds["lower"]) or (glcm_val > glcm_bounds["upper"])

    shannon_val = features["shannon_entropy"]
    shannon_bounds = thresholds["shannon_entropy"]
    shannon_out = (shannon_val < shannon_bounds["lower"]) or (
        shannon_val > shannon_bounds["upper"]
    )

    max_local_out = False
    if "max_local_entropy" in thresholds and "max_local_entropy" in features:
        max_local_val = features["max_local_entropy"]
        max_local_bounds = thresholds["max_local_entropy"]
        max_local_out = (max_local_val < max_local_bounds["lower"]) or (
            max_local_val > max_local_bounds["upper"]
        )

    reasons: list[str] = []
    if mode == "glcm":
        is_anomaly = glcm_out
        if glcm_out:
            reasons.append("GLCM Entropy melewati batas ambang")
    elif mode == "shannon":
        is_anomaly = shannon_out
        if shannon_out:
            reasons.append("Shannon Entropy melewati batas ambang")
    elif mode == "max_local":
        is_anomaly = max_local_out
        if max_local_out:
            reasons.append("Max Local Entropy melewati batas ambang")
    else:
        is_anomaly = glcm_out or shannon_out or max_local_out
        if glcm_out:
            reasons.append("GLCM Entropy melewati batas ambang")
        if shannon_out:
            reasons.append("Shannon Entropy melewati batas ambang")
        if max_local_out:
            reasons.append("Max Local Entropy melewati batas ambang")

    status_label = "ANOMALI (ALARM AKTIF)" if is_anomaly else "NORMAL"
    return {
        "is_anomaly": bool(is_anomaly),
        "status_label": status_label,
        "glcm_out_of_bounds": bool(glcm_out),
        "shannon_out_of_bounds": bool(shannon_out),
        "max_local_out_of_bounds": bool(max_local_out),
        "reasons": reasons,
        "thresholds": thresholds,
    }


def find_ground_truth_mask(
    dataset_dir: str | Path,
    class_name: str,
    image_path: str | Path,
) -> Optional[Path]:
    """Locate corresponding mask in `ground_truth/<class_name>/` for a test image."""
    if class_name == "good":
        return None
    root = resolve_dataset_dir(dataset_dir)
    gt_class_dir = root / "ground_truth" / class_name
    if not gt_class_dir.exists():
        return None

    stem = Path(image_path).stem
    for suffix in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        for candidate_name in (f"{stem}_mask{suffix}", f"{stem}{suffix}"):
            candidate = gt_class_dir / candidate_name
            if candidate.exists():
                return candidate
    return None


def list_test_samples(dataset_dir: str | Path) -> list[dict]:
    """List all test images across subclasses with true label and optional mask path."""
    root = resolve_dataset_dir(dataset_dir)
    test_dir = root / "test"
    if not test_dir.exists():
        return []

    samples: list[dict] = []
    class_dirs = sorted(d for d in test_dir.iterdir() if d.is_dir())
    for class_dir in class_dirs:
        class_name = class_dir.name
        true_binary = "good" if class_name == "good" else "anomaly"
        for img_path in _collect_image_files(class_dir):
            mask_path = find_ground_truth_mask(root, class_name, img_path)
            samples.append(
                {
                    "class_name": class_name,
                    "true_binary": true_binary,
                    "filename": img_path.name,
                    "relative_name": f"{class_name}/{img_path.name}",
                    "image_path": str(img_path),
                    "mask_path": str(mask_path) if mask_path is not None else None,
                }
            )
    return samples


def compute_binary_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
) -> dict:
    """Compute Confusion Matrix [[TN, FP], [FN, TP]], Accuracy, Precision, Recall, F1."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)

    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "confusion_matrix": np.array([[tn, fp], [fn, tp]], dtype=int),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "total": total,
    }


def evaluate_batch_test(
    dataset_dir: str | Path,
    calibration: dict,
    k: float,
    mode: str = "glcm_and_shannon",
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> dict:
    """Run batch evaluation on all images under `<dataset_dir>/test/`."""
    samples = list_test_samples(dataset_dir)
    if not samples:
        raise FileNotFoundError(
            f"Tidak ditemukan citra uji pada folder: {resolve_dataset_dir(dataset_dir) / 'test'}"
        )

    records: list[dict] = []
    y_true: list[int] = []
    y_pred: list[int] = []

    total = len(samples)
    for idx, sample in enumerate(samples, start=1):
        _, raw = load_image_from_path(sample["image_path"])
        _, feats = extract_scalar_features(raw)
        alarm = evaluate_alarm(feats, calibration, k=k, mode=mode)

        true_is_anomaly = 0 if sample["true_binary"] == "good" else 1
        pred_is_anomaly = 1 if alarm["is_anomaly"] else 0

        y_true.append(true_is_anomaly)
        y_pred.append(pred_is_anomaly)

        records.append(
            {
                "File": sample["relative_name"],
                "Kelas Asli": sample["class_name"],
                "Label Aktual": sample["true_binary"],
                "Prediksi": "anomaly" if pred_is_anomaly == 1 else "good",
                "Status Alarm": alarm["status_label"],
                "Shannon Entropy": round(feats["shannon_entropy"], 6),
                "GLCM Entropy": round(feats["glcm_entropy"], 6),
                "Max Local Entropy": round(feats["max_local_entropy"], 6),
                "Contrast": round(feats["contrast"], 6),
                "Homogeneity": round(feats["homogeneity"], 6),
                "Energy": round(feats["energy"], 6),
                "Benar": true_is_anomaly == pred_is_anomaly,
            }
        )
        if progress_callback is not None:
            progress_callback(idx, total)

    metrics = compute_binary_classification_metrics(y_true, y_pred)
    results_df = pd.DataFrame(records)
    return {
        "results_df": results_df,
        "metrics": metrics,
    }
