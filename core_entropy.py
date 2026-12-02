"""Modul perhitungan matematika & pengolahan citra untuk deteksi anomali tekstur.

Mengimplementasikan preprocessing citra, perhitungan Shannon Entropy global,
ekstraksi fitur Gray-Level Co-occurrence Matrix (GLCM) termasuk GLCM Entropy
manual, peta panas entropi lokal (Local Entropy Heatmap), kalibrasi statistik
otomatis dari data `train/good`, serta evaluasi batch pada folder `test/`.
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path
import re
import shutil
import time
import tempfile
import zipfile
from typing import Any, Callable, Optional

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from skimage.filters.rank import entropy as rank_entropy
from skimage.morphology import disk

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
GLCM_ANGLES = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]


# Folder dataset publik di Google Drive. Bisa diganti tanpa mengubah kode lewat
# environment variable / Streamlit secret bernama GDRIVE_URL.
# Boleh berupa link FOLDER (.../drive/folders/<id>) atau link FILE ZIP (.../file/d/<id>/view).
DEFAULT_GDRIVE_URL = (
    "https://drive.google.com/drive/folders/1gIj9eoyaPwA-5SMlSttzxAfBxWJiJGfd?usp=sharing"
)
# Kompatibilitas dengan kode lama.
DEFAULT_GDRIVE_FOLDER_URL = DEFAULT_GDRIVE_URL

# Folder proyek (lokasi file ini). Dipakai agar path relatif seperti "Dataset/grid"
# tetap benar meskipun Streamlit dijalankan dari working directory lain.
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = PROJECT_DIR / "Dataset" / "grid"

<<<<<<< HEAD
# Percobaan ulang unduhan folder saat dibatasi Google Drive.
FOLDER_DOWNLOAD_ATTEMPTS = 3
FOLDER_RETRY_DELAY_SEC = 20

=======
>>>>>>> 666113e908e357d46879188e0e939e985fa55065

def get_gdrive_url() -> str:
    """Ambil URL Google Drive dari env var GDRIVE_URL, atau pakai default."""
    return os.environ.get("GDRIVE_URL", "").strip() or DEFAULT_GDRIVE_URL


def _is_valid_grid_dir(path: Path) -> bool:
    """Return True if path contains both `train/good` and `test` directories."""
    return (path / "train" / "good").is_dir() and (path / "test").is_dir()


def _find_grid_root(search_dir: Path) -> Optional[Path]:
    """Cari folder (paling dangkal) yang berisi `train/good` dan `test`."""
    if _is_valid_grid_dir(search_dir):
        return search_dir
    candidates = [
        p.parent
        for p in search_dir.rglob("train")
        if p.is_dir()
        and "__MACOSX" not in p.parts
        and (p / "good").is_dir()
        and (p.parent / "test").is_dir()
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda p: len(p.parts))
<<<<<<< HEAD


def _extract_drive_id(url: str) -> Optional[str]:
    """Ambil ID file/folder dari berbagai format link Google Drive."""
    for pattern in (r"/folders/([\w-]+)", r"/file/d/([\w-]+)", r"[?&]id=([\w-]+)"):
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    if re.fullmatch(r"[\w-]{20,}", url):
        return url
    return None


def _call_with_supported_kwargs(func: Callable, **kwargs: Any) -> Any:
    """Panggil fungsi gdown hanya dengan argumen yang didukung versi terpasang.

    gdown 6.x menghapus beberapa argumen (mis. `remaining_ok`, `fuzzy`) sehingga
    pemanggilan dengan argumen lama memicu TypeError.
    """
    params = inspect.signature(func).parameters
    accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    supported = kwargs if accepts_any else {k: v for k, v in kwargs.items() if k in params}
    return func(**supported)


def _download_from_gdrive(url: str, download_dir: Path) -> None:
    """Unduh isi folder Google Drive, atau satu file ZIP lalu ekstrak, ke download_dir."""
    import gdown

    drive_id = _extract_drive_id(url)
    if drive_id is None:
        raise ValueError(f"Link Google Drive tidak dikenali: {url}")

    if "/folders/" in url:
        # Google Drive membatasi banyaknya unduhan file satu per satu dari IP yang sama
        # (pesan gdown: "Cannot retrieve the public link ... or have had many accesses").
        # Karena itu: file yang sudah selesai dilewati (resume) dan file yang gagal
        # dicoba lagi setelah jeda.
        last_error: Optional[Exception] = None
        for attempt in range(1, FOLDER_DOWNLOAD_ATTEMPTS + 1):
            try:
                result = _call_with_supported_kwargs(
                    gdown.download_folder,
                    id=drive_id,
                    output=str(download_dir),
                    quiet=False,
                    use_cookies=False,
                    remaining_ok=True,  # hanya dipakai jika gdown < 6
                    resume=True,  # lewati file yang sudah terunduh
                    retries=3,  # hanya dipakai jika gdown >= 6
                )
                if result:
                    return
                last_error = RuntimeError("gdown tidak mengembalikan file apa pun.")
            except Exception as exc:  # gdown.exceptions.DownloadError, dll.
                last_error = exc
            if attempt < FOLDER_DOWNLOAD_ATTEMPTS:
                time.sleep(FOLDER_RETRY_DELAY_SEC * attempt)

        n_done = sum(1 for p in download_dir.rglob("*") if p.is_file())
        raise RuntimeError(
            f"Google Drive membatasi unduhan (sudah {n_done} file terunduh, sisanya gagal). "
            "File yang sudah terunduh disimpan, jadi klik 'Coba unduh ulang' beberapa menit "
            "lagi untuk melanjutkan. Solusi permanen: unggah dataset sebagai SATU file ZIP "
            "dan pakai link file tersebut (lihat README). "
            f"Detail: {str(last_error)[:300]}"
        )

=======


def _extract_drive_id(url: str) -> Optional[str]:
    """Ambil ID file/folder dari berbagai format link Google Drive."""
    for pattern in (r"/folders/([\w-]+)", r"/file/d/([\w-]+)", r"[?&]id=([\w-]+)"):
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    if re.fullmatch(r"[\w-]{20,}", url):
        return url
    return None


def _call_with_supported_kwargs(func: Callable, **kwargs: Any) -> Any:
    """Panggil fungsi gdown hanya dengan argumen yang didukung versi terpasang.

    gdown 6.x menghapus beberapa argumen (mis. `remaining_ok`, `fuzzy`) sehingga
    pemanggilan dengan argumen lama memicu TypeError.
    """
    params = inspect.signature(func).parameters
    accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    supported = kwargs if accepts_any else {k: v for k, v in kwargs.items() if k in params}
    return func(**supported)


def _download_from_gdrive(url: str, download_dir: Path) -> None:
    """Unduh isi folder Google Drive, atau satu file ZIP lalu ekstrak, ke download_dir."""
    import gdown

    drive_id = _extract_drive_id(url)
    if drive_id is None:
        raise ValueError(f"Link Google Drive tidak dikenali: {url}")

    if "/folders/" in url:
        result = _call_with_supported_kwargs(
            gdown.download_folder,
            id=drive_id,
            output=str(download_dir),
            quiet=False,
            use_cookies=False,
            remaining_ok=True,  # hanya dipakai jika gdown < 6
            retries=3,  # hanya dipakai jika gdown >= 6
        )
        if not result:
            raise RuntimeError(
                "Gagal mengunduh folder Google Drive. Pastikan akses folder diatur ke "
                "'Anyone with the link' (Siapa saja yang memiliki link)."
            )
        return

>>>>>>> 666113e908e357d46879188e0e939e985fa55065
    # Link berupa file tunggal: diasumsikan ZIP berisi dataset.
    zip_path = download_dir / "dataset.zip"
    result = _call_with_supported_kwargs(
        gdown.download,
        id=drive_id,
        output=str(zip_path),
        quiet=False,
        use_cookies=False,
        retries=3,
    )
    if not result or not zip_path.exists():
        raise RuntimeError(
            "Gagal mengunduh file ZIP dari Google Drive. Pastikan akses file diatur ke "
            "'Anyone with the link'."
        )
    if not zipfile.is_zipfile(zip_path):
        raise RuntimeError("File yang diunduh dari Google Drive bukan file ZIP yang valid.")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(download_dir)
    zip_path.unlink()


def ensure_dataset_from_gdrive(
    folder_url: Optional[str] = None,
    target_dir: str | Path = DEFAULT_DATASET_DIR,
) -> Path:
    """Pastikan dataset MVTec `grid` ada di target_dir; unduh dari Google Drive bila belum.

<<<<<<< HEAD
    Unduhan dilakukan ke folder staging dulu, lalu dipindahkan ke target_dir hanya
    jika seluruh file berhasil diunduh dan strukturnya lengkap.
=======
    Unduhan dilakukan ke folder sementara dulu, lalu dipindahkan ke target_dir hanya
    jika strukturnya lengkap (berisi `train/good` dan `test`). Dengan begitu unduhan
    yang gagal di tengah jalan tidak meninggalkan folder setengah jadi.
>>>>>>> 666113e908e357d46879188e0e939e985fa55065
    """
    target_path = resolve_dataset_dir(target_dir)
    if _is_valid_grid_dir(target_path):
        return target_path

    url = folder_url or get_gdrive_url()
    target_path.parent.mkdir(parents=True, exist_ok=True)

<<<<<<< HEAD
    # Folder staging TIDAK dihapus saat gagal, supaya percobaan berikutnya hanya
    # mengunduh file yang belum ada (tidak mulai dari nol).
    staging_dir = target_path.parent / f".download_{target_path.name}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    _download_from_gdrive(url, staging_dir)

    grid_root = _find_grid_root(staging_dir)
    if grid_root is None:
        found = sorted(
            str(p.relative_to(staging_dir)) for p in staging_dir.rglob("*") if p.is_dir()
        )[:15]
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise FileNotFoundError(
            "Dataset berhasil diunduh, tetapi tidak ditemukan folder yang berisi "
            "`train/good` dan `test`. Folder yang ditemukan: "
            + (", ".join(found) if found else "(kosong)")
        )

    # Folder target yang ada sekarang tidak lengkap (sudah dicek di atas), ganti.
    if target_path.exists():
        shutil.rmtree(target_path)
    shutil.move(str(grid_root), str(target_path))
    shutil.rmtree(staging_dir, ignore_errors=True)
=======
    with tempfile.TemporaryDirectory(dir=target_path.parent, prefix=".download_") as tmp:
        tmp_dir = Path(tmp)
        _download_from_gdrive(url, tmp_dir)

        grid_root = _find_grid_root(tmp_dir)
        if grid_root is None:
            found = sorted(
                str(p.relative_to(tmp_dir)) for p in tmp_dir.rglob("*") if p.is_dir()
            )[:15]
            raise FileNotFoundError(
                "Dataset berhasil diunduh, tetapi tidak ditemukan folder yang berisi "
                "`train/good` dan `test`. Folder yang ditemukan: "
                + (", ".join(found) if found else "(kosong)")
            )

        # Folder target yang ada sekarang tidak lengkap (sudah dicek di atas), ganti.
        if target_path.exists():
            shutil.rmtree(target_path)
        shutil.move(str(grid_root), str(target_path))
>>>>>>> 666113e908e357d46879188e0e939e985fa55065

    return target_path


def resolve_dataset_dir(dataset_path: str | Path) -> Path:
    """Ubah path dataset menjadi path absolut (tanpa mengunduh apa pun).

    Path relatif dicari relatif terhadap working directory lalu folder proyek, dan
    mencoba variasi huruf besar/kecil `Dataset` / `dataset`.
    """
    candidate = Path(dataset_path).expanduser()
    if candidate.is_absolute():
        return candidate

    bases = [Path.cwd(), PROJECT_DIR]
    variants = [candidate]
    parts = list(candidate.parts)
    if parts and parts[0].lower() == "dataset":
        variants += [Path(first, *parts[1:]) for first in ("Dataset", "dataset")]

    for base in bases:
        for variant in variants:
            full = (base / variant).resolve()
            if full.exists():
                return full
    # Belum ada: arahkan ke dalam folder proyek (lokasi unduhan).
    return (PROJECT_DIR / candidate).resolve()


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
