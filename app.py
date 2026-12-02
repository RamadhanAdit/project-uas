"""Dashboard Streamlit: Pengukuran Entropi Citra untuk Alarm Kamera (Deteksi Anomali Tekstur)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from core_entropy import (
    analyze_image,
    calibrate_from_train_good,
    compute_thresholds,
    ensure_dataset_from_gdrive,
    evaluate_alarm,
    evaluate_batch_test,
    get_gdrive_url,
    list_test_samples,
    load_image_from_bytes,
    load_image_from_path,
)

st.set_page_config(
    page_title="Alarm Kamera Entropi Citra | MVTec Grid",
    page_icon="📷",
    layout="wide",
)

st.markdown(
    """
    <style>
        .alarm-banner-normal {
            background-color: #ecfdf5;
            border: 2px solid #10b981;
            border-left: 8px solid #059669;
            color: #065f46;
            padding: 1rem 1.25rem;
            border-radius: 0.6rem;
            margin: 0.75rem 0 1.25rem 0;
        }
        .alarm-banner-anomaly {
            background-color: #fef2f2;
            border: 2px solid #ef4444;
            border-left: 8px solid #dc2626;
            color: #7f1d1d;
            padding: 1rem 1.25rem;
            border-radius: 0.6rem;
            margin: 0.75rem 0 1.25rem 0;
        }
        .alarm-title {
            font-size: 1.25rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
        }
        .alarm-subtitle {
            font-size: 0.92rem;
            margin: 0;
        }
        .mask-placeholder {
            border: 1px dashed #94a3b8;
            border-radius: 0.5rem;
            padding: 2.2rem 1rem;
            text-align: center;
            color: #475569;
            background-color: #f8fafc;
            font-size: 0.88rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


MODE_OPTIONS = {
    "Gabungan (GLCM, Shannon & Max Local Entropy)": "glcm_and_shannon",
    "GLCM Entropy Saja": "glcm",
    "Shannon Entropy Saja": "shannon",
    "Max Local Entropy Saja": "max_local",
}


def get_dataset_url() -> str:
    """URL Google Drive dataset: dari Streamlit secrets (GDRIVE_URL) bila ada, jika tidak default."""
    try:
        secret_url = st.secrets.get("GDRIVE_URL", "")
    except Exception:  # tidak ada file secrets.toml (mis. saat lokal)
        secret_url = ""
    return str(secret_url).strip() or get_gdrive_url()


@st.cache_resource(show_spinner=False)
def prepare_dataset(dataset_input: str, gdrive_url: str) -> str:
    """Unduh dataset sekali per server (di-cache), lalu kembalikan path folder `grid`.

    Jika unduhan gagal, exception tidak di-cache sehingga akan dicoba lagi saat rerun.
    """
    return str(ensure_dataset_from_gdrive(gdrive_url, dataset_input))


def init_session_state() -> None:
    """Initialize required keys in Streamlit session state."""
    if "calibration" not in st.session_state:
        st.session_state.calibration = None
    if "history" not in st.session_state:
        st.session_state.history = []
    if "last_logged_signature" not in st.session_state:
        st.session_state.last_logged_signature = None
    if "batch_result" not in st.session_state:
        st.session_state.batch_result = None


def render_heatmap_figure(heatmap: np.ndarray) -> plt.Figure:
    """Render a clean Matplotlib figure for the Local Entropy Heatmap."""
    fig, ax = plt.subplots(figsize=(4.2, 4.0), dpi=130)
    im = ax.imshow(heatmap, cmap="inferno")
    ax.set_axis_off()
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Entropi Lokal (bit)", fontsize=8)
    fig.tight_layout(pad=0.3)
    return fig


def render_histogram_pmf_figure(probs: np.ndarray, shannon_val: float) -> plt.Figure:
    """Render the 256-bin Probability Mass Function p(i) of the preprocessed image."""
    bins = np.arange(len(probs))
    fig, ax = plt.subplots(figsize=(5.0, 4.0), dpi=130)
    ax.bar(bins, probs, width=1.0, color="#2563eb", alpha=0.82, edgecolor="none")
    ax.fill_between(bins, probs, color="#60a5fa", alpha=0.25)

    peak_idx = int(np.argmax(probs))
    peak_val = float(probs[peak_idx])
    ax.axvline(peak_idx, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.8)
    ax.text(
        0.97,
        0.93,
        f"H = {shannon_val:.4f} bit\nPuncak: p({peak_idx}) = {peak_val:.4f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cbd5e1"},
    )

    ax.set_title("PMF Histogram Intensitas p(i)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Intensitas Keabuan (i)", fontsize=9)
    ax.set_ylabel("Probabilitas p(i)", fontsize=9)
    ax.set_xlim(0, 255)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


def render_glcm_matrix_figure(glcm_matrix_2d: np.ndarray, glcm_entropy_val: float) -> plt.Figure:
    """Render 64x64 averaged GLCM probability matrix P(i,j) with logarithmic color scale."""
    fig, ax = plt.subplots(figsize=(5.0, 4.0), dpi=130)
    masked = np.ma.masked_where(glcm_matrix_2d <= 0.0, glcm_matrix_2d)

    positive = glcm_matrix_2d[glcm_matrix_2d > 0.0]
    if positive.size > 0:
        vmax = float(np.max(positive))
        vmin = max(float(np.min(positive)), vmax * 1e-5)
        if vmin >= vmax:
            vmin = vmax * 1e-3
    else:
        vmin, vmax = 1e-6, 1.0

    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(color="#0b1120")

    im = ax.imshow(
        masked,
        cmap=cmap,
        norm=LogNorm(vmin=vmin, vmax=vmax),
        origin="upper",
        interpolation="nearest",
    )
    levels = glcm_matrix_2d.shape[0]
    ax.plot(
        [0, levels - 1],
        [0, levels - 1],
        linestyle="--",
        color="#38bdf8",
        linewidth=0.9,
        alpha=0.55,
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_label("P(i, j) [skala log]", fontsize=8)

    ax.set_title(
        f"Matriks GLCM P(i,j) 64×64 (H = {glcm_entropy_val:.4f})",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax.set_xlabel("Level Keabuan Tetangga (j)", fontsize=9)
    ax.set_ylabel("Level Keabuan Referensi (i)", fontsize=9)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


def render_calibration_position_figure(
    glcm_values: list[float],
    test_val: float,
    glcm_bounds: dict[str, float],
    k_val: float,
    is_out_of_bounds: bool,
) -> plt.Figure:
    """Plot current GLCM Entropy position against train/good calibration distribution & bounds."""
    fig, ax = plt.subplots(figsize=(5.0, 4.0), dpi=130)
    mean = glcm_bounds["mean"]
    std = glcm_bounds["std"]
    lower = glcm_bounds["lower"]
    upper = glcm_bounds["upper"]

    arr = np.asarray(glcm_values, dtype=np.float64)
    if arr.size >= 2 and np.ptp(arr) > 0:
        n_bins = min(22, max(8, int(np.sqrt(arr.size))))
        ax.hist(
            arr,
            bins=n_bins,
            density=True,
            color="#93c5fd",
            edgecolor="#2563eb",
            alpha=0.45,
            label="Distribusi train/good",
        )

    if std > 0.0:
        x_min = min(float(np.min(arr)) if arr.size else mean, lower, test_val) - 0.5 * std
        x_max = max(float(np.max(arr)) if arr.size else mean, upper, test_val) + 0.5 * std
        x_grid = np.linspace(x_min, x_max, 300)
        pdf = (1.0 / (std * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x_grid - mean) / std) ** 2)
        ax.plot(x_grid, pdf, color="#1e40af", linewidth=1.4, label="Kurva Normal N(μ, σ²)")

    ax.axvspan(lower, upper, color="#10b981", alpha=0.10, label="Zona Normal")
    ax.axvline(mean, color="#059669", linestyle="-", linewidth=1.8, label=f"Mean μ = {mean:.4f}")
    ax.axvline(lower, color="#d97706", linestyle="--", linewidth=1.5, label=f"Batas Bawah = {lower:.4f}")
    ax.axvline(upper, color="#d97706", linestyle="--", linewidth=1.5, label=f"Batas Atas = {upper:.4f}")

    y_top = ax.get_ylim()[1]
    if y_top <= 0.0:
        y_top = 1.0
        ax.set_ylim(0.0, y_top)
    y_marker = 0.55 * y_top

    test_color = "#dc2626" if is_out_of_bounds else "#1d4ed8"
    ax.axvline(test_val, color=test_color, linestyle="-.", linewidth=1.7)
    ax.scatter(
        [test_val],
        [y_marker],
        color=test_color,
        s=110,
        zorder=6,
        edgecolor="white",
        linewidth=1.5,
        label=f"Citra Uji = {test_val:.4f}",
    )

    ax.set_title(
        f"Posisi GLCM Entropy vs Kalibrasi (k = {k_val:.1f})",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax.set_xlabel("Nilai GLCM Entropy (bit)", fontsize=9)
    ax.set_ylabel("Kepadatan Probabilitas", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(fontsize=7.2, loc="best", framealpha=0.88)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


def render_confusion_matrix_figure(cm: np.ndarray) -> plt.Figure:
    """Render Confusion Matrix heatmap using Seaborn and Matplotlib."""
    fig, ax = plt.subplots(figsize=(4.8, 4.0), dpi=130)
    labels = ["Normal (good)", "Anomali"]
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Prediksi Model", fontsize=10, fontweight="bold")
    ax.set_ylabel("Label Aktual", fontsize=10, fontweight="bold")
    ax.set_title("Confusion Matrix Deteksi Anomali", fontsize=11, fontweight="bold", pad=10)
    fig.tight_layout()
    return fig


def run_calibration(dataset_path: str, show_progress: bool = True) -> None:
    """Calibrate mean & std from `train/good` and store in session state."""
    progress_bar = st.sidebar.progress(0.0, text="Mengkalibrasi citra train/good...") if show_progress else None

    def _on_progress(done: int, total: int) -> None:
        if progress_bar is not None and total > 0:
            progress_bar.progress(done / total, text=f"Kalibrasi: {done}/{total} citra")

    try:
        cal = calibrate_from_train_good(dataset_path, progress_callback=_on_progress)
        st.session_state.calibration = cal
        st.session_state.batch_result = None
        if progress_bar is not None:
            progress_bar.empty()
        if show_progress:
            st.sidebar.success(f"Kalibrasi selesai ({cal['sample_count']} citra normal).")
    except Exception as exc:
        if progress_bar is not None:
            progress_bar.empty()
        st.sidebar.error(f"Kalibrasi gagal: {exc}")


def log_test_history(
    source_signature: str,
    file_name: str,
    actual_class: str,
    features: dict[str, float],
    alarm: dict,
    k_val: float,
    mode_key: str,
) -> None:
    """Append single-image test record to session_state.history without duplicate reruns."""
    sig = f"{source_signature}|k={k_val:.2f}|mode={mode_key}"
    if st.session_state.last_logged_signature == sig:
        return

    st.session_state.last_logged_signature = sig
    st.session_state.history.append(
        {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Nama File": file_name,
            "Kelas Aktual": actual_class,
            "Shannon Entropy": round(features["shannon_entropy"], 6),
            "GLCM Entropy": round(features["glcm_entropy"], 6),
            "Max Local Entropy": round(features["max_local_entropy"], 6),
            "Contrast": round(features["contrast"], 6),
            "Homogeneity": round(features["homogeneity"], 6),
            "Energy": round(features["energy"], 6),
            "Sensitivitas (k)": round(k_val, 2),
            "Status Alarm": alarm["status_label"],
        }
    )


def render_sidebar() -> tuple[str, float, str]:
    """Render sidebar configuration, calibration trigger, sensitivity slider, and active thresholds."""
    st.sidebar.header("⚙️ Konfigurasi & Kalibrasi")

    dataset_input = st.sidebar.text_input(
        "Path Folder Dataset `grid`",
        value="Dataset/grid",
        help="Lokasi folder dataset MVTec AD kategori grid (berisi train/good, test, ground_truth).",
    )
    try:
        with st.spinner(
            "Menyiapkan dataset dari Google Drive... "
            "(unduhan pertama bisa memakan waktu beberapa menit)"
        ):
            resolved_dir = Path(prepare_dataset(dataset_input, get_dataset_url()))
    except Exception as exc:
        st.sidebar.error("Dataset tidak dapat diakses.")
        st.error(
            f"**Gagal menyiapkan dataset:** {exc}\n\n"
            "Periksa: (1) akses Google Drive diatur ke *Anyone with the link*, "
            "(2) isi folder memuat `train/good` dan `test`, "
            "(3) jika muncul pesan *Too many users / quota exceeded*, tunggu sebentar "
            "lalu muat ulang halaman, atau gunakan link file ZIP (lihat README)."
        )
        if st.button("🔄 Coba unduh ulang"):
            st.rerun()
        st.stop()

    train_good_exists = (resolved_dir / "train" / "good").exists()
    st.sidebar.caption(f"📁 Folder aktif: `{resolved_dir}`")

    if st.sidebar.button(
        "Kalibrasi Threshold dari Data Train (Good)",
        type="primary",
        width="stretch",
    ):
        run_calibration(str(resolved_dir), show_progress=True)

    # Auto-calibrate once on initial load (or if calibration schema was updated)
    if (
        st.session_state.calibration is None
        or "max_local_entropy" not in st.session_state.calibration
    ) and train_good_exists:
        run_calibration(str(resolved_dir), show_progress=True)

    k_val = st.sidebar.slider(
        "Sensitivitas Threshold (k)",
        min_value=0.5,
        max_value=3.0,
        value=1.2,
        step=0.1,
        help="Batas normal dihitung menggunakan aturan statistik: Mean ± k × Std.",
    )

    mode_label = st.sidebar.selectbox(
        "Kriteria Pemicu Alarm",
        options=list(MODE_OPTIONS.keys()),
        index=0,
    )
    mode_key = MODE_OPTIONS[mode_label]

    st.sidebar.divider()
    st.sidebar.subheader("📐 Statistik & Threshold Aktif")
    cal = st.session_state.calibration
    if cal is None:
        st.sidebar.info("Belum dikalibrasi. Tekan tombol kalibrasi di atas.")
    else:
        thresholds = compute_thresholds(cal, k_val)
        st.sidebar.caption(f"Sampel kalibrasi (`train/good`): **{cal['sample_count']}** citra")

        glcm_t = thresholds["glcm_entropy"]
        st.sidebar.markdown(
            f"**GLCM Entropy**\n"
            f"- Mean: `{glcm_t['mean']:.4f}`\n"
            f"- Std: `{glcm_t['std']:.4f}`\n"
            f"- Threshold: `[{glcm_t['lower']:.4f}, {glcm_t['upper']:.4f}]`"
        )

        shan_t = thresholds["shannon_entropy"]
        st.sidebar.markdown(
            f"**Shannon Entropy**\n"
            f"- Mean: `{shan_t['mean']:.4f}`\n"
            f"- Std: `{shan_t['std']:.4f}`\n"
            f"- Threshold: `[{shan_t['lower']:.4f}, {shan_t['upper']:.4f}]`"
        )

        if "max_local_entropy" in thresholds:
            local_t = thresholds["max_local_entropy"]
            st.sidebar.markdown(
                f"**Max Local Entropy**\n"
                f"- Mean: `{local_t['mean']:.4f}`\n"
                f"- Std: `{local_t['std']:.4f}`\n"
                f"- Threshold: `[{local_t['lower']:.4f}, {local_t['upper']:.4f}]`"
            )

    return str(resolved_dir), k_val, mode_key


def render_tab_single_test(dataset_dir: str, k_val: float, mode_key: str) -> None:
    """Render Tab 1: Single image testing, alarm indicator, side-by-side visuals, and metrics."""
    cal = st.session_state.calibration
    if cal is None:
        st.warning("Silakan lakukan kalibrasi threshold pada sidebar terlebih dahulu.")
        return

    source_mode = st.radio(
        "Sumber Citra Uji",
        options=["Pilih Sampel dari Folder test/", "Unggah Gambar (.png / .jpg)"],
        horizontal=True,
    )

    display_rgb = None
    raw_image = None
    mask_rgb = None
    file_name = ""
    actual_class = ""
    source_sig = ""

    if source_mode == "Pilih Sampel dari Folder test/":
        samples = list_test_samples(dataset_dir)
        if not samples:
            st.error(f"Tidak ditemukan sampel citra pada `{Path(dataset_dir) / 'test'}`.")
            return

        classes = sorted({s["class_name"] for s in samples})
        col_cls, col_file = st.columns(2)
        with col_cls:
            selected_class = st.selectbox("Pilih Kelas Uji", options=classes, index=0)

        class_samples = [s for s in samples if s["class_name"] == selected_class]
        with col_file:
            selected_idx = st.selectbox(
                "Pilih File Citra",
                options=range(len(class_samples)),
                format_func=lambda idx: class_samples[idx]["filename"],
            )

        chosen = class_samples[selected_idx]
        display_rgb, raw_image = load_image_from_path(chosen["image_path"])
        file_name = chosen["relative_name"]
        actual_class = chosen["class_name"]
        source_sig = chosen["image_path"]

        if chosen["mask_path"] is not None:
            mask_rgb, _ = load_image_from_path(chosen["mask_path"])
    else:
        uploaded = st.file_uploader(
            "Unggah Citra Uji (.png, .jpg, .jpeg)",
            type=["png", "jpg", "jpeg"],
        )
        if uploaded is None:
            st.info("Unggah file gambar untuk memulai pengukuran entropi dan deteksi anomali.")
            return

        file_bytes = uploaded.getvalue()
        display_rgb, raw_image = load_image_from_bytes(file_bytes)
        file_name = uploaded.name
        actual_class = "Unggahan Manual"
        source_sig = f"upload:{uploaded.name}:{len(file_bytes)}"

    with st.spinner("Menghitung fitur entropi dan heatmap lokal..."):
        analysis = analyze_image(raw_image, radius=7)
        features = analysis["features"]
        alarm = evaluate_alarm(features, cal, k=k_val, mode=mode_key)

    log_test_history(
        source_signature=source_sig,
        file_name=file_name,
        actual_class=actual_class,
        features=features,
        alarm=alarm,
        k_val=k_val,
        mode_key=mode_key,
    )

    # Alarm status banner
    if alarm["is_anomaly"]:
        reason_text = "; ".join(alarm["reasons"]) if alarm["reasons"] else "Nilai entropi di luar rentang normal"
        st.markdown(
            f"""
            <div class="alarm-banner-anomaly">
                <p class="alarm-title">🚨 ALARM ANOMALI TEKSTUR TERDETEKSI!</p>
                <p class="alarm-subtitle">
                    File: <b>{file_name}</b> &nbsp;|&nbsp; Kelas Aktual: <b>{actual_class}</b> &nbsp;|&nbsp;
                    Keterangan: {reason_text} (sensitivitas k = {k_val:.1f})
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="alarm-banner-normal">
                <p class="alarm-title">✅ AMAN / NORMAL</p>
                <p class="alarm-subtitle">
                    File: <b>{file_name}</b> &nbsp;|&nbsp; Kelas Aktual: <b>{actual_class}</b> &nbsp;|&nbsp;
                    Nilai entropi berada di dalam batas normal Mean ± {k_val:.1f} × Std.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Side-by-side image visualization
    st.subheader("Visualisasi Citra & Peta Panas Entropi Lokal")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("**1. Citra Asli**")
        st.image(display_rgb, width="stretch")

    with col2:
        st.markdown("**2. Preprocessing (512×512)**")
        st.image(analysis["preprocessed"], clamp=True, width="stretch")

    with col3:
        st.markdown("**3. Heatmap Entropi Lokal**")
        fig_hm = render_heatmap_figure(analysis["heatmap"])
        st.pyplot(fig_hm, width="stretch")
        plt.close(fig_hm)

    with col4:
        st.markdown("**4. Ground Truth Mask**")
        if mask_rgb is not None:
            st.image(mask_rgb, width="stretch")
        else:
            st.markdown(
                '<div class="mask-placeholder">Mask ground truth tidak tersedia<br>'
                '(kelas <code>good</code> atau citra unggahan).</div>',
                unsafe_allow_html=True,
            )

    # Metric cards
    st.subheader("Hasil Ekstraksi Fitur Matematika")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Shannon Entropy", f"{features['shannon_entropy']:.4f}")
    m2.metric("GLCM Entropy", f"{features['glcm_entropy']:.4f}")
    m3.metric("Max Local Entropy", f"{features['max_local_entropy']:.4f}")
    m4.metric("GLCM Contrast", f"{features['contrast']:.4f}")
    m5.metric("GLCM Homogeneity", f"{features['homogeneity']:.4f}")
    m6.metric("GLCM Energy", f"{features['energy']:.4f}")

    # Mathematical comparison table against thresholds
    thresholds = alarm["thresholds"]
    detail_rows = [
        {
            "Fitur": "Shannon Entropy (Global)",
            "Nilai Citra": round(features["shannon_entropy"], 6),
            "Mean (Train Good)": round(thresholds["shannon_entropy"]["mean"], 6),
            "Std (Train Good)": round(thresholds["shannon_entropy"]["std"], 6),
            "Batas Bawah": round(thresholds["shannon_entropy"]["lower"], 6),
            "Batas Atas": round(thresholds["shannon_entropy"]["upper"], 6),
            "Status": "Melewati Batas" if alarm["shannon_out_of_bounds"] else "Dalam Batas",
        },
        {
            "Fitur": "GLCM Entropy (d=1, 64-level)",
            "Nilai Citra": round(features["glcm_entropy"], 6),
            "Mean (Train Good)": round(thresholds["glcm_entropy"]["mean"], 6),
            "Std (Train Good)": round(thresholds["glcm_entropy"]["std"], 6),
            "Batas Bawah": round(thresholds["glcm_entropy"]["lower"], 6),
            "Batas Atas": round(thresholds["glcm_entropy"]["upper"], 6),
            "Status": "Melewati Batas" if alarm["glcm_out_of_bounds"] else "Dalam Batas",
        },
        {
            "Fitur": "Max Local Entropy (Disk r=7)",
            "Nilai Citra": round(features["max_local_entropy"], 6),
            "Mean (Train Good)": round(thresholds["max_local_entropy"]["mean"], 6)
            if "max_local_entropy" in thresholds
            else None,
            "Std (Train Good)": round(thresholds["max_local_entropy"]["std"], 6)
            if "max_local_entropy" in thresholds
            else None,
            "Batas Bawah": round(thresholds["max_local_entropy"]["lower"], 6)
            if "max_local_entropy" in thresholds
            else None,
            "Batas Atas": round(thresholds["max_local_entropy"]["upper"], 6)
            if "max_local_entropy" in thresholds
            else None,
            "Status": "Melewati Batas"
            if alarm.get("max_local_out_of_bounds", False)
            else "Dalam Batas",
        },
        {
            "Fitur": "GLCM Contrast",
            "Nilai Citra": round(features["contrast"], 6),
            "Mean (Train Good)": round(cal["contrast"]["mean"], 6),
            "Std (Train Good)": round(cal["contrast"]["std"], 6),
            "Batas Bawah": None,
            "Batas Atas": None,
            "Status": "Referensi Tekstur",
        },
        {
            "Fitur": "GLCM Homogeneity",
            "Nilai Citra": round(features["homogeneity"], 6),
            "Mean (Train Good)": round(cal["homogeneity"]["mean"], 6),
            "Std (Train Good)": round(cal["homogeneity"]["std"], 6),
            "Batas Bawah": None,
            "Batas Atas": None,
            "Status": "Referensi Tekstur",
        },
        {
            "Fitur": "GLCM Energy",
            "Nilai Citra": round(features["energy"], 6),
            "Mean (Train Good)": round(cal["energy"]["mean"], 6),
            "Std (Train Good)": round(cal["energy"]["std"], 6),
            "Batas Bawah": None,
            "Batas Atas": None,
            "Status": "Referensi Tekstur",
        },
    ]
    st.dataframe(pd.DataFrame(detail_rows), width="stretch", hide_index=True)

    render_mathematical_analysis_section(
        analysis=analysis,
        features=features,
        alarm=alarm,
        cal=cal,
        k_val=k_val,
    )


def render_mathematical_analysis_section(
    analysis: dict,
    features: dict[str, float],
    alarm: dict,
    cal: dict,
    k_val: float,
) -> None:
    """Render formal LaTeX equations with numerical substitutions and 3 distribution plots."""
    st.divider()
    st.subheader("🔬 Analisis & Visualisasi Matematis")

    probs: np.ndarray = analysis["probs"]
    glcm_matrix_2d: np.ndarray = analysis["glcm_matrix_2d"]
    total_pixels = int(analysis["preprocessed"].size)
    nonzero_bins = int(np.sum(probs > 0.0))
    peak_bin = int(np.argmax(probs))
    peak_prob = float(probs[peak_bin])

    nonzero_glcm = int(np.sum(glcm_matrix_2d > 0.0))
    peak_r, peak_c = np.unravel_index(int(np.argmax(glcm_matrix_2d)), glcm_matrix_2d.shape)
    peak_glcm_prob = float(glcm_matrix_2d[peak_r, peak_c])

    shannon_val = features["shannon_entropy"]
    glcm_val = features["glcm_entropy"]
    thresholds = alarm["thresholds"]
    glcm_t = thresholds["glcm_entropy"]
    shan_t = thresholds["shannon_entropy"]

    glcm_rel = r"\notin" if alarm["glcm_out_of_bounds"] else r"\in"
    shan_rel = r"\notin" if alarm["shannon_out_of_bounds"] else r"\in"

    st.markdown("**a. Formulasi Matematis & Substitusi Numerik Citra Saat Ini**")
    with st.container(border=True):
        st.markdown("**1) Shannon Entropy Global**")
        st.latex(
            rf"H = -\sum_{{i=0}}^{{255}} p(i)\,\log_2 p(i)"
            rf" = -\sum_{{p(i)>0}} \left(\frac{{n_i}}{{{total_pixels}}}\right)\log_2\!\left(\frac{{n_i}}{{{total_pixels}}}\right)"
            rf" = {shannon_val:.4f}\ \text{{bit}}"
        )
        st.caption(
            f"Bin intensitas aktif (p(i) > 0): {nonzero_bins}/256 | "
            f"Probabilitas maksimum: p({peak_bin}) = {peak_prob:.5f}"
        )

        st.markdown("**2) GLCM Entropy (Orde-2, Jarak d = 1, 64 Level Keabuan)**")
        st.latex(
            rf"H_{{\text{{GLCM}}}} = -\sum_{{i=0}}^{{63}}\sum_{{j=0}}^{{63}} P(i,j)\,\log_2 P(i,j)"
            rf"\quad \Longrightarrow \quad"
            rf"\bar{{H}}_{{\text{{GLCM}}}}\!\left(d=1,\,\theta \in \{{0^\circ,45^\circ,90^\circ,135^\circ\}}\right) = {glcm_val:.4f}\ \text{{bit}}"
        )
        st.caption(
            f"Pasangan ko-okurensi aktif (P(i,j) > 0): {nonzero_glcm}/4096 | "
            f"Probabilitas maksimum: P({peak_r}, {peak_c}) = {peak_glcm_prob:.5f}"
        )

        st.markdown("**3) Aturan Thresholding Statistik (Batas Normal)**")
        st.latex(
            rf"\text{{Batas Normal}} = \mu \pm k\sigma \qquad (k = {k_val:.1f})"
        )
        st.latex(
            rf"\text{{GLCM: }}\ {glcm_t['mean']:.4f} \pm ({k_val:.1f})({glcm_t['std']:.4f})"
            rf" = [{glcm_t['lower']:.4f},\ {glcm_t['upper']:.4f}]"
            rf"\quad \Longrightarrow \quad {glcm_val:.4f}\ {glcm_rel}\ [{glcm_t['lower']:.4f},\ {glcm_t['upper']:.4f}]"
        )
        st.latex(
            rf"\text{{Shannon: }}\ {shan_t['mean']:.4f} \pm ({k_val:.1f})({shan_t['std']:.4f})"
            rf" = [{shan_t['lower']:.4f},\ {shan_t['upper']:.4f}]"
            rf"\quad \Longrightarrow \quad {shannon_val:.4f}\ {shan_rel}\ [{shan_t['lower']:.4f},\ {shan_t['upper']:.4f}]"
        )
        if "max_local_entropy" in thresholds:
            local_t = thresholds["max_local_entropy"]
            local_val = features["max_local_entropy"]
            local_rel = r"\notin" if alarm.get("max_local_out_of_bounds", False) else r"\in"
            st.latex(
                rf"\text{{Max Local: }}\ {local_t['mean']:.4f} \pm ({k_val:.1f})({local_t['std']:.4f})"
                rf" = [{local_t['lower']:.4f},\ {local_t['upper']:.4f}]"
                rf"\quad \Longrightarrow \quad {local_val:.4f}\ {local_rel}\ [{local_t['lower']:.4f},\ {local_t['upper']:.4f}]"
            )

    st.markdown("**b. Visualisasi Distribusi Probabilitas & Posisi Nilai Uji**")
    gcol1, gcol2, gcol3 = st.columns(3)

    with gcol1:
        fig_pmf = render_histogram_pmf_figure(probs, shannon_val)
        st.pyplot(fig_pmf, width="stretch")
        plt.close(fig_pmf)

    with gcol2:
        fig_glcm = render_glcm_matrix_figure(glcm_matrix_2d, glcm_val)
        st.pyplot(fig_glcm, width="stretch")
        plt.close(fig_glcm)

    with gcol3:
        glcm_values = cal.get("glcm_values", [])
        fig_dist = render_calibration_position_figure(
            glcm_values=glcm_values,
            test_val=glcm_val,
            glcm_bounds=glcm_t,
            k_val=k_val,
            is_out_of_bounds=alarm["glcm_out_of_bounds"],
        )
        st.pyplot(fig_dist, width="stretch")
        plt.close(fig_dist)


def render_tab_batch_eval(dataset_dir: str, k_val: float, mode_key: str) -> None:
    """Render Tab 2: Batch evaluation across `test/` with metrics and Confusion Matrix."""
    cal = st.session_state.calibration
    if cal is None:
        st.warning("Silakan lakukan kalibrasi threshold pada sidebar terlebih dahulu.")
        return

    st.markdown(
        "Jalankan pengujian massal pada seluruh citra di folder `test/` untuk mengevaluasi "
        "performa klasifikasi biner (**good** vs **anomaly**) terhadap label aktual."
    )

    if st.button("🚀 Jalankan Evaluasi Batch (Seluruh Data test/)", type="primary"):
        progress_bar = st.progress(0.0, text="Memulai evaluasi batch...")

        def _on_progress(done: int, total: int) -> None:
            if total > 0:
                progress_bar.progress(done / total, text=f"Memproses citra uji: {done}/{total}")

        try:
            batch_res = evaluate_batch_test(
                dataset_dir=dataset_dir,
                calibration=cal,
                k=k_val,
                mode=mode_key,
                progress_callback=_on_progress,
            )
            batch_res["k_used"] = k_val
            batch_res["mode_used"] = mode_key
            st.session_state.batch_result = batch_res
            progress_bar.empty()
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Evaluasi batch gagal: {exc}")
            return

    batch_res = st.session_state.batch_result
    if batch_res is None:
        st.info("Klik tombol di atas untuk memulai evaluasi batch pada seluruh folder `test/`.")
        return

    metrics = batch_res["metrics"]
    results_df: pd.DataFrame = batch_res["results_df"]

    st.caption(
        f"Hasil evaluasi untuk **k = {batch_res.get('k_used', k_val):.1f}** | "
        f"Total citra uji: **{metrics['total']}**"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Akurasi", f"{metrics['accuracy'] * 100:.2f}%")
    c2.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
    c3.metric("Recall", f"{metrics['recall'] * 100:.2f}%")
    c4.metric("F1-Score", f"{metrics['f1_score'] * 100:.2f}%")

    col_cm, col_cls = st.columns([1.05, 1.2])
    with col_cm:
        st.subheader("Confusion Matrix")
        fig_cm = render_confusion_matrix_figure(metrics["confusion_matrix"])
        st.pyplot(fig_cm, width="stretch")
        plt.close(fig_cm)
        st.caption(
            f"TN = {metrics['tn']} | FP = {metrics['fp']} | "
            f"FN = {metrics['fn']} | TP = {metrics['tp']}"
        )

    with col_cls:
        st.subheader("Performa per Subkelas MVTec Grid")
        class_summary = (
            results_df.groupby("Kelas Asli", as_index=False)
            .agg(
                Jumlah=("File", "count"),
                Terprediksi_Benar=("Benar", "sum"),
                Rata_Shannon=("Shannon Entropy", "mean"),
                Rata_GLCM=("GLCM Entropy", "mean"),
                Rata_Max_Local=("Max Local Entropy", "mean"),
            )
        )
        class_summary["Akurasi Kelas (%)"] = (
            class_summary["Terprediksi_Benar"] / class_summary["Jumlah"] * 100.0
        ).round(2)
        st.dataframe(class_summary, width="stretch", hide_index=True)

    with st.expander("Lihat Rincian Prediksi Seluruh Citra Uji"):
        st.dataframe(results_df, width="stretch", hide_index=True)


def render_tab_history() -> None:
    """Render Tab 3: Session testing history and CSV report download."""
    history = st.session_state.history
    if not history:
        st.info(
            "Belum ada histori pengujian. Lakukan pengujian citra pada Tab 1 untuk mencatat riwayat secara otomatis."
        )
        return

    df_hist = pd.DataFrame(history)
    total_tests = len(df_hist)
    total_alarm = int((df_hist["Status Alarm"] == "ANOMALI (ALARM AKTIF)").sum())
    total_normal = total_tests - total_alarm

    s1, s2, s3 = st.columns(3)
    s1.metric("Total Pengujian Tercatat", total_tests)
    s2.metric("Status Normal", total_normal)
    s3.metric("Alarm Anomali Aktif", total_alarm)

    st.dataframe(df_hist, width="stretch", hide_index=True)

    csv_bytes = df_hist.to_csv(index=False).encode("utf-8-sig")
    col_dl, col_clr = st.columns([1, 1])
    with col_dl:
        st.download_button(
            label="📥 Download / Ekspor Laporan CSV",
            data=csv_bytes,
            file_name=f"laporan_entropi_anomali_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
    with col_clr:
        if st.button("🗑️ Hapus Histori Pengujian", width="stretch"):
            st.session_state.history = []
            st.session_state.last_logged_signature = None
            st.rerun()


def main() -> None:
    """Main Streamlit application entrypoint."""
    init_session_state()

    st.title("📷 Pengukuran Entropi Citra untuk Alarm Kamera (Deteksi Anomali Tekstur)")
    st.caption(
        "Proyek Matematika 3 • Dataset MVTec AD (`grid`) • "
        "Preprocessing (512×512, Normalisasi, Gaussian) • Shannon Entropy, GLCM, & Local Entropy Heatmap"
    )

    dataset_dir, k_val, mode_key = render_sidebar()

    tab1, tab2, tab3 = st.tabs(
        [
            "🔍 Pengujian Citra Tunggal & Alarm Kamera",
            "📊 Evaluasi Batch & Confusion Matrix",
            "🗂️ Histori Pengujian & Ekspor Laporan",
        ]
    )

    with tab1:
        render_tab_single_test(dataset_dir, k_val, mode_key)

    with tab2:
        render_tab_batch_eval(dataset_dir, k_val, mode_key)

    with tab3:
        render_tab_history()


if __name__ == "__main__":
    main()
