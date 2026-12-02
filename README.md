# Alarm Kamera Entropi Citra (MVTec AD - grid)

Dashboard Streamlit untuk deteksi anomali tekstur memakai Shannon Entropy, GLCM Entropy,
dan Local Entropy Heatmap.

Dataset **tidak disimpan di GitHub**. Saat aplikasi pertama kali berjalan, dataset diunduh
otomatis dari Google Drive ke folder `Dataset/grid/` (folder ini di-ignore oleh git).

## Menjalankan di lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

Jika folder `Dataset/grid` (berisi `train/good`, `test`, `ground_truth`) sudah ada,
aplikasi langsung memakainya tanpa mengunduh.

## Deploy ke Streamlit Community Cloud

1. Push repo ini ke GitHub (tanpa folder `Dataset/`).
2. Buka https://share.streamlit.io → **Create app** → pilih repo, branch `main`,
   main file `app.py`.
3. Deploy. Unduhan dataset terjadi sekali per server, jadi buka pertama agak lama.

## Sumber dataset (Google Drive)

Link default ada di `core_entropy.py` (`DEFAULT_GDRIVE_URL`). Syarat:

- Akses di-share **"Anyone with the link"**.
- Isi folder memuat struktur MVTec `grid`: `train/good/`, `test/`, `ground_truth/`
  (boleh di dalam subfolder, mis. `grid/train/good`).

Untuk mengganti link tanpa mengubah kode, isi `GDRIVE_URL` di menu **Settings → Secrets**
Streamlit Cloud (contoh: `.streamlit/secrets.toml.example`).

### Disarankan: pakai satu file ZIP

Mengunduh folder berisi ratusan gambar satu per satu kadang terkena limit Google Drive
("Too many users have viewed or downloaded this file"). Lebih stabil jika:

1. Kompres folder `grid` menjadi `grid.zip`, upload ke Google Drive.
2. Share file → "Anyone with the link" → salin link (`https://drive.google.com/file/d/<ID>/view`).
3. Isi link itu sebagai `GDRIVE_URL` di Secrets (atau ganti `DEFAULT_GDRIVE_URL`).

Aplikasi otomatis mengenali link file ZIP, mengunduh, lalu mengekstraknya.
