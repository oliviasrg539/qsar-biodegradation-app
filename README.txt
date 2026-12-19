PENGEMBANGAN APLIKASI PREDIKSI BIODEGRADABILITAS SENYAWA KIMIA
MENGGUNAKAN METODE REGRESI LOGISTIK BINER BERBASIS PYTHON DAN STREAMLIT
Nur Olivia Siregar | NIM 230803009

Sumber data: UCI QSAR Biodegradation (ID 254)
https://archive.ics.uci.edu/dataset/254/qsar
DOI: 10.24432/C5H60M.
Data asli 1055 observasi, 41 prediktor numerik, target NRB=0 dan RB=1.
dataset.xlsx memiliki sheet Data_Lengkap_Asli_UCI (label asli) dan
Dataset_Model_UAS (biner), kamus variabel, serta informasi sumber.

CARA MENJALANKAN
1. Ekstrak ZIP ke sebuah folder.
2. Gunakan Python 3.12 (disarankan). Buka terminal di folder ekstraksi.
3. python -m venv .venv
4. Aktifkan: Windows: .venv\Scripts\activate; Linux/Codespaces: source .venv/bin/activate.
5. python -m pip install -r requirements.txt
6. python -m streamlit run app.py
7. Buka http://localhost:8501, unggah dataset.xlsx. Pilih Data_Lengkap_Asli_UCI.
8. Buka tab A-J. Untuk evaluasi, biarkan threshold 0,50.
9. Tab H menyediakan unduhan hasil prediksi dan model.joblib. Tab J menyediakan log pengujian.

REPRODUKSI
41 prediktor, stratified split 80:20, seed 3009, median imputation, StandardScaler,
LogisticRegression solver lbfgs, C=1, L2, max_iter=1000. Train 844, test 211.
Tiga baris identik dipertahankan; tidak ada kombinasi descriptor identik melintasi
train-test pada split tetap ini. Data testing tidak digunakan untuk fit.
Hasil threshold 0,50: accuracy 87,68%; recall 77,46%; ROC-AUC 0,9255.
Hasil_Prediksi.xlsx memuat probabilitas dan prediksi setiap baris testing, evaluasi,
perbandingan threshold dan odds ratio. Baris Excel mengacu pada sheet data asli.
model.joblib berisi pipeline terlatih dan metadata, dibuat dengan scikit-learn 1.8.0.
Gunakan versi library yang sama; muat file joblib hanya dari sumber terpercaya.
Aplikasi dapat menghitung ulang model ketika dataset diunggah.

DOKUMENTASI
Laporan_Project.pdf: teori, data, metode, hasil, kesimpulan, daftar pustaka dan
status pengujian. Screenshot aktual dan log UI masih perlu dilengkapi setelah
menjalankan Streamlit. Pengujian komputasi dan reload model telah dilakukan.
Alamat aplikasi Codespaces sebelumnya (tidak permanen dan belum diverifikasi):
https://turbo-space-guacamole-7744q76pxpg9fpvrw-8501.app.github.dev/
Deployment publik tidak diwajibkan oleh soal UAS. Link Streamlit publik
harus dibuat melalui akun GitHub/Streamlit mahasiswa jika diperlukan.
