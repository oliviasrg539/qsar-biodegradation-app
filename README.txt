PROJECT UAS MACHINE LEARNING - QSAR BIODEGRADATION

Identitas: Nur Olivia Siregar
NIM: 230803009
Metode: Regresi Logistik Biner
Dataset: QSAR Biodegradation - UCI Machine Learning Repository

A. KOMPONEN APLIKASI
A. Persiapan dataset dan perumusan masalah
B. Landasan matematis regresi logistik biner
C. Exploratory Data Analysis
D. Data preprocessing dan pencegahan data leakage
E. Pembentukan model regresi logistik biner
F. Evaluasi performa model dan baseline kelas mayoritas
G. Analisis classification threshold 0,30; 0,50; dan 0,70
H. Prediksi individual dan batch, ekspor hasil, serta model.joblib
I. Interpretasi koefisien, odds ratio, performa, threshold, temuan, dan kesimpulan
J. Pengujian aplikasi dan dokumentasi skenario uji

B. PERSIAPAN DAN MENJALANKAN APLIKASI
1. Install Python 3.14 sesuai environment project.
2. Buat dan aktifkan virtual environment (disarankan).
3. Install dependensi:
   pip install -r requirements.txt
4. Jalankan aplikasi:
   streamlit run app.py
5. Unggah QSAR_Biodegradation_UAS.xlsx.

C. DATASET DAN METODOLOGI
- Sumber: UCI Machine Learning Repository, QSAR Biodegradation, Dataset ID 254.
- URL: https://archive.ics.uci.edu/dataset/254/qsar
- DOI: https://doi.org/10.24432/C5H60M
- Jumlah observasi sumber: 1.055; descriptor asli: 41; target: class.
- Prediktor model: nHM, C%, nO, nN, nX.
- Target: NRB=0 dan RB=1.
- Data merupakan hasil pengamatan biodegradasi eksperimental, bukan data simulasi.
- Distribusi target pada sumber: NRB=699 (66,26%) dan RB=356 (33,74%).
- Split: 80% training dan 20% testing, stratified, random_state=3009.
- Pipeline: imputasi median, StandardScaler, LogisticRegression (solver lbfgs,
  regularisasi L2 melalui l1_ratio=0.0, C=1.0, max_iter=1000).
- Parameter preprocessing dan model dipelajari hanya dari data training.
- Baris berulang dipertahankan karena sumber UCI tidak menyediakan ID senyawa untuk
  memastikan bahwa baris identik merupakan kesalahan pencatatan.

D. FILE HASIL YANG DIHASILKAN APLIKASI
- Hasil_Prediksi.xlsx: unduh dari Bagian H setelah evaluasi testing dijalankan.
- model.joblib: unduh dari Bagian H setelah pipeline model dilatih dan disimpan.
- QSAR_Dokumentasi_Pengujian_Bagian_J.xlsx: unduh dari Bagian J setelah log pengujian diisi.
- QSAR_Interpretasi_Bagian_I.xlsx: unduh dari Bagian I.

E. KETENTUAN PENGUMPULAN UAS
Soal UAS meminta satu ZIP dengan format nama:
230803009_Nur_Olivia_Siregar_UAS_Machine_Learning.zip
ZIP pengumpulan akhir harus memuat:
- app.py
- dataset.xlsx atau dataset.csv
- requirements.txt
- README.txt
- Laporan_Project.pdf
- Hasil_Prediksi.xlsx
- model.joblib

Laporan_Project.pdf disusun terpisah sekitar 10-20 halaman di luar lampiran, mencakup
pendahuluan, teori matematis, dataset dan metodologi, hasil model dan evaluasi,
implementasi Streamlit, pembahasan, kesimpulan, daftar pustaka, dan lampiran pengujian.
Sertakan screenshot aplikasi dan bukti pengujian.

PENTING
- Isi status pengujian pada tab J berdasarkan hasil aktual. Jangan menandai berhasil
  jika fungsi belum benar-benar dijalankan.
- Periksa hasil dan narasi interpretasi pada tab I setelah mengunggah dataset.
- Jangan menganggap paket aplikasi ini sebagai ZIP pengumpulan akhir sebelum
  Laporan_Project.pdf, Hasil_Prediksi.xlsx, dan model.joblib dilengkapi.
