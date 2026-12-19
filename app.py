import io
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    roc_curve,
    roc_auc_score
)

# ============================================================
# KONFIGURASI APLIKASI
# ============================================================
st.set_page_config(
    page_title="Prediksi Biodegradabilitas QSAR",
    page_icon="🧪",
    layout="wide"
)

TARGET = "class"
RANDOM_STATE = 3009
TEST_SIZE = 0.20
THRESHOLD = 0.50

st.title("Pengembangan Aplikasi Prediksi Biodegradabilitas Senyawa Kimia")
st.subheader("Menggunakan Metode Regresi Logistik Biner Berbasis Python dan Streamlit")
st.caption(
    "Project UAS Machine Learning | Regresi Logistik Biner berbasis Python dan Streamlit | "
    "Dataset QSAR Biodegradation – UCI Machine Learning Repository | 41 molecular descriptors"
)
st.markdown(
    "**Nama:** Nur Olivia Siregar  |  **NIM:** 230803009"
)
st.write(
    "Aplikasi ini bertujuan memprediksi kategori biodegradabilitas senyawa kimia, "
    "yaitu Ready Biodegradable (RB = 1) atau Not Ready Biodegradable (NRB = 0), "
    "berdasarkan seluruh 41 molecular descriptors numerik dari dataset UCI."
)

# ============================================================
# FUNGSI BANTU
# ============================================================
def normalize_column_names(df):
    """Menormalkan header agar nama descriptor konsisten."""
    df = df.copy()
    normalized = []
    for col in df.columns:
        name = str(col).replace("\ufeff", "").replace("\xa0", " ").strip()
        name = re.sub(r"\s+", "", name)
        normalized.append(name)

    df.columns = normalized

    # Alias umum dari file CSV/Excel yang mungkin berbeda penulisannya.
    aliases = {
        "nhm": "nHM",
        "Nhm": "nHM",
        "c%": "C%",
        "co": "C%",
        "no": "nO",
        "nn": "nN",
        "nx": "nX",
        "Class": "class",
        "CLASS": "class",
    }
    rename_map = {}
    for col in df.columns:
        key = col.lower()
        if key in aliases:
            rename_map[col] = aliases[key]
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


UCI_COLUMNS = [
    "SpMax_L", "J_Dz(e)", "nHM", "F01[N-N]", "F04[C-N]", "NssssC",
    "nCb-", "C%", "nCp", "nO", "F03[C-N]", "SdssC", "HyWi_B(m)",
    "LOC", "SM6_L", "F03[C-O]", "Me", "Mi", "nN-N", "nArNO2",
    "nCRX3", "SpPosA_B(p)", "nCIR", "B01[C-Br]", "B03[C-Cl]", "N-073",
    "SpMax_A", "Psi_i_1d", "B04[C-Br]", "SdO", "TI2_L", "nCrt",
    "C-026", "F02[C-N]", "nHDon", "SpMax_B(m)", "Psi_i_A", "nN",
    "SM6_B(m)", "nArCOOR", "nX", "class"
]

# Seluruh 41 molecular descriptors dari dataset UCI digunakan sebagai prediktor.
FEATURES = UCI_COLUMNS[:-1]


def read_uploaded(uploaded_file):
    """
    Membaca CSV atau seluruh sheet Excel.
    Mendukung CSV dengan header dan file CSV UCI tanpa header.
    """
    raw = uploaded_file.getvalue()
    filename = uploaded_file.name.lower()
    required = set(FEATURES + [TARGET])

    if filename.endswith(".csv"):
        # Baca dengan header terlebih dahulu.
        try:
            df = pd.read_csv(
                io.BytesIO(raw),
                sep=None,
                engine="python",
                encoding="utf-8-sig"
            )
        except Exception:
            df = pd.read_csv(
                io.BytesIO(raw),
                encoding="latin-1",
                sep=None,
                engine="python"
            )

        df = normalize_column_names(df)

        # Jika file merupakan CSV UCI tanpa header, pasang nama 42 kolom
        # berdasarkan urutan descriptor resmi pada dataset QSAR Biodegradation.
        missing_required = required.difference(df.columns)
        if missing_required and len(df.columns) in (len(UCI_COLUMNS), len(FEATURES) + 1):
            try:
                raw_df = pd.read_csv(
                    io.BytesIO(raw),
                    header=None,
                    sep=None,
                    engine="python",
                    encoding="utf-8-sig"
                )
            except Exception:
                raw_df = pd.read_csv(
                    io.BytesIO(raw),
                    header=None,
                    sep=None,
                    engine="python",
                    encoding="latin-1"
                )

            if raw_df.shape[1] == len(UCI_COLUMNS):
                raw_df.columns = UCI_COLUMNS
                df = normalize_column_names(raw_df)
            elif raw_df.shape[1] == len(FEATURES) + 1:
                raw_df.columns = FEATURES + [TARGET]
                df = normalize_column_names(raw_df)

        # Untuk pemodelan 41 prediktor, file harus memuat seluruh 41 descriptor dan target.
        # CSV dengan subset fitur tidak digunakan untuk training model 41 prediktor ini.
        return {"CSV": df}

    if filename.endswith(".xlsx"):
        sheets = pd.read_excel(
            io.BytesIO(raw),
            sheet_name=None,
            engine="openpyxl"
        )
        normalized_sheets = {}
        for name, frame in sheets.items():
            normalized_sheets[str(name).strip()] = normalize_column_names(frame)
        return normalized_sheets

    raise ValueError("Format file tidak didukung. Gunakan CSV atau XLSX.")


def encode_target(series):
    """Mengubah NRB menjadi 0 dan RB menjadi 1."""
    if series.isna().any():
        raise ValueError("Target class masih memiliki nilai kosong.")

    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series)
        if set(numeric.unique()).issubset({0, 1}):
            return numeric.astype(int)

    normalized = series.astype(str).str.strip().str.upper()
    mapping = {
        "NRB": 0,
        "NOT READY BIODEGRADABLE": 0,
        "0": 0,
        "RB": 1,
        "READY BIODEGRADABLE": 1,
        "1": 1
    }
    encoded = normalized.map(mapping)

    if encoded.isna().any():
        unknown = sorted(normalized[encoded.isna()].unique().tolist())
        raise ValueError(
            f"Kategori target tidak dikenali: {unknown}. "
            "Label yang didukung: NRB/RB atau 0/1."
        )

    return encoded.astype(int)


def distribution_table(y, subset_name):
    counts = y.value_counts().reindex([0, 1], fill_value=0)
    total = len(y)
    return pd.DataFrame({
        "Subset": [subset_name, subset_name],
        "Kode class": [0, 1],
        "Kategori": ["NRB", "RB"],
        "Jumlah": [int(counts.loc[0]), int(counts.loc[1])],
        "Persentase (%)": [
            round(counts.loc[0] / total * 100, 2) if total else 0,
            round(counts.loc[1] / total * 100, 2) if total else 0
        ]
    })


def odds_interpretation(odds_ratio):
    if odds_ratio > 1:
        increase = (odds_ratio - 1) * 100
        return f"Odds kelas RB meningkat sekitar {increase:.2f}% untuk kenaikan 1 standar deviasi prediktor."
    if odds_ratio < 1:
        decrease = (1 - odds_ratio) * 100
        return f"Odds kelas RB menurun sekitar {decrease:.2f}% untuk kenaikan 1 standar deviasi prediktor."
    return "Odds kelas RB tidak berubah untuk kenaikan 1 standar deviasi prediktor."


# ============================================================
# UNGGAH DATA
# ============================================================
uploaded = st.file_uploader(
    "Unggah dataset QSAR dalam format Excel (.xlsx) atau CSV (.csv)",
    type=["xlsx", "csv"],
    help=(
        "Gunakan dataset.xlsx dengan 41 descriptor dan target class."
    )
)

if uploaded is None:
    st.info("Silakan unggah dataset QSAR untuk membuka seluruh bagian A sampai J.")
    st.stop()

try:
    all_sheets = read_uploaded(uploaded)
except Exception as exc:
    st.error(f"File tidak dapat dibaca: {exc}")
    st.stop()

sheet_names = list(all_sheets.keys())
default_eda_sheet = (
    "Data_Lengkap_Asli_UCI"
    if "Data_Lengkap_Asli_UCI" in sheet_names
    else sheet_names[0]
)

eda_sheet_name = st.selectbox(
    "Pilih sheet untuk tampilan EDA",
    options=sheet_names,
    index=sheet_names.index(default_eda_sheet)
)

eda_df = all_sheets[eda_sheet_name].copy()
eda_df.columns = [str(col).strip() for col in eda_df.columns]

# Gunakan data sumber lengkap untuk pemeriksaan duplikasi jika tersedia.
if "Data_Lengkap_Asli_UCI" in all_sheets:
    source_name = "Data_Lengkap_Asli_UCI"
    source_df = all_sheets[source_name].copy()
else:
    source_name = eda_sheet_name
    source_df = eda_df.copy()

source_df.columns = [str(col).strip() for col in source_df.columns]

# ============================================================
# TAB A–J: dataset menggunakan seluruh 41 molecular descriptors
# ============================================================
tab_a, tab_b, tab_c, tab_d, tab_e, tab_f, tab_g, tab_h, tab_i, tab_j = st.tabs([
    "A. Persiapan Dataset",
    "B. Landasan Matematis",
    "C. Exploratory Data Analysis",
    "D. Data Preprocessing",
    "E. Pembentukan Model",
    "F. Evaluasi Performa Model",
    "G. Analisis Threshold",
    "H. Sistem Prediksi",
    "I. Interpretasi dan Kesimpulan",
    "J. Pengujian Aplikasi"
])

# ============================================================
# BAGIAN A - PERSIAPAN DATASET
# ============================================================
with tab_a:
    st.header("A. Persiapan Dataset")
    st.write(
        "Project ini menggunakan dataset QSAR Biodegradation dari UCI Machine Learning Repository. "
        "Dataset memuat hasil pengamatan biodegradasi eksperimental dan bukan data simulasi. "
        "Tujuan pemodelan adalah memperkirakan apakah suatu senyawa termasuk Ready Biodegradable (RB) "
        "atau Not Ready Biodegradable (NRB) berdasarkan seluruh 41 descriptor molekuler."
    )

    # Use the full source sheet when available; otherwise describe the uploaded model data.
    n_observations_a = len(source_df)
    n_total_columns_a = source_df.shape[1]
    has_full_descriptor_a = n_total_columns_a >= 42
    n_original_predictors_a = n_total_columns_a - 1
    n_model_predictors_a = len(FEATURES)
    numeric_model_features_a = int(
        source_df[FEATURES].apply(pd.to_numeric, errors="coerce").notna().any().sum()
    ) if all(col in source_df.columns for col in FEATURES) else 0

    meta_cols_a = st.columns(4)
    meta_cols_a[0].metric("Jumlah observasi", f"{n_observations_a:,}")
    meta_cols_a[1].metric(
        "Prediktor pada sumber",
        f"{n_original_predictors_a}" if has_full_descriptor_a else "Tidak lengkap"
    )
    meta_cols_a[2].metric("Prediktor model", f"{n_model_predictors_a}")
    meta_cols_a[3].metric("Prediktor numerik", f"{numeric_model_features_a}")

    st.subheader("1. Identitas dan sumber dataset")
    dataset_info_a = pd.DataFrame({
        "Informasi": [
            "Nama dataset",
            "Sumber",
            "Dataset ID",
            "Jumlah observasi pada sumber UCI",
            "Descriptor asli",
            "Target",
            "Jenis data",
            "Status simulasi",
            "Lisensi"
        ],
        "Keterangan": [
            "QSAR Biodegradation",
            "UCI Machine Learning Repository",
            "254",
            "1.055 observasi",
            "41 molecular descriptors",
            "Experimental class: RB atau NRB",
            "Data hasil pengamatan biodegradasi eksperimental",
            "Bukan data simulasi",
            "CC BY 4.0"
        ]
    })
    st.dataframe(dataset_info_a, use_container_width=True, hide_index=True)
    st.markdown(
        "**Sumber dataset:** [UCI Machine Learning Repository – QSAR Biodegradation]"
        "(https://archive.ics.uci.edu/dataset/254/qsar)  \n"
        "**DOI:** [10.24432/C5H60M](https://doi.org/10.24432/C5H60M)"
    )

    st.subheader("2. Perumusan masalah dan tujuan prediksi")
    st.write(
        "Permasalahan yang dikaji adalah bagaimana menggunakan karakteristik molekuler suatu senyawa "
        "untuk memperkirakan kategori biodegradabilitasnya. Model dibentuk sebagai supervised binary "
        "classification dengan seluruh 41 prediktor numerik dan satu target biner. Hasil model berupa "
        "probabilitas kelas RB dan NRB, kemudian probabilitas tersebut diubah menjadi label menggunakan threshold."
    )
    st.write(
        "Unit pengamatan adalah satu observasi senyawa pada dataset. Aplikasi tidak menggunakan nama, "
        "nomor identitas pribadi, atau informasi individu sebagai prediktor."
    )

    st.subheader("3. Prediktor dan target yang digunakan")
    kamus_a = all_sheets.get("Kamus_Variabel", pd.DataFrame())
    definition_lookup_a = {}
    kamus_name_col_a = (
        "Namavariabel" if "Namavariabel" in kamus_a.columns
        else "Nama variabel"
    )
    if not kamus_a.empty and kamus_name_col_a in kamus_a.columns:
        for _, row_a in kamus_a.iterrows():
            name_a = str(row_a.get(kamus_name_col_a, "")).strip()
            definition_a = row_a.get("KeteranganIndonesia", row_a.get("Keterangan Indonesia"))
            if pd.isna(definition_a) or not str(definition_a).strip():
                definition_a = row_a.get(
                    "DefinisisesuaiUCI",
                    row_a.get("Definisi sesuai UCI", "Descriptor QSAR")
                )
            definition_lookup_a[name_a] = str(definition_a)

    variable_definition_a = pd.DataFrame({
        "Variabel": FEATURES + [TARGET],
        "Peran": [f"Prediktor X{j}" for j in range(1, len(FEATURES) + 1)] + ["Target Y"],
        "Definisi": [
            definition_lookup_a.get(feature_a, "Molecular descriptor QSAR dari dataset UCI")
            for feature_a in FEATURES
        ] + ["Kategori biodegradabilitas: NRB = 0 dan RB = 1."],
        "Jenis": ["Numerik"] * len(FEATURES) + ["Biner"]
    })
    st.dataframe(variable_definition_a, use_container_width=True, hide_index=True)

    st.subheader("4. Pengkodean target dan distribusi kelas")
    try:
        y_a = encode_target(source_df[TARGET].dropna())
        dist_a = y_a.value_counts().reindex([0, 1], fill_value=0)
        total_a = int(dist_a.sum())
        target_distribution_a = pd.DataFrame({
            "Kode": [0, 1],
            "Kategori": ["Not Ready Biodegradable (NRB)", "Ready Biodegradable (RB)"],
            "Jumlah": [int(dist_a.loc[0]), int(dist_a.loc[1])],
            "Persentase (%)": [
                round(dist_a.loc[0] / total_a * 100, 2) if total_a else 0,
                round(dist_a.loc[1] / total_a * 100, 2) if total_a else 0
            ]
        })
        st.dataframe(target_distribution_a, use_container_width=True, hide_index=True)
        st.caption("Kode target: NRB = 0 (kelas negatif) dan RB = 1 (kelas positif).")
    except Exception as exc:
        st.error(f"Distribusi target tidak dapat ditampilkan: {exc}")

    st.subheader("5. Pemeriksaan kesesuaian dataset dengan ketentuan UAS")
    checks_a = [
        ("Jumlah pengamatan minimal 500", n_observations_a >= 500,
         f"{n_observations_a:,} observasi"),
        ("Minimal 5 prediktor", n_model_predictors_a >= 5,
         f"{n_model_predictors_a} prediktor digunakan"),
        ("Minimal 3 prediktor numerik", numeric_model_features_a >= 3,
         f"{numeric_model_features_a} prediktor numerik terdeteksi"),
        ("Target terdiri dari dua kelas", TARGET in source_df.columns and
         source_df[TARGET].dropna().nunique() == 2,
         "NRB dan RB" if TARGET in source_df.columns and source_df[TARGET].dropna().nunique() == 2 else "Periksa label target")
    ]
    checks_df_a = pd.DataFrame({
        "Ketentuan": [item[0] for item in checks_a],
        "Status": ["Memenuhi" if item[1] else "Belum memenuhi" for item in checks_a],
        "Hasil pemeriksaan": [item[2] for item in checks_a]
    })
    st.dataframe(checks_df_a, use_container_width=True, hide_index=True)
    if all(item[1] for item in checks_a):
        st.success("Dataset memenuhi persyaratan dasar dataset pada soal UAS.")
    else:
        st.warning("Ada persyaratan dataset yang belum terpenuhi. Periksa kembali file yang diunggah.")

    st.subheader("6. Pemetaan rubrik penilaian terhadap project")
    rubric_map_a = pd.DataFrame({
        "Komponen rubrik": [
            "Pemahaman dataset dan perumusan masalah",
            "Konsep dan formulasi matematis",
            "Exploratory Data Analysis",
            "Ketepatan preprocessing",
            "Pembentukan model regresi logistik",
            "Evaluasi performa model",
            "Analisis classification threshold",
            "Implementasi sistem prediksi",
            "Desain, interaktivitas dan pengujian aplikasi",
            "Interpretasi, dokumentasi dan kelengkapan file"
        ],
        "Bobot": ["5%", "15%", "10%", "10%", "15%", "15%", "10%", "10%", "5%", "5%"],
        "Bagian aplikasi/laporan": ["A", "B", "C", "D", "E", "F", "G", "H", "J", "I + dokumen pengumpulan"]
    })
    st.dataframe(rubric_map_a, use_container_width=True, hide_index=True)


# ============================================================
# BAGIAN B - LANDASAN MATEMATIS REGRESI LOGISTIK BINER
# ============================================================
with tab_b:
    st.header("B. Landasan Matematis Regresi Logistik Biner")
    st.write(
        "Bagian ini menjelaskan formulasi matematis yang digunakan untuk membangun model. "
        "Kelas positif ditetapkan sebagai Ready Biodegradable (RB = 1), sedangkan kelas negatif "
        "adalah Not Ready Biodegradable (NRB = 0)."
    )

    st.subheader("1. Model probabilitas dan kombinasi linear")
    st.write("Untuk observasi ke-i, kombinasi linear seluruh 41 prediktor dituliskan dalam bentuk umum sebagai:")
    st.latex(r"z_i = \beta_0 + \sum_{j=1}^{41} \beta_j x_{ij}")
    st.write(
        "β₀ merupakan intercept, βⱼ merupakan koefisien descriptor ke-j, dan xᵢⱼ "
        "merupakan nilai descriptor ke-j pada observasi ke-i. Seluruh 41 descriptor "
        "digunakan sebagai prediktor dan koefisien diestimasi dari data training."
    )

    st.subheader("2. Fungsi sigmoid")
    st.write("Fungsi sigmoid mengubah kombinasi linear menjadi probabilitas antara 0 dan 1:")
    st.latex(r"p_i = P(Y_i=1\mid X_i) = \frac{1}{1+e^{-z_i}}")
    st.write(
        "Nilai pᵢ merupakan probabilitas senyawa termasuk RB. Probabilitas kelas NRB diperoleh dari 1 − pᵢ."
    )

    st.subheader("3. Transformasi logit")
    st.write("Transformasi logit menyatakan logaritma odds kelas RB sebagai kombinasi linear prediktor:")
    st.latex(r"\operatorname{logit}(p_i)=\ln\left(\frac{p_i}{1-p_i}\right)=z_i")
    st.write("Odds merupakan perbandingan probabilitas RB terhadap probabilitas NRB.")

    st.subheader("4. Likelihood dan log-likelihood")
    st.write("Untuk data dengan n observasi dan target biner yᵢ, fungsi likelihood adalah:")
    st.latex(r"L(\boldsymbol{\beta})=\prod_{i=1}^{n} p_i^{y_i}(1-p_i)^{1-y_i}")
    st.write("Log-likelihood diperoleh dengan mengambil logaritma natural likelihood:")
    st.latex(r"\ell(\boldsymbol{\beta})=\sum_{i=1}^{n}\left[y_i\ln(p_i)+(1-y_i)\ln(1-p_i)\right]")

    st.subheader("5. Maximum Likelihood Estimation (MLE)")
    st.write("MLE menentukan parameter yang memaksimalkan likelihood atau log-likelihood data training:")
    st.latex(r"\widehat{\boldsymbol{\beta}}_{MLE}=\arg\max_{\boldsymbol{\beta}}\ell(\boldsymbol{\beta})")
    st.write(
        "Karena logaritma merupakan fungsi monoton naik, memaksimalkan likelihood setara dengan "
        "memaksimalkan log-likelihood. Dalam komputasi, optimasi dapat ditulis sebagai minimisasi "
        "negatif log-likelihood."
    )

    st.subheader("6. Binary Cross-Entropy")
    st.latex(r"BCE=-\frac{1}{n}\sum_{i=1}^{n}\left[y_i\ln(p_i)+(1-y_i)\ln(1-p_i)\right]")
    st.write(
        "Binary Cross-Entropy merupakan negatif rata-rata log-likelihood. Tanpa regularisasi, "
        "meminimalkan BCE memberikan estimasi parameter yang sama dengan memaksimalkan log-likelihood; "
        "perbedaan faktor rata-rata tidak mengubah titik optimum."
    )

    st.subheader("7. Koefisien regresi dan Odds Ratio")
    st.latex(r"OR_j=e^{\beta_j}")
    st.write(
        "Koefisien positif menunjukkan kenaikan prediktor berkaitan dengan kenaikan log-odds kelas RB, "
        "sedangkan koefisien negatif menunjukkan penurunan log-odds. OR > 1 berarti odds RB meningkat; "
        "OR < 1 berarti odds RB menurun; dan OR = 1 berarti odds tidak berubah."
    )
    st.warning(
        "Dalam aplikasi ini seluruh prediktor distandardisasi menggunakan StandardScaler. "
        "Karena itu, interpretasi koefisien dan OR mengacu pada kenaikan satu standar deviasi prediktor, "
        "dengan prediktor lain dianggap tetap."
    )

    st.subheader("8. Classification threshold")
    st.latex(r"\hat{y}_i=\begin{cases}1,&p_i\geq t\;(RB)\\0,&p_i<t\;(NRB)\end{cases}")
    st.write(
        "Threshold awal pada project ini adalah 0,50. Threshold yang lebih rendah cenderung meningkatkan "
        "jumlah prediksi RB, sedangkan threshold yang lebih tinggi membuat model lebih selektif dalam "
        "menetapkan kelas RB. Dampaknya dianalisis pada Bagian G."
    )

    st.subheader("9. Regularisasi L2 dan konfigurasi optimasi")
    st.write("Model menggunakan regularisasi L2 untuk membatasi besarnya koefisien:")
    st.latex(r"J(\boldsymbol{\beta})=BCE+\frac{\lambda}{2}\sum_{j=1}^{5}\beta_j^2")
    st.write(
        "Regularisasi menambahkan penalti pada koefisien agar model tidak menghasilkan nilai koefisien "
        "yang terlalu besar. Implementasi scikit-learn menggunakan LogisticRegression dengan solver "
        "lbfgs, penalty L2, C = 1,0, dan max_iter = 1000. Parameter C merupakan kebalikan dari kekuatan "
        "regularisasi: C lebih kecil berarti penalti lebih kuat, sedangkan C lebih besar berarti penalti lebih lemah."
    )
    st.caption(
        "Formulasi regularisasi di atas menjelaskan prinsip L2 secara umum. Implementasi numerik scikit-learn "
        "menggunakan parameter C pada fungsi optimasinya."
    )

    st.subheader("10. Hubungan MLE, BCE, dan regularisasi")
    st.write(
        "MLE memaksimalkan log-likelihood. Binary Cross-Entropy meminimalkan negatif rata-rata "
        "log-likelihood sehingga keduanya merupakan formulasi optimasi yang ekuivalen tanpa regularisasi. "
        "Ketika regularisasi L2 digunakan, fungsi objektif ditambah penalti koefisien. Dengan demikian, "
        "model yang dilatih merupakan regresi logistik dengan estimasi likelihood yang diberi regularisasi."
    )


# ============================================================
# BAGIAN C - EDA
# ============================================================
with tab_c:
    st.header("C. Exploratory Data Analysis")

    st.subheader("1. Tabel interaktif dataset")
    st.dataframe(eda_df, use_container_width=True, height=330)

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Jumlah pengamatan", f"{len(eda_df):,}")
    metric2.metric("Jumlah variabel", f"{eda_df.shape[1]:,}")
    metric3.metric("Total missing values", f"{int(eda_df.isna().sum().sum()):,}")

    st.subheader("2. Tipe data setiap variabel")
    dtype_table = pd.DataFrame({
        "Variabel": eda_df.columns,
        "Tipe data": eda_df.dtypes.astype(str).values,
        "Nilai terisi": eda_df.notna().sum().values
    })
    st.dataframe(dtype_table, use_container_width=True, hide_index=True)

    st.subheader("3. Missing values")
    missing_table = pd.DataFrame({
        "Variabel": eda_df.columns,
        "Jumlah missing": eda_df.isna().sum().values,
        "Persentase (%)": (eda_df.isna().mean().values * 100).round(2)
    })
    st.dataframe(missing_table, use_container_width=True, hide_index=True)

    numeric_cols = list(eda_df.select_dtypes(include=np.number).columns)
    if TARGET in numeric_cols:
        numeric_cols.remove(TARGET)

    st.subheader("4. Pemeriksaan duplikasi")
    dup1, dup2 = st.columns(2)
    dup1.metric("Baris identik seluruh kolom", f"{int(eda_df.duplicated().sum()):,}")
    if numeric_cols:
        dup2.metric(
            "Baris berulang pada prediktor numerik",
            f"{int(eda_df.duplicated(subset=numeric_cols).sum()):,}"
        )
    st.caption(
        "Baris dengan nilai prediktor yang sama belum tentu merupakan duplikasi observasi. "
        "Keputusan mempertahankan atau menghapus baris dijelaskan pada Bagian D; untuk dataset "
        "UCI ini, seluruh 1.055 observasi dipertahankan karena tidak tersedia ID senyawa untuk "
        "memastikan pengulangan sebagai kesalahan pencatatan."
    )

    st.subheader("5. Statistika deskriptif")
    if numeric_cols:
        st.dataframe(
            eda_df[numeric_cols].describe().T.round(4),
            use_container_width=True
        )
    else:
        st.info("Tidak ditemukan variabel numerik pada sheet yang dipilih.")

    st.subheader("6. Distribusi variabel numerik")
    selected_numeric = st.multiselect(
        "Pilih variabel numerik untuk ditampilkan",
        options=numeric_cols,
        default=numeric_cols[:6]
    )

    for start in range(0, len(selected_numeric), 2):
        chart_cols = st.columns(2)
        for chart_col, variable in zip(chart_cols, selected_numeric[start:start + 2]):
            fig, ax = plt.subplots(figsize=(5, 3))
            values = pd.to_numeric(eda_df[variable], errors="coerce").dropna()
            ax.hist(values, bins=18, edgecolor="black")
            ax.set_title(f"Distribusi {variable}")
            ax.set_xlabel(variable)
            ax.set_ylabel("Frekuensi")
            fig.tight_layout()
            chart_col.pyplot(fig, use_container_width=True)
            plt.close(fig)

    st.subheader("7. Distribusi kelas target")
    if TARGET in eda_df.columns:
        try:
            y_eda = encode_target(eda_df[TARGET])
            dist = distribution_table(y_eda, "Dataset EDA")
            st.dataframe(dist, use_container_width=True, hide_index=True)

            fig, ax = plt.subplots(figsize=(6, 3.5))
            bars = ax.bar(["NRB (0)", "RB (1)"], dist["Jumlah"], edgecolor="black")
            ax.set_title("Distribusi Kelas Target")
            ax.set_ylabel("Jumlah observasi")
            for bar, count, pct in zip(
                bars, dist["Jumlah"], dist["Persentase (%)"]
            ):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{count} ({pct:.2f}%)",
                    ha="center",
                    va="bottom"
                )
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        except Exception as exc:
            st.warning(f"Distribusi target tidak dapat ditampilkan: {exc}")

    st.subheader("8. Korelasi antarvariabel numerik")
    if len(numeric_cols) >= 2:
        correlation = eda_df[numeric_cols].corr()
        st.dataframe(correlation.round(3), use_container_width=True)

        fig, ax = plt.subplots(
            figsize=(max(7, len(numeric_cols) * 0.65),
                     max(6, len(numeric_cols) * 0.60))
        )
        image = ax.imshow(correlation.values, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(numeric_cols)))
        ax.set_xticklabels(numeric_cols, rotation=90, fontsize=7)
        ax.set_yticks(range(len(numeric_cols)))
        ax.set_yticklabels(numeric_cols, fontsize=7)
        ax.set_title("Heatmap Korelasi Pearson")
        fig.colorbar(image, ax=ax, label="Koefisien korelasi")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

# ============================================================
# PERSIAPAN DATA BERSAMA UNTUK BAGIAN D DAN E
# ============================================================
with tab_d:
    st.header("D. Data Preprocessing")
    st.caption(f"Sumber preprocessing: {source_name}")

    required_columns = FEATURES + [TARGET]
    missing_columns = [col for col in required_columns if col not in source_df.columns]

    if missing_columns:
        st.error(
            "Kolom yang diperlukan tidak ditemukan: "
            + ", ".join(missing_columns)
            + ". Aplikasi membutuhkan seluruh 41 descriptor QSAR dan kolom class."
        )
        st.warning(
            "Jika menggunakan dataset UCI, unggah dataset.xlsx "
            "dan pilih sheet Data_Lengkap_Asli_UCI atau Dataset_Model_UAS. "
            "Jika menggunakan CSV, pastikan file memiliki header kolom yang benar "
            "atau merupakan CSV UCI asli dengan 42 kolom sesuai urutan dataset."
        )
        st.caption("Kolom yang terbaca: " + ", ".join(map(str, source_df.columns)))
        st.stop()

    duplicate_count = int(source_df.duplicated().sum())
    cleaned_source = source_df.copy()
    st.write(
        f"Data sumber yang digunakan: {len(source_df):,} baris dan "
        f"{source_df.shape[1]} kolom."
    )
    st.info(
        f"Ditemukan {duplicate_count} baris yang identik pada seluruh kolom yang tersedia. "
        "Baris tersebut dipertahankan, bukan otomatis dihapus, karena dataset UCI tidak "
        "menyediakan ID senyawa untuk memastikan apakah pengulangan merupakan kesalahan "
        "pencatatan atau observasi yang memang tercatat demikian. Keputusan ini menjaga "
        "jumlah observasi tetap konsisten dengan sumber UCI (1.055 baris)."
    )
    st.write(
        "Baris dengan kombinasi 41 prediktor yang sama juga tidak otomatis dihapus, "
        "karena tidak tersedia identitas unik senyawa; untuk pembagian tetap dengan seed 3009, periksa bahwa kombinasi prediktor identik tidak melintasi subset."
    )

    missing_target = int(cleaned_source[TARGET].isna().sum())
    if missing_target:
        cleaned_source = cleaned_source.dropna(subset=[TARGET]).copy()
        st.warning(
            f"{missing_target} baris tanpa label target dihapus karena kelas aktual "
            "tidak diketahui."
        )

    try:
        y_all = encode_target(cleaned_source[TARGET])
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    X_all = cleaned_source[FEATURES].copy()
    for col in FEATURES:
        X_all[col] = pd.to_numeric(X_all[col], errors="coerce")

    st.subheader("1. Pemeriksaan missing values")
    missing_x = pd.DataFrame({
        "Prediktor": FEATURES,
        "Jumlah missing": [int(X_all[col].isna().sum()) for col in FEATURES],
        "Persentase (%)": [
            round(X_all[col].isna().mean() * 100, 2)
            for col in FEATURES
        ]
    })
    st.dataframe(missing_x, use_container_width=True, hide_index=True)

    if X_all.isna().sum().sum() == 0:
        st.success(
            "Tidak ada missing values pada 41 prediktor. SimpleImputer tetap "
            "disediakan dalam pipeline sebagai antisipasi input baru."
        )
    else:
        st.info(
            "Missing values pada prediktor akan diisi dengan median yang dipelajari "
            "dari data training saja."
        )

    st.subheader("2. Pemilihan prediktor dan target")
    st.info(
        "Seluruh 41 prediktor merupakan descriptor molekuler numerik dari dataset UCI. "
        "Karena seluruh prediktor bersifat numerik, one-hot encoding tidak diperlukan. "
        "Standardisasi diterapkan melalui StandardScaler di dalam pipeline. Variabel target "
        "class yang berkategori NRB/RB dikodekan menjadi NRB = 0 dan RB = 1."
    )
    feature_table = pd.DataFrame({
        "Variabel": FEATURES + [TARGET],
        "Peran": [f"Prediktor X{j}" for j in range(1, len(FEATURES) + 1)] + ["Target Y"],
        "Tipe": ["Numerik"] * len(FEATURES) + ["Biner"],
        "Definisi": [
            definition_lookup_a.get(feature_d, "Molecular descriptor QSAR dari UCI")
            for feature_d in FEATURES
        ] + ["NRB = 0 dan RB = 1"]
    })
    st.dataframe(feature_table, use_container_width=True, hide_index=True)

    st.write(f"Jumlah observasi setelah pembersihan: **{len(X_all):,}**")
    st.dataframe(
        distribution_table(y_all, "Data bersih"),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("3. Pembagian data untuk D dan E")
    st.write(
        "Pembagian data ditetapkan 80% training dan 20% testing. "
        "Empat digit terakhir NIM digunakan sebagai random_state, yaitu 3009."
    )

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_all,
            y_all,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y_all
        )
    except Exception as exc:
        st.error(f"Pembagian data gagal: {exc}")
        st.stop()

    split_table = pd.concat([
        distribution_table(y_train, "Training"),
        distribution_table(y_test, "Testing")
    ], ignore_index=True)

    col_train, col_test = st.columns(2)
    col_train.metric(
        "Data training",
        f"{len(X_train):,}",
        f"{len(X_train) / len(X_all) * 100:.1f}%"
    )
    col_test.metric(
        "Data testing",
        f"{len(X_test):,}",
        f"{len(X_test) / len(X_all) * 100:.1f}%"
    )
    st.dataframe(split_table, use_container_width=True, hide_index=True)

    st.subheader("4. Pipeline preprocessing")
    st.write(
        "StandardScaler digunakan karena descriptor memiliki rentang dan satuan yang berbeda. "
        "Standardisasi membuat prediktor berada pada skala yang sebanding sehingga proses estimasi "
        "koefisien regresi logistik dan interpretasi odds ratio dilakukan pada skala standar. "
        "Jika terdapat nilai prediktor yang kosong, SimpleImputer mengisinya menggunakan median "
        "yang dihitung dari data training. Pada dataset QSAR yang digunakan, pemeriksaan menunjukkan "
        "tidak terdapat missing values pada 41 prediktor, tetapi imputer tetap dimasukkan ke pipeline "
        "agar input baru dapat diproses secara konsisten."
    )
    st.code(
        "preprocessing_pipeline = Pipeline(steps=[\n"
        "    ('imputer', SimpleImputer(strategy='median')),\n"
        "    ('scaler', StandardScaler())\n"
        "])\n\n"
        "X_train_scaled = preprocessing_pipeline.fit_transform(X_train)\n"
        "X_test_scaled = preprocessing_pipeline.transform(X_test)",
        language="python"
    )

    preprocessing_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    X_train_scaled = preprocessing_pipeline.fit_transform(X_train)
    X_test_scaled = preprocessing_pipeline.transform(X_test)

    st.success(
        "Preprocessing di-fit hanya pada data training. Data testing hanya "
        "ditransformasikan menggunakan parameter dari training."
    )

    scaler = preprocessing_pipeline.named_steps["scaler"]
    scaler_table = pd.DataFrame({
        "Prediktor": FEATURES,
        "Mean training": scaler.mean_,
        "Scale training": scaler.scale_
    })
    st.dataframe(
        scaler_table.round(5),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("5. Pemeriksaan pencegahan data leakage")
    leakage_table = pd.DataFrame({
        "Pemeriksaan": [
            "Split dilakukan sebelum fit preprocessing",
            "Imputer di-fit hanya pada X_train",
            "StandardScaler di-fit hanya pada X_train",
            "X_test hanya menggunakan transform",
            "Target class tidak dimasukkan ke X",
            "Random state D dan E sama, yaitu 3009"
        ],
        "Status": ["Terpenuhi"] * 6
    })
    st.dataframe(
        leakage_table,
        use_container_width=True,
        hide_index=True
    )

    clean_download = X_all.copy()
    clean_download[TARGET] = y_all
    st.download_button(
        "Unduh dataset bersih (CSV)",
        data=clean_download.to_csv(index=False).encode("utf-8-sig"),
        file_name="QSAR_Biodegradation_Preprocessed.csv",
        mime="text/csv"
    )

# ============================================================
# BAGIAN E - PEMBENTUKAN MODEL REGRESI LOGISTIK BINER
# ============================================================
with tab_e:
    st.header("E. Pembentukan Model Regresi Logistik Biner")
    st.write(
        "Model memprediksi probabilitas suatu senyawa termasuk Ready Biodegradable (RB = 1) "
        "berdasarkan seluruh 41 descriptor molekuler."
    )

    required_columns = FEATURES + [TARGET]
    missing_columns = [col for col in required_columns if col not in source_df.columns]

    if missing_columns:
        st.error(
            "Kolom model tidak tersedia: " + ", ".join(missing_columns)
        )
        st.stop()

    # Pembersihan dan pemilihan data diulang secara deterministik agar tab E
    # tetap dapat berdiri sendiri dan memakai pembagian yang sama dengan tab D.
    model_source = source_df.copy()

    # Duplicate rows are retained to preserve all source UCI observations.

    model_source = model_source.dropna(subset=[TARGET]).copy()

    try:
        y_model = encode_target(model_source[TARGET])
    except Exception as exc:
        st.error(f"Target tidak dapat diproses: {exc}")
        st.stop()

    X_model = model_source[FEATURES].copy()
    for col in FEATURES:
        X_model[col] = pd.to_numeric(X_model[col], errors="coerce")

    if y_model.nunique() != 2:
        st.error("Model memerlukan dua kelas target, yaitu 0 dan 1.")
        st.stop()

    try:
        X_train_e, X_test_e, y_train_e, y_test_e = train_test_split(
            X_model,
            y_model,
            test_size=0.20,
            random_state=3009,
            stratify=y_model
        )
    except Exception as exc:
        st.error(f"Train-test split gagal: {exc}")
        st.stop()

    st.subheader("1. Konfigurasi pembagian data")
    c1, c2, c3 = st.columns(3)
    c1.metric("Training", f"{len(X_train_e):,}")
    c2.metric("Testing", f"{len(X_test_e):,}")
    c3.metric("Random state", "3009")

    st.dataframe(
        pd.concat([
            distribution_table(y_train_e, "Training"),
            distribution_table(y_test_e, "Testing")
        ], ignore_index=True),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("2. Konfigurasi model")
    config_table = pd.DataFrame({
        "Komponen": [
            "Metode",
            "Preprocessing",
            "Model",
            "Solver / algoritma optimasi",
            "Regularisasi",
            "Parameter C",
            "Iterasi maksimum",
            "Random state pembagian",
            "Threshold awal",
            "Kelas positif"
        ],
        "Konfigurasi": [
            "Regresi Logistik Biner",
            "SimpleImputer median + StandardScaler",
            "LogisticRegression",
            "lbfgs",
            "L2",
            "1.0",
            "1000",
            "3009",
            "0.50",
            "RB = 1"
        ]
    })
    st.dataframe(config_table, use_container_width=True, hide_index=True)

    st.caption(
        "C = 1.0 merupakan kekuatan invers regularisasi pada scikit-learn. "
        "Regularisasi L2 digunakan sebagai pengaturan default eksplisit. "
        "Solver lbfgs mengoptimalkan fungsi objektif secara numerik."
    )

    st.subheader("3. Pelatihan model dengan Pipeline")
    st.code(
        "model_pipeline = Pipeline(steps=[\n"
        "    ('imputer', SimpleImputer(strategy='median')),\n"
        "    ('scaler', StandardScaler()),\n"
        "    ('logistic_regression', LogisticRegression(\n"
        "        solver='lbfgs',\n"
        "        l1_ratio=0.0,\n"
        "        C=1.0,\n"
        "        max_iter=1000\n"
        "    ))\n"
        "])\n\n"
        "model_pipeline.fit(X_train, y_train)\n"
        "probabilitas = model_pipeline.predict_proba(X_test)",
        language="python"
    )

    model_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("logistic_regression", LogisticRegression(
            solver="lbfgs",
            l1_ratio=0.0,
            C=1.0,
            max_iter=1000
        ))
    ])

    try:
        model_pipeline.fit(X_train_e, y_train_e)
    except Exception as exc:
        st.error(f"Pelatihan model gagal: {exc}")
        st.stop()

    st.success(
        "Model berhasil dilatih. Imputer, StandardScaler, dan Logistic Regression "
        "di-fit hanya menggunakan data training."
    )

    logistic_model = model_pipeline.named_steps["logistic_regression"]
    st.write(f"Jumlah iterasi optimasi: **{int(logistic_model.n_iter_[0])}**")
    st.write(f"Status konvergensi: **{'Tercapai' if logistic_model.n_iter_[0] < 1000 else 'Periksa batas iterasi'}**")

    st.subheader("4. Intercept dan koefisien regresi")
    intercept = float(logistic_model.intercept_[0])
    coefficients = logistic_model.coef_[0]

    st.metric("Intercept (β₀)", f"{intercept:.6f}")

    coefficient_table = pd.DataFrame({
        "Prediktor": FEATURES,
        "Koefisien (β)": coefficients
    })
    st.dataframe(
        coefficient_table.round(6),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Koefisien positif menunjukkan hubungan dengan peningkatan log-odds kelas RB (1), "
        "sedangkan koefisien negatif menunjukkan hubungan dengan penurunan log-odds kelas RB (1), "
        "dengan prediktor lain dianggap tetap."
    )

    st.subheader("5. Odds Ratio dan interpretasi")
    odds_ratios = np.exp(coefficients)

    odds_table = pd.DataFrame({
        "Prediktor": FEATURES,
        "Koefisien (β)": coefficients,
        "Odds Ratio (exp(β))": odds_ratios,
        "Interpretasi": [odds_interpretation(value) for value in odds_ratios]
    })
    st.dataframe(
        odds_table.round({
            "Koefisien (β)": 6,
            "Odds Ratio (exp(β))": 6
        }),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Karena prediktor distandardisasi, Odds Ratio diinterpretasikan untuk kenaikan "
        "1 standar deviasi pada prediktor, bukan kenaikan satu unit pada skala asli. "
        "Interpretasi ini bersifat asosiasi dalam model, bukan bukti hubungan sebab-akibat."
    )

    st.subheader("6. Prediksi probabilitas pada data testing")
    threshold = st.number_input(
        "Classification threshold",
        min_value=0.01,
        max_value=0.99,
        value=0.50,
        step=0.01,
        format="%.2f"
    )

    probabilities = model_pipeline.predict_proba(X_test_e)
    class_order = list(model_pipeline.named_steps["logistic_regression"].classes_)
    positive_position = class_order.index(1)
    negative_position = class_order.index(0)

    prob_nrb = probabilities[:, negative_position]
    prob_rb = probabilities[:, positive_position]
    predictions = (prob_rb >= threshold).astype(int)

    prediction_table = X_test_e.copy()
    prediction_table["class_aktual"] = y_test_e
    prediction_table["Probabilitas_NRB_0"] = prob_nrb
    prediction_table["Probabilitas_RB_1"] = prob_rb
    prediction_table["Prediksi_class"] = predictions
    prediction_table["Hasil"] = np.where(predictions == 1, "RB", "NRB")

    st.write(
        f"Prediksi dilakukan terhadap **{len(X_test_e):,} observasi testing** "
        f"dengan threshold **{threshold:.2f}**."
    )
    st.dataframe(
        prediction_table.round(5),
        use_container_width=True,
        height=400
    )

    st.subheader("7. Ringkasan hasil prediksi")
    summary = pd.DataFrame({
        "Komponen": [
            "Jumlah data testing",
            "Threshold",
            "Prediksi NRB (0)",
            "Prediksi RB (1)",
            "Kelas positif"
        ],
        "Hasil": [
            len(X_test_e),
            threshold,
            int((predictions == 0).sum()),
            int((predictions == 1).sum()),
            "RB (1)"
        ]
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.download_button(
        "Unduh hasil prediksi testing (CSV)",
        data=prediction_table.to_csv(index=True).encode("utf-8-sig"),
        file_name="QSAR_Hasil_Prediksi_Testing.csv",
        mime="text/csv"
    )

    st.subheader("8. Ringkasan pencegahan data leakage")
    leakage_e = pd.DataFrame({
        "Tahapan": [
            "Train-test split",
            "Imputasi median",
            "Standardisasi",
            "Pelatihan Logistic Regression",
            "Prediksi testing"
        ],
        "Pelaksanaan": [
            "80:20, stratified, random_state=3009",
            "Fit hanya pada X_train",
            "Fit hanya pada X_train",
            "Fit menggunakan X_train dan y_train",
            "Testing hanya diproses dan diprediksi"
        ],
        "Status": ["Sesuai"] * 5
    })
    st.dataframe(leakage_e, use_container_width=True, hide_index=True)

    st.warning(
        "Catatan: hasil di bagian E merupakan pembentukan model dan prediksi testing. "
        "Confusion matrix, accuracy, precision, recall, specificity, F1-score, ROC, dan "
        "ROC-AUC akan dibahas pada Bagian F."
    )


# ============================================================
# BAGIAN F - EVALUASI PERFORMA MODEL
# ============================================================
with tab_f:
    st.header("F. Evaluasi Performa Model")
    st.write(
        "Evaluasi dilakukan menggunakan data testing yang sama dengan Bagian E. "
        "Kelas positif (Y = 1) adalah Ready Biodegradable (RB), sedangkan kelas "
        "negatif (Y = 0) adalah Not Ready Biodegradable (NRB)."
    )

    required_columns_f = FEATURES + [TARGET]
    missing_columns_f = [
        col for col in required_columns_f if col not in source_df.columns
    ]

    if missing_columns_f:
        st.error(
            "Kolom yang diperlukan untuk evaluasi tidak tersedia: "
            + ", ".join(missing_columns_f)
        )
    else:
        # Siapkan ulang data secara deterministik agar F memakai pembagian
        # yang identik dengan Bagian D dan E.
        evaluation_source = source_df.copy()

        # Duplicate rows are retained to preserve all source UCI observations.

        evaluation_source = evaluation_source.dropna(
            subset=[TARGET]
        ).copy()

        try:
            y_evaluation = encode_target(evaluation_source[TARGET])
            X_evaluation = evaluation_source[FEATURES].copy()

            for col in FEATURES:
                X_evaluation[col] = pd.to_numeric(
                    X_evaluation[col], errors="coerce"
                )

            if y_evaluation.nunique() != 2:
                raise ValueError(
                    "Target harus memiliki dua kelas, yaitu NRB (0) dan RB (1)."
                )

            X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(
                X_evaluation,
                y_evaluation,
                test_size=0.20,
                random_state=3009,
                stratify=y_evaluation
            )

            # Pipeline yang sama seperti Bagian E.
            evaluation_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("logistic_regression", LogisticRegression(
                    solver="lbfgs",
                    l1_ratio=0.0,
                    C=1.0,
                    max_iter=1000
                ))
            ])

            # Fit hanya pada training; testing hanya untuk prediksi/evaluasi.
            evaluation_pipeline.fit(X_train_f, y_train_f)

            probabilities_f = evaluation_pipeline.predict_proba(X_test_f)
            classes_f = list(
                evaluation_pipeline.named_steps["logistic_regression"].classes_
            )
            positive_index_f = classes_f.index(1)
            probability_rb_f = probabilities_f[:, positive_index_f]

            threshold_f = 0.50
            prediction_f = (probability_rb_f >= threshold_f).astype(int)

            st.subheader("1. Pembagian data evaluasi")
            metric_cols = st.columns(3)
            metric_cols[0].metric("Data training", f"{len(X_train_f):,}")
            metric_cols[1].metric("Data testing", f"{len(X_test_f):,}")
            metric_cols[2].metric("Threshold awal", "0,50")

            st.caption(
                "Pembagian data: 80% training dan 20% testing, stratified "
                "splitting, random_state = 3009. Model di-fit ulang hanya pada "
                "training dengan konfigurasi yang sama seperti Bagian E."
            )

            # Fungsi metrik dengan penanganan penyebut nol.
            def calculate_metrics_f(y_true, y_pred):
                cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
                tn, fp, fn, tp = cm.ravel()

                def safe_ratio(numerator, denominator):
                    return (
                        float(numerator / denominator)
                        if denominator != 0
                        else 0.0
                    )

                accuracy = safe_ratio(tp + tn, tp + tn + fp + fn)
                precision = safe_ratio(tp, tp + fp)
                recall = safe_ratio(tp, tp + fn)
                specificity = safe_ratio(tn, tn + fp)
                f1 = safe_ratio(
                    2 * precision * recall,
                    precision + recall
                )

                return {
                    "confusion_matrix": cm,
                    "TN": int(tn),
                    "FP": int(fp),
                    "FN": int(fn),
                    "TP": int(tp),
                    "Accuracy": accuracy,
                    "Precision": precision,
                    "Recall / Sensitivity": recall,
                    "Specificity": specificity,
                    "F1-score": f1
                }

            model_metrics_f = calculate_metrics_f(
                y_test_f, prediction_f
            )

            st.subheader("2. Confusion Matrix")
            st.write(
                "Baris menunjukkan kelas aktual dan kolom menunjukkan kelas prediksi."
            )
            cm_table_f = pd.DataFrame(
                model_metrics_f["confusion_matrix"],
                index=["Aktual NRB (0)", "Aktual RB (1)"],
                columns=["Prediksi NRB (0)", "Prediksi RB (1)"]
            )
            st.dataframe(cm_table_f, use_container_width=True)

            tn_f = model_metrics_f["TN"]
            fp_f = model_metrics_f["FP"]
            fn_f = model_metrics_f["FN"]
            tp_f = model_metrics_f["TP"]

            st.markdown(
                f"""
                - **True Negative (TN) = {tn_f}**: senyawa NRB diprediksi NRB.
                - **False Positive (FP) = {fp_f}**: senyawa NRB diprediksi RB.
                - **False Negative (FN) = {fn_f}**: senyawa RB diprediksi NRB.
                - **True Positive (TP) = {tp_f}**: senyawa RB diprediksi RB.
                """
            )

            st.subheader("3. Hasil metrik evaluasi")
            metrics_order_f = [
                "Accuracy",
                "Precision",
                "Recall / Sensitivity",
                "Specificity",
                "F1-score"
            ]
            metric_display_f = pd.DataFrame({
                "Metrik": metrics_order_f,
                "Nilai": [
                    model_metrics_f[name] for name in metrics_order_f
                ],
                "Persentase (%)": [
                    model_metrics_f[name] * 100 for name in metrics_order_f
                ]
            })
            st.dataframe(
                metric_display_f.round(4),
                use_container_width=True,
                hide_index=True
            )

            score_cols_f = st.columns(5)
            for col, name in zip(score_cols_f, metrics_order_f):
                col.metric(
                    name,
                    f"{model_metrics_f[name] * 100:.2f}%"
                )

            st.subheader("4. Rumus dan interpretasi metrik")
            formulas_f = pd.DataFrame({
                "Metrik": [
                    "Accuracy",
                    "Precision",
                    "Recall / Sensitivity",
                    "Specificity",
                    "F1-score"
                ],
                "Rumus": [
                    "(TP + TN) / (TP + TN + FP + FN)",
                    "TP / (TP + FP)",
                    "TP / (TP + FN)",
                    "TN / (TN + FP)",
                    "2 × Precision × Recall / (Precision + Recall)"
                ],
                "Makna": [
                    "Proporsi seluruh prediksi yang benar.",
                    "Proporsi prediksi RB yang benar-benar RB.",
                    "Proporsi seluruh RB aktual yang berhasil dikenali.",
                    "Proporsi seluruh NRB aktual yang berhasil dikenali.",
                    "Rata-rata harmonik precision dan recall."
                ]
            })
            st.dataframe(
                formulas_f,
                use_container_width=True,
                hide_index=True
            )

            if (tp_f + fp_f) == 0:
                st.warning(
                    "Precision memiliki penyebut nol karena model tidak memprediksi "
                    "kelas RB. Nilai ditetapkan 0 agar hasil tetap terdefinisi "
                    "dalam laporan aplikasi."
                )
            if (tp_f + fn_f) == 0:
                st.warning(
                    "Recall memiliki penyebut nol karena tidak terdapat kelas RB "
                    "aktual pada data testing. Nilai ditetapkan 0."
                )
            if (tn_f + fp_f) == 0:
                st.warning(
                    "Specificity memiliki penyebut nol karena tidak terdapat "
                    "kelas NRB aktual pada data testing. Nilai ditetapkan 0."
                )
            if (
                model_metrics_f["Precision"]
                + model_metrics_f["Recall / Sensitivity"]
            ) == 0:
                st.warning(
                    "F1-score memiliki penyebut nol karena precision dan recall "
                    "sama-sama nol. Nilai ditetapkan 0."
                )

            st.subheader("5. Classification Report")
            report_f = classification_report(
                y_test_f,
                prediction_f,
                labels=[0, 1],
                target_names=["NRB (0)", "RB (1)"],
                output_dict=True,
                zero_division=0
            )
            report_table_f = pd.DataFrame(report_f).transpose()
            st.dataframe(
                report_table_f.round(4),
                use_container_width=True
            )

            st.subheader("6. Kurva ROC dan ROC-AUC")
            st.write(
                "Kurva ROC menggambarkan hubungan True Positive Rate (sensitivity) "
                "dan False Positive Rate (1 − specificity) pada berbagai threshold. "
                "ROC-AUC dihitung menggunakan probabilitas kelas positif RB (1), "
                "bukan label prediksi 0/1."
            )

            if y_test_f.nunique() == 2:
                fpr_f, tpr_f, thresholds_roc_f = roc_curve(
                    y_test_f,
                    probability_rb_f,
                    pos_label=1
                )
                auc_f = roc_auc_score(
                    y_test_f,
                    probability_rb_f
                )

                fig_roc_f, ax_roc_f = plt.subplots(figsize=(7, 5))
                ax_roc_f.plot(
                    fpr_f,
                    tpr_f,
                    label=f"Regresi Logistik (AUC = {auc_f:.4f})"
                )
                ax_roc_f.plot(
                    [0, 1],
                    [0, 1],
                    linestyle="--",
                    label="Klasifikasi acak"
                )
                ax_roc_f.set_xlabel("False Positive Rate (1 - Specificity)")
                ax_roc_f.set_ylabel("True Positive Rate (Sensitivity)")
                ax_roc_f.set_title("Receiver Operating Characteristic (ROC)")
                ax_roc_f.set_xlim(0, 1)
                ax_roc_f.set_ylim(0, 1.02)
                ax_roc_f.legend(loc="lower right")
                ax_roc_f.grid(alpha=0.25)
                fig_roc_f.tight_layout()
                st.pyplot(fig_roc_f, use_container_width=True)
                plt.close(fig_roc_f)

                st.metric("ROC-AUC", f"{auc_f:.4f}")
                st.caption(
                    "ROC-AUC mengukur kemampuan model membedakan kelas RB dan NRB "
                    "pada berbagai threshold. Nilai yang lebih tinggi menunjukkan "
                    "kemampuan pemeringkatan kelas yang lebih baik."
                )
            else:
                st.warning(
                    "ROC-AUC tidak dapat dihitung karena data testing hanya "
                    "memiliki satu kelas."
                )

            st.subheader("7. Perbandingan dengan baseline kelas mayoritas")
            majority_class_f = int(y_train_f.value_counts().idxmax())
            baseline_prediction_f = np.full(
                len(y_test_f),
                majority_class_f,
                dtype=int
            )
            baseline_metrics_f = calculate_metrics_f(
                y_test_f,
                baseline_prediction_f
            )

            majority_name_f = (
                "RB (1)" if majority_class_f == 1 else "NRB (0)"
            )
            st.write(
                f"Baseline ditentukan dari kelas mayoritas data training, yaitu "
                f"**{majority_name_f}**. Seluruh observasi testing diprediksi "
                f"sebagai kelas tersebut."
            )

            comparison_names_f = [
                "Accuracy",
                "Precision",
                "Recall / Sensitivity",
                "Specificity",
                "F1-score"
            ]
            comparison_f = pd.DataFrame({
                "Metrik": comparison_names_f,
                "Regresi Logistik": [
                    model_metrics_f[name] for name in comparison_names_f
                ],
                "Baseline Mayoritas": [
                    baseline_metrics_f[name] for name in comparison_names_f
                ]
            })
            comparison_f["Regresi Logistik (%)"] = (
                comparison_f["Regresi Logistik"] * 100
            )
            comparison_f["Baseline Mayoritas (%)"] = (
                comparison_f["Baseline Mayoritas"] * 100
            )
            st.dataframe(
                comparison_f[
                    [
                        "Metrik",
                        "Regresi Logistik (%)",
                        "Baseline Mayoritas (%)"
                    ]
                ].round(2),
                use_container_width=True,
                hide_index=True
            )

            st.subheader("8. Interpretasi perbandingan")
            accuracy_difference_f = (
                model_metrics_f["Accuracy"]
                - baseline_metrics_f["Accuracy"]
            ) * 100

            if accuracy_difference_f > 0:
                st.success(
                    f"Accuracy regresi logistik lebih tinggi {accuracy_difference_f:.2f} "
                    "poin persentase dibanding baseline kelas mayoritas."
                )
            elif accuracy_difference_f < 0:
                st.warning(
                    f"Accuracy regresi logistik lebih rendah "
                    f"{abs(accuracy_difference_f):.2f} poin persentase dibanding "
                    "baseline kelas mayoritas."
                )
            else:
                st.info(
                    "Accuracy regresi logistik sama dengan baseline kelas mayoritas."
                )

            st.caption(
                "Perbandingan dilakukan pada data testing yang sama. Baseline "
                "ditentukan hanya dari distribusi kelas pada data training, bukan "
                "dari data testing."
            )

            # Unduhan hasil evaluasi.
            evaluation_output_f = X_test_f.copy()
            evaluation_output_f["class_aktual"] = y_test_f
            evaluation_output_f["probabilitas_RB"] = probability_rb_f
            evaluation_output_f["prediksi_regresi_logistik"] = prediction_f
            evaluation_output_f["prediksi_baseline"] = baseline_prediction_f

            st.download_button(
                "Unduh hasil evaluasi testing (CSV)",
                data=evaluation_output_f.to_csv(
                    index=True
                ).encode("utf-8-sig"),
                file_name="QSAR_Evaluasi_Bagian_F.csv",
                mime="text/csv"
            )

        except Exception as exc:
            st.error(f"Evaluasi Bagian F tidak dapat dijalankan: {exc}")
            st.info(
                "Periksa apakah dataset memiliki seluruh 41 prediktor numerik "
                "dan target class dengan dua kategori NRB/RB."
            )


# ============================================================
# BAGIAN G - ANALISIS CLASSIFICATION THRESHOLD
# ============================================================
with tab_g:
    st.header("G. Analisis Classification Threshold")
    st.write(
        "Bagian ini membandingkan dampak penggunaan threshold 0,30; 0,50; dan "
        "0,70 terhadap hasil klasifikasi biodegradabilitas. Kelas positif (Y = 1) "
        "adalah Ready Biodegradable (RB), sedangkan kelas negatif (Y = 0) adalah "
        "Not Ready Biodegradable (NRB)."
    )

    st.info(
        "Perbandingan threshold 0,30; 0,50; dan 0,70 pada data testing digunakan "
        "untuk analisis deskriptif sesuai instruksi UAS. Hasil testing tidak "
        "digunakan untuk memilih threshold optimal."
    )

    required_columns_g = FEATURES + [TARGET]
    missing_columns_g = [
        col for col in required_columns_g if col not in source_df.columns
    ]

    if missing_columns_g:
        st.error(
            "Kolom yang diperlukan untuk analisis threshold tidak tersedia: "
            + ", ".join(missing_columns_g)
        )
    else:
        try:
            # Siapkan dataset secara deterministik sama seperti Bagian D-F.
            threshold_source = source_df.copy()

            # Duplicate rows are retained to preserve all source UCI observations.

            threshold_source = threshold_source.dropna(
                subset=[TARGET]
            ).copy()

            y_threshold = encode_target(threshold_source[TARGET])
            X_threshold = threshold_source[FEATURES].copy()

            for col in FEATURES:
                X_threshold[col] = pd.to_numeric(
                    X_threshold[col], errors="coerce"
                )

            if y_threshold.nunique() != 2:
                raise ValueError(
                    "Target harus memiliki dua kelas: NRB (0) dan RB (1)."
                )

            X_train_g, X_test_g, y_train_g, y_test_g = train_test_split(
                X_threshold,
                y_threshold,
                test_size=0.20,
                random_state=3009,
                stratify=y_threshold
            )

            # Fit model dan preprocessing hanya pada training.
            threshold_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("logistic_regression", LogisticRegression(
                    solver="lbfgs",
                    l1_ratio=0.0,
                    C=1.0,
                    max_iter=1000
                ))
            ])
            threshold_pipeline.fit(X_train_g, y_train_g)

            probabilities_g = threshold_pipeline.predict_proba(X_test_g)
            classes_g = list(
                threshold_pipeline.named_steps["logistic_regression"].classes_
            )
            positive_index_g = classes_g.index(1)
            probability_rb_g = probabilities_g[:, positive_index_g]

            st.subheader("1. Pengaturan data dan model")
            info_cols_g = st.columns(3)
            info_cols_g[0].metric("Data training", f"{len(X_train_g):,}")
            info_cols_g[1].metric("Data testing", f"{len(X_test_g):,}")
            info_cols_g[2].metric("Random state", "3009")

            st.caption(
                "Model menggunakan konfigurasi yang sama dengan Bagian E dan F: "
                "SimpleImputer median, StandardScaler, Logistic Regression "
                "dengan solver lbfgs, regularisasi L2, C = 1,0, dan max_iter = 1000."
            )

            def threshold_metrics_g(y_true, y_pred):
                cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
                tn, fp, fn, tp = cm.ravel()

                def safe_div_g(num, den):
                    return float(num / den) if den != 0 else 0.0

                accuracy = safe_div_g(tp + tn, tp + tn + fp + fn)
                precision = safe_div_g(tp, tp + fp)
                recall = safe_div_g(tp, tp + fn)
                specificity = safe_div_g(tn, tn + fp)
                f1 = safe_div_g(
                    2 * precision * recall,
                    precision + recall
                )

                return {
                    "TN": int(tn),
                    "FP": int(fp),
                    "FN": int(fn),
                    "TP": int(tp),
                    "Accuracy": accuracy,
                    "Precision": precision,
                    "Recall": recall,
                    "Specificity": specificity,
                    "F1-score": f1,
                    "Confusion Matrix": cm
                }

            # ------------------------------------------------
            # Threshold tetap yang diwajibkan: 0.3, 0.5, 0.7
            # ------------------------------------------------
            fixed_thresholds_g = [0.30, 0.50, 0.70]
            fixed_results_g = {}

            for threshold_value_g in fixed_thresholds_g:
                pred_g = (
                    probability_rb_g >= threshold_value_g
                ).astype(int)
                fixed_results_g[threshold_value_g] = threshold_metrics_g(
                    y_test_g, pred_g
                )

            st.subheader("2. Perbandingan tiga threshold")
            comparison_rows_g = []

            for threshold_value_g in fixed_thresholds_g:
                result_g = fixed_results_g[threshold_value_g]
                comparison_rows_g.append({
                    "Threshold": threshold_value_g,
                    "TN": result_g["TN"],
                    "FP": result_g["FP"],
                    "FN": result_g["FN"],
                    "TP": result_g["TP"],
                    "Accuracy": result_g["Accuracy"],
                    "Precision": result_g["Precision"],
                    "Recall": result_g["Recall"],
                    "Specificity": result_g["Specificity"],
                    "F1-score": result_g["F1-score"]
                })

            comparison_df_g = pd.DataFrame(comparison_rows_g)
            st.dataframe(
                comparison_df_g.style.format({
                    "Threshold": "{:.2f}",
                    "Accuracy": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "Specificity": "{:.4f}",
                    "F1-score": "{:.4f}"
                }),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Accuracy, precision, recall, specificity, dan F1-score ditampilkan "
                "dalam skala 0 sampai 1. TN, FP, FN, dan TP merupakan jumlah observasi."
            )

            # ------------------------------------------------
            # Confusion matrix untuk setiap threshold
            # ------------------------------------------------
            st.subheader("3. Confusion Matrix setiap threshold")
            matrix_columns_g = st.columns(3)

            for col_g, threshold_value_g in zip(
                matrix_columns_g, fixed_thresholds_g
            ):
                result_g = fixed_results_g[threshold_value_g]
                cm_df_g = pd.DataFrame(
                    result_g["Confusion Matrix"],
                    index=["Aktual NRB (0)", "Aktual RB (1)"],
                    columns=["Prediksi NRB (0)", "Prediksi RB (1)"]
                )
                with col_g:
                    st.markdown(f"**Threshold {threshold_value_g:.1f}**")
                    st.dataframe(
                        cm_df_g,
                        use_container_width=True
                    )

            # ------------------------------------------------
            # Pengaturan threshold interaktif
            # ------------------------------------------------
            st.subheader("4. Pengaturan threshold interaktif")
            selected_threshold_g = st.slider(
                "Geser threshold untuk melihat perubahan klasifikasi",
                min_value=0.01,
                max_value=0.99,
                value=0.50,
                step=0.01,
                key="interactive_threshold_g"
            )

            selected_prediction_g = (
                probability_rb_g >= selected_threshold_g
            ).astype(int)
            selected_metrics_g = threshold_metrics_g(
                y_test_g,
                selected_prediction_g
            )

            selected_cols_g = st.columns(5)
            selected_cols_g[0].metric(
                "Accuracy",
                f"{selected_metrics_g['Accuracy'] * 100:.2f}%"
            )
            selected_cols_g[1].metric(
                "Precision",
                f"{selected_metrics_g['Precision'] * 100:.2f}%"
            )
            selected_cols_g[2].metric(
                "Recall",
                f"{selected_metrics_g['Recall'] * 100:.2f}%"
            )
            selected_cols_g[3].metric(
                "Specificity",
                f"{selected_metrics_g['Specificity'] * 100:.2f}%"
            )
            selected_cols_g[4].metric(
                "F1-score",
                f"{selected_metrics_g['F1-score'] * 100:.2f}%"
            )

            st.write(
                f"Pada threshold **{selected_threshold_g:.2f}**, model "
                f"mengklasifikasikan {int((selected_prediction_g == 1).sum())} "
                f"observasi sebagai RB dan "
                f"{int((selected_prediction_g == 0).sum())} observasi sebagai NRB."
            )

            selected_cm_g = pd.DataFrame(
                selected_metrics_g["Confusion Matrix"],
                index=["Aktual NRB (0)", "Aktual RB (1)"],
                columns=["Prediksi NRB (0)", "Prediksi RB (1)"]
            )
            st.dataframe(
                selected_cm_g,
                use_container_width=True
            )

            # ------------------------------------------------
            # Dampak pada FP dan FN
            # ------------------------------------------------
            st.subheader("5. Analisis kesalahan klasifikasi")
            error_rows_g = []

            for threshold_value_g in fixed_thresholds_g:
                result_g = fixed_results_g[threshold_value_g]
                error_rows_g.append({
                    "Threshold": threshold_value_g,
                    "False Positive (FP)": result_g["FP"],
                    "False Negative (FN)": result_g["FN"],
                    "Total kesalahan (FP + FN)": (
                        result_g["FP"] + result_g["FN"]
                    )
                })

            error_df_g = pd.DataFrame(error_rows_g)
            st.dataframe(
                error_df_g,
                use_container_width=True,
                hide_index=True
            )

            st.markdown(
                """
                **Makna kesalahan klasifikasi:**

                - **False Positive (FP):** senyawa yang sebenarnya NRB (0), tetapi
                  diprediksi RB (1).
                - **False Negative (FN):** senyawa yang sebenarnya RB (1), tetapi
                  diprediksi NRB (0).
                - Ketika threshold diturunkan, lebih banyak observasi dapat
                  diklasifikasikan sebagai RB. Hal ini dapat meningkatkan recall,
                  tetapi juga dapat menambah FP.
                - Ketika threshold dinaikkan, model menjadi lebih selektif dalam
                  memprediksi RB. Hal ini dapat mengurangi FP, tetapi berpotensi
                  menambah FN dan menurunkan recall.
                """
            )

            # ------------------------------------------------
            # Grafik perubahan metrik
            # ------------------------------------------------
            st.subheader("6. Visualisasi perubahan metrik")
            plot_df_g = comparison_df_g.set_index("Threshold")[
                [
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "Specificity",
                    "F1-score"
                ]
            ]

            fig_metrics_g, ax_metrics_g = plt.subplots(figsize=(9, 5))
            for metric_name_g in plot_df_g.columns:
                ax_metrics_g.plot(
                    plot_df_g.index,
                    plot_df_g[metric_name_g],
                    marker="o",
                    label=metric_name_g
                )
            ax_metrics_g.set_xlabel("Classification Threshold")
            ax_metrics_g.set_ylabel("Nilai metrik")
            ax_metrics_g.set_title(
                "Perbandingan Metrik pada Threshold 0,3; 0,5; dan 0,7"
            )
            ax_metrics_g.set_xticks(fixed_thresholds_g)
            ax_metrics_g.set_ylim(0, 1.05)
            ax_metrics_g.grid(alpha=0.25)
            ax_metrics_g.legend()
            fig_metrics_g.tight_layout()
            st.pyplot(fig_metrics_g, use_container_width=True)
            plt.close(fig_metrics_g)

            # ------------------------------------------------
            # Penjelasan rumus dan kebijakan threshold
            # ------------------------------------------------
            st.subheader("7. Rumus dan dasar klasifikasi")
            st.latex(
                r"\\hat{Y} = "
                r"\\begin{cases}"
                r"1, & \\hat{P}(Y=1\\mid X)\\geq t \\\\"
                r"0, & \\hat{P}(Y=1\\mid X)<t"
                r"\\end{cases}"
            )

            st.markdown(
                """
                Dengan:

                - \\(\\hat{P}(Y=1\\mid X)\\): probabilitas prediksi kelas RB.
                - \\(t\\): classification threshold.
                - \\(\\hat{Y}=1\\): prediksi Ready Biodegradable.
                - \\(\\hat{Y}=0\\): prediksi Not Ready Biodegradable.

                Metrik evaluasi menggunakan rumus yang sama seperti Bagian F:
                accuracy = (TP + TN) / N, precision = TP / (TP + FP),
                recall = TP / (TP + FN), specificity = TN / (TN + FP), dan
                F1-score = 2 × precision × recall / (precision + recall).
                Jika penyebut suatu metrik bernilai nol, aplikasi menetapkan
                nilainya menjadi 0 dan kondisi tersebut harus dijelaskan.
                """
            )

            st.subheader("8. Kesimpulan analisis threshold")
            st.write(
                "Bandingkan jumlah FP dan FN serta perubahan recall dan specificity "
                "pada ketiga threshold. Threshold yang lebih rendah cenderung "
                "mengutamakan sensitivitas dalam menemukan kelas RB, sedangkan "
                "threshold yang lebih tinggi cenderung lebih selektif dalam "
                "memberikan prediksi RB. Kesimpulan akhir harus mengikuti angka "
                "hasil pengujian dataset, bukan asumsi umum tersebut."
            )

            st.warning(
                "Ketiga hasil threshold pada data testing hanya digunakan sebagai "
                "perbandingan deskriptif sesuai instruksi UAS. Jangan menyatakan "
                "threshold dengan skor tertinggi pada testing sebagai threshold "
                "optimal. Jika penelitian memilih threshold optimal, lakukan "
                "pemilihan melalui validasi pada data training saja."
            )

            # Unduh tabel perbandingan threshold dan hasil prediksi interaktif.
            threshold_output_g = X_test_g.copy()
            threshold_output_g["class_aktual"] = y_test_g
            threshold_output_g["probabilitas_RB"] = probability_rb_g
            threshold_output_g["prediksi_threshold_0_30"] = (
                probability_rb_g >= 0.30
            ).astype(int)
            threshold_output_g["prediksi_threshold_0_50"] = (
                probability_rb_g >= 0.50
            ).astype(int)
            threshold_output_g["prediksi_threshold_0_70"] = (
                probability_rb_g >= 0.70
            ).astype(int)
            threshold_output_g["prediksi_threshold_interaktif"] = (
                selected_prediction_g
            )

            st.download_button(
                "Unduh hasil analisis threshold (CSV)",
                data=threshold_output_g.to_csv(
                    index=True
                ).encode("utf-8-sig"),
                file_name="QSAR_Analisis_Threshold_Bagian_G.csv",
                mime="text/csv"
            )

        except Exception as exc:
            st.error(
                f"Analisis threshold Bagian G tidak dapat dijalankan: {exc}"
            )
            st.info(
                "Pastikan dataset memiliki seluruh 41 descriptor numerik dan kolom class "
                "dengan dua kategori target NRB/RB."
            )


# ============================================================
# BAGIAN H - IMPLEMENTASI SISTEM PREDIKSI
# ============================================================
with tab_h:
    st.header("H. Implementasi Sistem Prediksi")
    st.write(
        "Aplikasi menyediakan prediksi biodegradabilitas secara individual dan batch. "
        "Model menggunakan seluruh 41 descriptor molekuler dari dataset QSAR Biodegradation."
    )

    st.info(
        "Model dan preprocessing pada bagian ini dilatih menggunakan data training "
        "dengan pembagian 80:20, stratify, dan random_state = 3009. "
        "Data testing tidak digunakan untuk mempelajari parameter preprocessing "
        "atau melatih model."
    )

    required_columns_h = FEATURES + [TARGET]
    missing_columns_h = [
        col for col in FEATURES if col not in source_df.columns
    ]

    if missing_columns_h:
        st.error(
            "Kolom prediktor untuk membangun sistem tidak tersedia pada dataset sumber: "
            + ", ".join(missing_columns_h)
        )
    else:
        try:
            # Siapkan data dengan prosedur yang sama seperti Bagian D-G.
            source_h = source_df.copy()

            # Duplicate rows are retained to preserve all source UCI observations.

            source_h = source_h.dropna(subset=[TARGET]).copy()
            y_h = encode_target(source_h[TARGET])
            X_h = source_h[FEATURES].copy()

            for feature_h in FEATURES:
                X_h[feature_h] = pd.to_numeric(
                    X_h[feature_h], errors="coerce"
                )

            if y_h.nunique() != 2:
                raise ValueError(
                    "Dataset sumber harus memiliki dua kelas target: NRB (0) dan RB (1)."
                )

            X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(
                X_h,
                y_h,
                test_size=0.20,
                random_state=3009,
                stratify=y_h
            )

            # Pipeline final untuk sistem prediksi.
            # Pipeline di-fit hanya pada data training.
            prediction_pipeline_h = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("logistic_regression", LogisticRegression(
                    solver="lbfgs",
                    l1_ratio=0.0,
                    C=1.0,
                    max_iter=1000
                ))
            ])
            prediction_pipeline_h.fit(X_train_h, y_train_h)

            classes_h = list(
                prediction_pipeline_h.named_steps[
                    "logistic_regression"
                ].classes_
            )
            index_nrb_h = classes_h.index(0)
            index_rb_h = classes_h.index(1)

            st.subheader("1. Informasi model yang digunakan")
            model_info_h = pd.DataFrame({
                "Komponen": [
                    "Metode",
                    "Prediktor",
                    "Target",
                    "Training",
                    "Testing",
                    "Random state",
                    "Preprocessing",
                    "Regularisasi",
                    "Solver",
                    "Parameter C",
                    "Iterasi maksimum"
                ],
                "Nilai": [
                    "Binary Logistic Regression",
                    ", ".join(FEATURES),
                    "NRB = 0; RB = 1",
                    f"{len(X_train_h)} observasi (80%)",
                    f"{len(X_test_h)} observasi (20%)",
                    "3009",
                    "SimpleImputer median + StandardScaler",
                    "L2",
                    "lbfgs",
                    "1.0",
                    "1000"
                ]
            })
            st.dataframe(
                model_info_h,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("2. Pengaturan classification threshold")
            threshold_h = st.slider(
                "Pilih threshold untuk sistem prediksi",
                min_value=0.01,
                max_value=0.99,
                value=0.50,
                step=0.01,
                key="prediction_threshold_h"
            )
            st.caption(
                f"Jika probabilitas RB ≥ {threshold_h:.2f}, hasil prediksi adalah RB (1). "
                f"Jika probabilitas RB < {threshold_h:.2f}, hasil prediksi adalah NRB (0)."
            )

            # ------------------------------------------------
            # PREDIKSI INDIVIDUAL
            # ------------------------------------------------
            st.subheader("3. Prediksi individual")
            st.write(
                "Masukkan nilai seluruh 41 descriptor molekuler untuk satu senyawa. "
                "Semua input wajib diisi dengan angka."
            )

            with st.form("individual_prediction_form_h"):
                input_values_h = {}
                input_columns_h = st.columns(3)
                for feature_index_h, feature_name_h in enumerate(FEATURES):
                    with input_columns_h[feature_index_h % 3]:
                        input_values_h[feature_name_h] = st.number_input(
                            label=feature_name_h,
                            value=None,
                            placeholder=f"Masukkan nilai {feature_name_h}",
                            format="%.6f",
                            key=f"individual_input_h_{feature_index_h}",
                            help="Masukkan nilai descriptor sesuai definisi dan satuan pada dataset QSAR."
                        )

                submit_individual_h = st.form_submit_button(
                    "Prediksi biodegradabilitas",
                    type="primary"
                )

            if submit_individual_h:
                missing_individual_h = [
                    name for name, value in input_values_h.items()
                    if value is None
                ]
                if missing_individual_h:
                    st.error(
                        f"Prediksi belum dapat dijalankan. Lengkapi {len(missing_individual_h)} "
                        "descriptor yang masih kosong: "
                        + ", ".join(missing_individual_h)
                    )
                else:
                    individual_input_h = pd.DataFrame(
                        [input_values_h],
                        columns=FEATURES
                    )

                    individual_probabilities_h = (
                        prediction_pipeline_h.predict_proba(individual_input_h)[0]
                    )
                    probability_nrb_h = float(
                        individual_probabilities_h[index_nrb_h]
                    )
                    probability_rb_h = float(
                        individual_probabilities_h[index_rb_h]
                    )
                    individual_class_h = int(
                        probability_rb_h >= threshold_h
                    )
                    individual_label_h = (
                        "Ready Biodegradable (RB)"
                        if individual_class_h == 1
                        else "Not Ready Biodegradable (NRB)"
                    )

                    st.markdown("**Hasil prediksi satu senyawa**")
                    result_cols_h = st.columns(2)
                    result_cols_h[0].metric(
                        "Probabilitas NRB (0)",
                        f"{probability_nrb_h * 100:.2f}%"
                    )
                    result_cols_h[1].metric(
                        "Probabilitas RB (1)",
                        f"{probability_rb_h * 100:.2f}%"
                    )

                    if individual_class_h == 1:
                        st.success(
                            f"Prediksi: **{individual_label_h}** "
                            f"(kelas 1), dengan threshold {threshold_h:.2f}."
                        )
                    else:
                        st.warning(
                            f"Prediksi: **{individual_label_h}** "
                            f"(kelas 0), dengan threshold {threshold_h:.2f}."
                        )

                    individual_result_h = individual_input_h.copy()
                    individual_result_h["Probabilitas_NRB_0"] = probability_nrb_h
                    individual_result_h["Probabilitas_RB_1"] = probability_rb_h
                    individual_result_h["Threshold"] = threshold_h
                    individual_result_h["Prediksi_Kode"] = individual_class_h
                    individual_result_h["Prediksi_Kategori"] = individual_label_h

                    st.dataframe(
                        individual_result_h.round(6),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.download_button(
                        "Unduh hasil prediksi individual (CSV)",
                        data=individual_result_h.to_csv(
                            index=False
                        ).encode("utf-8-sig"),
                        file_name="QSAR_Prediksi_Individual.csv",
                        mime="text/csv",
                        key="download_individual_prediction_h"
                    )

                    individual_excel_buffer_h = io.BytesIO()
                    with pd.ExcelWriter(
                        individual_excel_buffer_h,
                        engine="openpyxl"
                    ) as individual_writer_h:
                        individual_result_h.to_excel(
                            individual_writer_h,
                            sheet_name="Prediksi_Individual",
                            index=False
                        )
                        model_info_h.to_excel(
                            individual_writer_h,
                            sheet_name="Informasi_Model",
                            index=False
                        )

                    st.download_button(
                        "Unduh hasil prediksi individual (Excel)",
                        data=individual_excel_buffer_h.getvalue(),
                        file_name="QSAR_Prediksi_Individual.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key="download_individual_prediction_excel_h"
                    )

            # ------------------------------------------------
            # PREDIKSI BATCH
            # ------------------------------------------------
            st.subheader("4. Prediksi batch melalui unggahan file")
            st.write(
                "Unggah file CSV atau Excel yang memiliki seluruh 41 kolom prediktor "
                "sesuai 41 nama kolom pada dataset UCI. Setiap baris mewakili satu senyawa."
            )

            batch_file_h = st.file_uploader(
                "Unggah dataset baru untuk prediksi batch",
                type=["csv", "xlsx"],
                key="batch_prediction_uploader_h"
            )

            if batch_file_h is not None:
                try:
                    batch_sheets_h = read_uploaded(batch_file_h)
                    batch_sheet_names_h = list(batch_sheets_h.keys())

                    if len(batch_sheet_names_h) > 1:
                        selected_batch_sheet_h = st.selectbox(
                            "Pilih sheet untuk prediksi batch",
                            options=batch_sheet_names_h,
                            key="batch_prediction_sheet_h"
                        )
                    else:
                        selected_batch_sheet_h = batch_sheet_names_h[0]

                    batch_raw_h = batch_sheets_h[
                        selected_batch_sheet_h
                    ].copy()
                    batch_raw_h.columns = [
                        str(col).strip() for col in batch_raw_h.columns
                    ]

                    st.write(
                        f"Jumlah baris file yang diunggah: **{len(batch_raw_h):,}**"
                    )

                    missing_batch_cols_h = [
                        col for col in FEATURES
                        if col not in batch_raw_h.columns
                    ]

                    if missing_batch_cols_h:
                        st.error(
                            "Prediksi dibatalkan. Kolom prediktor berikut belum "
                            "tersedia: "
                            + ", ".join(missing_batch_cols_h)
                        )
                        st.caption(
                            "Pastikan file memiliki seluruh 41 nama descriptor sesuai header dataset UCI."
                        )
                    elif batch_raw_h.empty:
                        st.error("File tidak memiliki baris data untuk diprediksi.")
                    else:
                        batch_input_h = batch_raw_h[FEATURES].copy()
                        invalid_values_h = []

                        for feature_h in FEATURES:
                            original_values_h = batch_input_h[feature_h]
                            converted_values_h = pd.to_numeric(
                                original_values_h,
                                errors="coerce"
                            )

                            invalid_mask_h = (
                                original_values_h.notna()
                                & converted_values_h.isna()
                            )

                            if invalid_mask_h.any():
                                invalid_values_h.append({
                                    "Prediktor": feature_h,
                                    "Jumlah nilai bukan numerik": int(
                                        invalid_mask_h.sum()
                                    )
                                })

                            batch_input_h[feature_h] = converted_values_h

                        if invalid_values_h:
                            st.error(
                                "Prediksi dibatalkan karena terdapat nilai "
                                "non-numerik pada kolom prediktor. Perbaiki nilai "
                                "berikut menjadi angka atau kosongkan sel jika "
                                "memang tidak tersedia."
                            )
                            st.dataframe(
                                pd.DataFrame(invalid_values_h),
                                use_container_width=True,
                                hide_index=True
                            )
                        else:
                            missing_batch_values_h = (
                                batch_input_h.isna().sum()
                            )
                            missing_batch_total_h = int(
                                missing_batch_values_h.sum()
                            )

                            if missing_batch_total_h > 0:
                                st.warning(
                                    f"Ditemukan {missing_batch_total_h} nilai kosong "
                                    "pada prediktor. Nilai tersebut akan diimputasi "
                                    "menggunakan median yang dipelajari dari data "
                                    "training melalui pipeline yang sudah dilatih."
                                )
                                st.dataframe(
                                    pd.DataFrame({
                                        "Prediktor": FEATURES,
                                        "Jumlah kosong": [
                                            int(missing_batch_values_h[col])
                                            for col in FEATURES
                                        ]
                                    }),
                                    use_container_width=True,
                                    hide_index=True
                                )
                            else:
                                st.success(
                                    "Nama kolom, tipe data, dan kelengkapan 41 "
                                    "prediktor berhasil diperiksa."
                                )

                            if st.button(
                                "Jalankan prediksi batch",
                                type="primary",
                                key="run_batch_prediction_h"
                            ):
                                batch_probabilities_h = (
                                    prediction_pipeline_h.predict_proba(
                                        batch_input_h
                                    )
                                )
                                batch_probability_nrb_h = (
                                    batch_probabilities_h[:, index_nrb_h]
                                )
                                batch_probability_rb_h = (
                                    batch_probabilities_h[:, index_rb_h]
                                )
                                batch_predictions_h = (
                                    batch_probability_rb_h >= threshold_h
                                ).astype(int)

                                batch_results_h = batch_raw_h.copy()
                                batch_results_h["Probabilitas_NRB_0"] = (
                                    batch_probability_nrb_h
                                )
                                batch_results_h["Probabilitas_RB_1"] = (
                                    batch_probability_rb_h
                                )
                                batch_results_h["Threshold"] = threshold_h
                                batch_results_h["Prediksi_Kode"] = (
                                    batch_predictions_h
                                )
                                batch_results_h["Prediksi_Kategori"] = np.where(
                                    batch_predictions_h == 1,
                                    "Ready Biodegradable (RB)",
                                    "Not Ready Biodegradable (NRB)"
                                )

                                st.success(
                                    f"Prediksi batch berhasil untuk "
                                    f"{len(batch_results_h):,} senyawa."
                                )
                                st.dataframe(
                                    batch_results_h,
                                    use_container_width=True,
                                    height=350
                                )

                                batch_csv_h = batch_results_h.to_csv(
                                    index=False
                                ).encode("utf-8-sig")

                                batch_excel_buffer_h = io.BytesIO()
                                with pd.ExcelWriter(
                                    batch_excel_buffer_h,
                                    engine="openpyxl"
                                ) as writer_h:
                                    batch_results_h.to_excel(
                                        writer_h,
                                        sheet_name="Hasil_Prediksi",
                                        index=False
                                    )
                                    model_info_h.to_excel(
                                        writer_h,
                                        sheet_name="Informasi_Model",
                                        index=False
                                    )
                                batch_excel_h = (
                                    batch_excel_buffer_h.getvalue()
                                )

                                download_cols_h = st.columns(2)
                                download_cols_h[0].download_button(
                                    "Unduh hasil batch (CSV)",
                                    data=batch_csv_h,
                                    file_name="QSAR_Hasil_Prediksi_Batch.csv",
                                    mime="text/csv",
                                    key="download_batch_csv_h"
                                )
                                download_cols_h[1].download_button(
                                    "Unduh hasil batch (Excel)",
                                    data=batch_excel_h,
                                    file_name="QSAR_Hasil_Prediksi_Batch.xlsx",
                                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                    key="download_batch_excel_h"
                                )

                except Exception as batch_exc_h:
                    st.error(
                        f"File batch tidak dapat diproses: {batch_exc_h}"
                    )
                    st.info(
                        "Gunakan file CSV atau XLSX yang dapat dibaca dan pastikan "
                        "41 kolom prediktor tersedia."
                    )

            # ------------------------------------------------
            # EVALUASI TESTING DAN UNDUHAN EVALUASI
            # ------------------------------------------------
            st.subheader("5. Unduh hasil evaluasi model")
            test_probabilities_h = prediction_pipeline_h.predict_proba(X_test_h)
            test_probability_rb_h = test_probabilities_h[:, index_rb_h]
            test_predictions_h = (
                test_probability_rb_h >= threshold_h
            ).astype(int)

            test_cm_h = confusion_matrix(
                y_test_h,
                test_predictions_h,
                labels=[0, 1]
            )
            tn_h, fp_h, fn_h, tp_h = test_cm_h.ravel()

            def safe_metric_h(numerator, denominator):
                return (
                    float(numerator / denominator)
                    if denominator != 0 else 0.0
                )

            eval_metrics_h = {
                "Accuracy": safe_metric_h(
                    tp_h + tn_h, tp_h + tn_h + fp_h + fn_h
                ),
                "Precision": safe_metric_h(tp_h, tp_h + fp_h),
                "Recall / Sensitivity": safe_metric_h(tp_h, tp_h + fn_h),
                "Specificity": safe_metric_h(tn_h, tn_h + fp_h),
                "F1-score": safe_metric_h(
                    2 * tp_h, 2 * tp_h + fp_h + fn_h
                )
            }

            evaluation_table_h = pd.DataFrame({
                "Metrik": list(eval_metrics_h.keys()),
                "Nilai": list(eval_metrics_h.values())
            })
            test_prediction_table_h = X_test_h.copy()
            test_prediction_table_h["class_aktual"] = y_test_h
            test_prediction_table_h["Probabilitas_NRB_0"] = (
                test_probabilities_h[:, index_nrb_h]
            )
            test_prediction_table_h["Probabilitas_RB_1"] = (
                test_probability_rb_h
            )
            test_prediction_table_h["Prediksi_Kode"] = test_predictions_h
            test_prediction_table_h["Prediksi_Kategori"] = np.where(
                test_predictions_h == 1, "RB", "NRB"
            )

            eval_excel_buffer_h = io.BytesIO()
            with pd.ExcelWriter(
                eval_excel_buffer_h,
                engine="openpyxl"
            ) as eval_writer_h:
                evaluation_table_h.to_excel(
                    eval_writer_h,
                    sheet_name="Metrik_Evaluasi",
                    index=False
                )
                pd.DataFrame(
                    test_cm_h,
                    index=["Aktual_NRB_0", "Aktual_RB_1"],
                    columns=["Prediksi_NRB_0", "Prediksi_RB_1"]
                ).to_excel(
                    eval_writer_h,
                    sheet_name="Confusion_Matrix"
                )
                test_prediction_table_h.to_excel(
                    eval_writer_h,
                    sheet_name="Prediksi_Testing",
                    index=True
                )

            eval_download_cols_h = st.columns(2)
            eval_download_cols_h[0].download_button(
                "Unduh evaluasi testing (CSV)",
                data=test_prediction_table_h.to_csv(
                    index=True
                ).encode("utf-8-sig"),
                file_name="Hasil_Prediksi.csv",
                mime="text/csv",
                key="download_evaluation_csv_h"
            )
            eval_download_cols_h[1].download_button(
                "Unduh evaluasi testing (Excel)",
                data=eval_excel_buffer_h.getvalue(),
                file_name="Hasil_Prediksi.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="download_evaluation_excel_h"
            )

            # ------------------------------------------------
            # SIMPAN MODEL + PIPELINE PREPROCESSING
            # ------------------------------------------------
            st.subheader("6. Simpan model dan pipeline preprocessing")
            st.write(
                "File model.joblib berisi pipeline yang telah dilatih, termasuk "
                "imputer, scaler, dan Logistic Regression, serta metadata fitur, "
                "pemetaan kelas, threshold, dan random state."
            )

            model_artifact_h = {
                "pipeline": prediction_pipeline_h,
                "features": FEATURES,
                "target": TARGET,
                "class_mapping": {
                    0: "Not Ready Biodegradable (NRB)",
                    1: "Ready Biodegradable (RB)"
                },
                "threshold": float(threshold_h),
                "random_state": 3009,
                "test_size": 0.20,
                "model_name": "Binary Logistic Regression",
                "model_parameters": {
                    "solver": "lbfgs",
                    "penalty": "l2",
                    "l1_ratio": 0.0,
                    "C": 1.0,
                    "max_iter": 1000
                }
            }

            model_buffer_h = io.BytesIO()
            joblib.dump(model_artifact_h, model_buffer_h)
            model_bytes_h = model_buffer_h.getvalue()

            # Simpan juga pada direktori kerja aplikasi.
            joblib.dump(model_artifact_h, "model.joblib")

            st.success(
                "Model dan pipeline preprocessing berhasil disimpan sebagai "
                "**model.joblib** pada direktori kerja aplikasi."
            )
            st.download_button(
                "Unduh model.joblib",
                data=model_bytes_h,
                file_name="model.joblib",
                mime="application/octet-stream",
                key="download_model_joblib_h"
            )

            st.caption(
                "File joblib harus dimuat hanya dari sumber yang dipercaya karena "
                "format joblib/pickle dapat menjalankan kode saat proses pemuatan."
            )

        except Exception as exc:
            st.error(f"Bagian H tidak dapat dijalankan: {exc}")
            st.info(
                "Periksa sheet sumber dan pastikan target class memiliki kategori "
                "NRB/RB atau kode 0/1 serta seluruh 41 prediktor numerik."
            )


# ============================================================
# BAGIAN I - INTERPRETASI DAN KESIMPULAN
# ============================================================
with tab_i:
    st.header("I. Interpretasi dan Kesimpulan")
    st.write(
        "Bagian ini merangkum hasil model regresi logistik biner, interpretasi "
        "koefisien dan odds ratio, kemampuan klasifikasi, pengaruh threshold, "
        "serta kelebihan dan keterbatasan model."
    )

    required_columns_i = FEATURES + [TARGET]
    missing_columns_i = [
        col for col in required_columns_i if col not in source_df.columns
    ]

    if missing_columns_i:
        st.error(
            "Kolom yang diperlukan untuk interpretasi tidak tersedia: "
            + ", ".join(missing_columns_i)
        )
    else:
        try:
            interpretation_source_i = source_df.copy()

            # Duplicate rows are retained to preserve all source UCI observations.

            interpretation_source_i = interpretation_source_i.dropna(
                subset=[TARGET]
            ).copy()

            y_i = encode_target(interpretation_source_i[TARGET])
            X_i = interpretation_source_i[FEATURES].copy()

            for feature_i in FEATURES:
                X_i[feature_i] = pd.to_numeric(
                    X_i[feature_i], errors="coerce"
                )

            if y_i.nunique() != 2:
                raise ValueError(
                    "Target harus memiliki dua kelas, NRB (0) dan RB (1)."
                )

            X_train_i, X_test_i, y_train_i, y_test_i = train_test_split(
                X_i,
                y_i,
                test_size=0.20,
                random_state=3009,
                stratify=y_i
            )

            interpretation_pipeline_i = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("logistic_regression", LogisticRegression(
                    solver="lbfgs",
                    l1_ratio=0.0,
                    C=1.0,
                    max_iter=1000
                ))
            ])
            interpretation_pipeline_i.fit(X_train_i, y_train_i)

            logistic_i = interpretation_pipeline_i.named_steps[
                "logistic_regression"
            ]
            class_order_i = list(logistic_i.classes_)
            index_positive_i = class_order_i.index(1)
            index_negative_i = class_order_i.index(0)

            coef_i = logistic_i.coef_[0]
            intercept_i = float(logistic_i.intercept_[0])
            odds_i = np.exp(coef_i)

            st.subheader("1. Interpretasi koefisien dan odds ratio")
            st.write(
                "Model menggunakan 41 prediktor yang telah distandardisasi. "
                "Karena itu, setiap koefisien menunjukkan perubahan log-odds "
                "kelas RB untuk kenaikan satu standar deviasi pada prediktor "
                "tersebut, dengan prediktor lain dianggap tetap."
            )
            st.metric("Intercept (β₀)", f"{intercept_i:.6f}")

            coefficient_interpretation_i = []
            for feature_i, beta_i, or_i in zip(FEATURES, coef_i, odds_i):
                if or_i > 1:
                    effect_i = (
                        f"Odds RB meningkat sekitar {(or_i - 1) * 100:.2f}% "
                        "untuk kenaikan satu standar deviasi."
                    )
                elif or_i < 1:
                    effect_i = (
                        f"Odds RB menurun sekitar {(1 - or_i) * 100:.2f}% "
                        "untuk kenaikan satu standar deviasi."
                    )
                else:
                    effect_i = (
                        "Odds RB tidak berubah untuk kenaikan satu standar deviasi."
                    )

                direction_i = (
                    "Positif" if beta_i > 0
                    else "Negatif" if beta_i < 0
                    else "Nol"
                )
                coefficient_interpretation_i.append({
                    "Prediktor": feature_i,
                    "Koefisien (β)": beta_i,
                    "Arah koefisien": direction_i,
                    "Odds Ratio": or_i,
                    "Interpretasi": effect_i
                })

            coefficient_df_i = pd.DataFrame(coefficient_interpretation_i)
            st.dataframe(
                coefficient_df_i.round({
                    "Koefisien (β)": 6,
                    "Odds Ratio": 6
                }),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "OR > 1 menunjukkan odds kelas RB meningkat; OR < 1 menunjukkan "
                "odds kelas RB menurun; OR = 1 menunjukkan tidak ada perubahan "
                "odds berdasarkan model. Interpretasi ini merupakan hubungan "
                "bersyarat dalam model, bukan hubungan sebab-akibat."
            )

            # Coefficient chart.
            coef_plot_i = pd.DataFrame({
                "Prediktor": FEATURES,
                "Koefisien": coef_i
            }).sort_values("Koefisien")
            fig_coef_i, ax_coef_i = plt.subplots(figsize=(10, 13))
            ax_coef_i.barh(
                coef_plot_i["Prediktor"],
                coef_plot_i["Koefisien"],
                edgecolor="black"
            )
            ax_coef_i.axvline(0, linewidth=1)
            ax_coef_i.set_title("Koefisien Regresi Logistik – 41 Prediktor")
            ax_coef_i.set_xlabel("Koefisien pada skala standardisasi")
            ax_coef_i.set_ylabel("Molecular descriptor")
            ax_coef_i.grid(axis="x", alpha=0.25)
            fig_coef_i.tight_layout()
            st.pyplot(fig_coef_i, use_container_width=True)
            plt.close(fig_coef_i)

            # ------------------------------------------------
            # Performance on held-out testing data, threshold 0.5
            # ------------------------------------------------
            st.subheader("2. Interpretasi kemampuan klasifikasi")
            test_probabilities_i = (
                interpretation_pipeline_i.predict_proba(X_test_i)
            )
            probability_rb_i = test_probabilities_i[:, index_positive_i]
            probability_nrb_i = test_probabilities_i[:, index_negative_i]

            threshold_reference_i = 0.50
            pred_reference_i = (
                probability_rb_i >= threshold_reference_i
            ).astype(int)

            cm_i = confusion_matrix(
                y_test_i,
                pred_reference_i,
                labels=[0, 1]
            )
            tn_i, fp_i, fn_i, tp_i = cm_i.ravel()

            def ratio_i(numerator, denominator):
                return (
                    float(numerator / denominator)
                    if denominator != 0 else 0.0
                )

            metrics_i = {
                "Accuracy": ratio_i(tp_i + tn_i, tp_i + tn_i + fp_i + fn_i),
                "Precision": ratio_i(tp_i, tp_i + fp_i),
                "Recall / Sensitivity": ratio_i(tp_i, tp_i + fn_i),
                "Specificity": ratio_i(tn_i, tn_i + fp_i),
                "F1-score": ratio_i(2 * tp_i, 2 * tp_i + fp_i + fn_i)
            }

            metric_cols_i = st.columns(5)
            for col_i, (metric_name_i, metric_value_i) in zip(
                metric_cols_i, metrics_i.items()
            ):
                col_i.metric(metric_name_i, f"{metric_value_i * 100:.2f}%")

            cm_display_i = pd.DataFrame(
                cm_i,
                index=["Aktual NRB (0)", "Aktual RB (1)"],
                columns=["Prediksi NRB (0)", "Prediksi RB (1)"]
            )
            st.write("Confusion matrix pada threshold 0,50:")
            st.dataframe(cm_display_i, use_container_width=True)

            if y_test_i.nunique() == 2:
                auc_i = float(
                    roc_auc_score(y_test_i, probability_rb_i)
                )
                st.metric("ROC-AUC", f"{auc_i:.4f}")
            else:
                auc_i = None
                st.warning(
                    "ROC-AUC tidak dapat dihitung karena data testing hanya "
                    "memiliki satu kelas."
                )

            st.write(
                f"Pada threshold 0,50, model mengklasifikasikan "
                f"{int((pred_reference_i == 0).sum())} observasi sebagai NRB "
                f"dan {int((pred_reference_i == 1).sum())} observasi sebagai RB. "
                f"Dari data testing, model menghasilkan {tn_i} true negative, "
                f"{fp_i} false positive, {fn_i} false negative, dan {tp_i} true positive."
            )

            # ------------------------------------------------
            # Threshold effect: descriptive comparison
            # ------------------------------------------------
            st.subheader("3. Interpretasi pengaruh classification threshold")
            threshold_rows_i = []
            threshold_outputs_i = {}

            for threshold_i in [0.30, 0.50, 0.70]:
                pred_i = (probability_rb_i >= threshold_i).astype(int)
                cm_threshold_i = confusion_matrix(
                    y_test_i, pred_i, labels=[0, 1]
                )
                tn_t_i, fp_t_i, fn_t_i, tp_t_i = cm_threshold_i.ravel()

                precision_t_i = ratio_i(tp_t_i, tp_t_i + fp_t_i)
                recall_t_i = ratio_i(tp_t_i, tp_t_i + fn_t_i)
                specificity_t_i = ratio_i(
                    tn_t_i, tn_t_i + fp_t_i
                )
                f1_t_i = ratio_i(
                    2 * precision_t_i * recall_t_i,
                    precision_t_i + recall_t_i
                )
                accuracy_t_i = ratio_i(
                    tp_t_i + tn_t_i,
                    tp_t_i + tn_t_i + fp_t_i + fn_t_i
                )

                threshold_rows_i.append({
                    "Threshold": threshold_i,
                    "TN": tn_t_i,
                    "FP": fp_t_i,
                    "FN": fn_t_i,
                    "TP": tp_t_i,
                    "Accuracy": accuracy_t_i,
                    "Precision": precision_t_i,
                    "Recall": recall_t_i,
                    "Specificity": specificity_t_i,
                    "F1-score": f1_t_i
                })
                threshold_outputs_i[threshold_i] = {
                    "TN": tn_t_i, "FP": fp_t_i,
                    "FN": fn_t_i, "TP": tp_t_i,
                    "Accuracy": accuracy_t_i,
                    "Precision": precision_t_i,
                    "Recall": recall_t_i,
                    "Specificity": specificity_t_i,
                    "F1-score": f1_t_i
                }

            threshold_df_i = pd.DataFrame(threshold_rows_i)
            st.dataframe(
                threshold_df_i.style.format({
                    "Threshold": "{:.2f}",
                    "Accuracy": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "Specificity": "{:.4f}",
                    "F1-score": "{:.4f}"
                }),
                use_container_width=True,
                hide_index=True
            )

            result_03_i = threshold_outputs_i[0.30]
            result_05_i = threshold_outputs_i[0.50]
            result_07_i = threshold_outputs_i[0.70]

            st.write(
                f"Pada threshold 0,30, model menghasilkan {result_03_i['FP']} "
                f"false positive dan {result_03_i['FN']} false negative. "
                f"Pada threshold 0,50, jumlahnya menjadi {result_05_i['FP']} "
                f"false positive dan {result_05_i['FN']} false negative. "
                f"Pada threshold 0,70, model menghasilkan {result_07_i['FP']} "
                f"false positive dan {result_07_i['FN']} false negative."
            )
            st.caption(
                "Perbandingan pada data testing digunakan untuk menjelaskan "
                "dampak threshold secara deskriptif. Nilai threshold terbaik "
                "tidak dipilih berdasarkan data testing."
            )

            # ------------------------------------------------
            # Three main findings and conclusion
            # ------------------------------------------------
            st.subheader("4. Tiga temuan utama")
            largest_coef_index_i = int(np.argmax(np.abs(coef_i)))
            largest_feature_i = FEATURES[largest_coef_index_i]
            largest_beta_i = float(coef_i[largest_coef_index_i])
            largest_or_i = float(odds_i[largest_coef_index_i])
            largest_direction_i = (
                "positif" if largest_beta_i > 0
                else "negatif" if largest_beta_i < 0
                else "mendekati nol"
            )

            st.markdown(
                f"""
                **Temuan 1 – Koefisien dan odds ratio.**  
                Di antara 41 prediktor pada model yang dilatih, **{largest_feature_i}**
                memiliki nilai koefisien absolut terbesar, yaitu {largest_beta_i:.6f},
                dengan odds ratio {largest_or_i:.6f}. Arah koefisiennya {largest_direction_i}.
                Karena prediktor distandardisasi, interpretasinya mengacu pada kenaikan
                satu standar deviasi. Temuan ini menunjukkan pola asosiasi dalam model,
                bukan hubungan sebab-akibat.

                **Temuan 2 – Kemampuan klasifikasi.**  
                Pada threshold 0,50, model memperoleh accuracy
                **{metrics_i['Accuracy'] * 100:.2f}%**, precision
                **{metrics_i['Precision'] * 100:.2f}%**, recall
                **{metrics_i['Recall / Sensitivity'] * 100:.2f}%**,
                specificity **{metrics_i['Specificity'] * 100:.2f}%**, dan
                F1-score **{metrics_i['F1-score'] * 100:.2f}%**.
                """
            )
            if auc_i is not None:
                st.markdown(
                    f"**Temuan 3 – Pemisahan kelas.**  \n"
                    f"Nilai ROC-AUC pada data testing adalah **{auc_i:.4f}**. "
                    "Nilai ini menggambarkan kemampuan model membedakan kelas RB dan NRB "
                    "berdasarkan probabilitas prediksi pada berbagai threshold."
                )
            else:
                st.markdown(
                    "**Temuan 3 – Pemisahan kelas.**  \n"
                    "ROC-AUC belum dapat dihitung karena hanya terdapat satu kelas "
                    "pada data testing."
                )

            st.subheader("5. Kelebihan dan keterbatasan model")
            strengths_i = [
                "Regresi logistik biner menghasilkan probabilitas kelas NRB dan RB.",
                "Koefisien dan odds ratio dapat digunakan untuk menjelaskan arah hubungan prediktor dengan peluang kelas RB.",
                "Pipeline menggabungkan imputasi, standardisasi, dan model sehingga preprocessing input baru konsisten dengan pelatihan.",
                "Evaluasi menggunakan beberapa metrik, confusion matrix, ROC, dan ROC-AUC."
            ]
            limitations_i = [
                "Penggunaan seluruh 41 descriptor memanfaatkan informasi fitur pada dataset sumber, tetapi interpretasi perlu memperhatikan kemungkinan korelasi antar-descriptor dan kompleksitas model.",
                "Regresi logistik mengasumsikan hubungan linear antara prediktor dan log-odds; pola nonlinier atau interaksi yang tidak dimasukkan dapat tidak tertangkap.",
                "Hasil evaluasi berasal dari satu pembagian training-testing dengan random_state 3009, sehingga performa pada pembagian atau data eksternal lain dapat berbeda.",
                "Prediksi model merupakan estimasi berdasarkan descriptor dan dataset yang digunakan, bukan pengganti pengujian biodegradasi secara eksperimental."
            ]

            col_strength_i, col_limit_i = st.columns(2)
            with col_strength_i:
                st.markdown("**Kelebihan**")
                for item_i in strengths_i:
                    st.markdown(f"- {item_i}")
            with col_limit_i:
                st.markdown("**Keterbatasan**")
                for item_i in limitations_i:
                    st.markdown(f"- {item_i}")

            st.subheader("6. Kesimpulan")
            st.write(
                f"Berdasarkan pemodelan menggunakan seluruh 41 descriptor molekuler dari dataset QSAR Biodegradation, "
                f"regresi logistik biner dapat digunakan "
                f"untuk memperkirakan probabilitas biodegradabilitas senyawa kimia "
                f"ke dalam kelas NRB (0) dan RB (1). Pada data testing dan threshold "
                f"0,50, model memperoleh accuracy {metrics_i['Accuracy'] * 100:.2f}% "
                f"dan F1-score {metrics_i['F1-score'] * 100:.2f}%."
            )
            st.write(
                "Koefisien dan odds ratio memberikan gambaran arah hubungan setiap "
                "descriptor dengan odds kelas RB pada model. Perubahan threshold "
                "mengubah keseimbangan false positive dan false negative, sehingga "
                "penggunaannya perlu mempertimbangkan tujuan prediksi. Hasil ini "
                "menunjukkan kegunaan model sebagai alat bantu prediksi awal, dengan "
                "keterbatasan pada jumlah descriptor, asumsi model, dan cakupan data "
                "yang digunakan. Interpretasi tidak dimaksudkan sebagai bukti "
                "hubungan sebab-akibat."
            )

            st.info(
                "Narasi interpretasi dan kesimpulan di atas dibuat otomatis dari "
                "hasil model pada dataset yang diunggah. Periksa kembali angka dan "
                "sesuaikan pembahasan sebelum dimasukkan ke laporan akhir."
            )

            # Export interpretation tables to Excel.
            interpretation_buffer_i = io.BytesIO()
            with pd.ExcelWriter(
                interpretation_buffer_i, engine="openpyxl"
            ) as writer_i:
                coefficient_df_i.to_excel(
                    writer_i, sheet_name="Koefisien_OR", index=False
                )
                threshold_df_i.to_excel(
                    writer_i, sheet_name="Perbandingan_Threshold", index=False
                )
                pd.DataFrame(
                    [metrics_i]
                ).to_excel(
                    writer_i, sheet_name="Metrik_Testing", index=False
                )
                pd.DataFrame(
                    cm_i,
                    index=["Aktual_NRB_0", "Aktual_RB_1"],
                    columns=["Prediksi_NRB_0", "Prediksi_RB_1"]
                ).to_excel(
                    writer_i, sheet_name="Confusion_Matrix"
                )

            st.download_button(
                "Unduh tabel interpretasi (Excel)",
                data=interpretation_buffer_i.getvalue(),
                file_name="QSAR_Interpretasi_Bagian_I.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="download_interpretation_i"
            )

        except Exception as exc:
            st.error(f"Interpretasi Bagian I tidak dapat dibuat: {exc}")
            st.info(
                "Periksa kembali dataset, seluruh 41 descriptor, dan target class."
            )


# ============================================================
# BAGIAN J - PENGUJIAN APLIKASI
# ============================================================
with tab_j:
    st.header("J. Pengujian Aplikasi")
    st.write(
        "Bagian ini digunakan untuk mencatat pengujian fungsi aplikasi secara "
        "manual. Jalankan setiap pengujian pada tab terkait, amati hasil aktual, "
        "kemudian ubah status dan isi catatan berdasarkan hasil yang benar-benar "
        "diperoleh."
    )

    st.warning(
        "Status pengujian tidak otomatis dinyatakan berhasil. Semua baris dimulai "
        "dengan status 'Belum diuji' agar dokumentasi hanya mencerminkan pengujian "
        "yang benar-benar sudah dilakukan."
    )

    st.subheader("1. Identitas dan tujuan aplikasi")
    identity_j = pd.DataFrame({
        "Informasi": [
            "Judul aplikasi",
            "Nama mahasiswa",
            "NIM",
            "Metode",
            "Dataset",
            "Tujuan"
        ],
        "Keterangan": [
            "Pengembangan Aplikasi Prediksi Biodegradabilitas Senyawa Kimia Menggunakan Metode Regresi Logistik Biner Berbasis Python dan Streamlit",
            "Nur Olivia Siregar",
            "230803009",
            "Regresi Logistik Biner",
            "QSAR Biodegradation – UCI Machine Learning Repository",
            "Memprediksi kategori Ready Biodegradable (RB = 1) atau Not Ready Biodegradable (NRB = 0) berdasarkan seluruh 41 molecular descriptors."
        ]
    })
    st.dataframe(
        identity_j,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("2. Skenario dan hasil pengujian")
    test_rows_j = [
        {
            "No": 1,
            "Fungsi yang diuji": "Unggah dataset Excel (.xlsx)",
            "Langkah pengujian": "Unggah file QSAR dengan 41 descriptor numerik dan satu target class pada sheet Data_Lengkap_Asli_UCI.",
            "Hasil yang diharapkan": "File terbaca, seluruh 41 descriptor dan target class tersedia, serta tabel dataset dapat dilihat.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 2,
            "Fungsi yang diuji": "Unggah dataset CSV (.csv)",
            "Langkah pengujian": "Unggah salinan dataset dalam format CSV.",
            "Hasil yang diharapkan": "File CSV terbaca dengan seluruh 41 nama descriptor dan target class tanpa kehilangan header.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 3,
            "Fungsi yang diuji": "Validasi format dan kolom input",
            "Langkah pengujian": "Coba unggah file dengan format tidak sesuai atau tanpa satu/beberapa dari 41 kolom prediktor pada prediksi batch.",
            "Hasil yang diharapkan": "Aplikasi menolak input yang tidak sesuai dan menampilkan pesan kesalahan yang informatif.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 4,
            "Fungsi yang diuji": "Persiapan dataset dan perumusan masalah",
            "Langkah pengujian": "Buka tab A dan periksa sumber, ukuran dataset, definisi prediktor, pengkodean target, distribusi kelas, serta pemeriksaan ketentuan minimal dataset.",
            "Hasil yang diharapkan": "Informasi dataset dan tujuan prediksi tampil; pemeriksaan persyaratan sesuai data yang diunggah.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 5,
            "Fungsi yang diuji": "Landasan matematis",
            "Langkah pengujian": "Buka tab B dan periksa model probabilitas, sigmoid, logit, likelihood, log-likelihood, MLE, BCE, odds ratio, threshold, dan regularisasi.",
            "Hasil yang diharapkan": "Persamaan dan penjelasan matematis tampil lengkap dan sesuai metode yang digunakan.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 6,
            "Fungsi yang diuji": "Exploratory Data Analysis",
            "Langkah pengujian": "Buka tab C dan periksa ukuran data, tipe data, missing values, duplikasi, statistik, distribusi, dan korelasi.",
            "Hasil yang diharapkan": "Ringkasan, tabel, dan visualisasi tampil sesuai data yang diunggah.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 7,
            "Fungsi yang diuji": "Data preprocessing",
            "Langkah pengujian": "Buka tab D dan periksa pemilihan fitur, target, imputasi, standardisasi, split, dan pencegahan leakage.",
            "Hasil yang diharapkan": "Preprocessing berjalan; parameter dipelajari dari training dan diterapkan ke testing.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 8,
            "Fungsi yang diuji": "Training model",
            "Langkah pengujian": "Buka tab E dan periksa status pelatihan, intercept, koefisien, odds ratio, dan prediksi testing.",
            "Hasil yang diharapkan": "Regresi logistik berhasil dilatih dan hasil parameter model ditampilkan.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 9,
            "Fungsi yang diuji": "Evaluasi performa",
            "Langkah pengujian": "Buka tab F dan periksa confusion matrix, metrik, classification report, ROC, ROC-AUC, dan baseline.",
            "Hasil yang diharapkan": "Seluruh hasil evaluasi tampil atau aplikasi memberikan penjelasan jika metrik tidak dapat dihitung.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 10,
            "Fungsi yang diuji": "Analisis threshold",
            "Langkah pengujian": "Buka tab G, bandingkan threshold 0,30; 0,50; 0,70 dan geser slider interaktif.",
            "Hasil yang diharapkan": "Confusion matrix dan metrik berubah sesuai threshold yang dipilih.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 11,
            "Fungsi yang diuji": "Prediksi individual",
            "Langkah pengujian": "Buka tab H, masukkan seluruh 41 descriptor numerik, lalu jalankan prediksi individual.",
            "Hasil yang diharapkan": "Probabilitas NRB/RB dan kelas hasil prediksi ditampilkan.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 12,
            "Fungsi yang diuji": "Validasi input individual",
            "Langkah pengujian": "Coba jalankan prediksi individual tanpa melengkapi seluruh 41 input.",
            "Hasil yang diharapkan": "Aplikasi meminta pengguna melengkapi input sebelum prediksi dijalankan.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 13,
            "Fungsi yang diuji": "Prediksi batch",
            "Langkah pengujian": "Unggah file CSV/XLSX baru dengan seluruh 41 kolom descriptor, lalu jalankan prediksi batch.",
            "Hasil yang diharapkan": "Prediksi seluruh baris berhasil dan tabel probabilitas serta kelas tampil.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 14,
            "Fungsi yang diuji": "Validasi batch dan missing input",
            "Langkah pengujian": "Coba file dengan kolom hilang, nilai teks pada prediktor, dan sel kosong.",
            "Hasil yang diharapkan": "Kolom/nilai tidak valid ditolak dengan pesan informatif; nilai kosong ditangani oleh pipeline dan diberi peringatan.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 15,
            "Fungsi yang diuji": "Unduhan hasil prediksi dan evaluasi",
            "Langkah pengujian": "Unduh hasil prediksi individual/batch dan hasil evaluasi dalam CSV atau Excel.",
            "Hasil yang diharapkan": "File berhasil diunduh, dapat dibuka, dan memuat kolom hasil yang sesuai.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 16,
            "Fungsi yang diuji": "Penyimpanan model.joblib",
            "Langkah pengujian": "Buka tab H dan unduh file model.joblib.",
            "Hasil yang diharapkan": "File model.joblib berhasil dibuat dan diunduh bersama pipeline preprocessing.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        },
        {
            "No": 17,
            "Fungsi yang diuji": "Identitas, tujuan, dan navigasi aplikasi",
            "Langkah pengujian": "Periksa judul, nama, NIM, tujuan aplikasi, serta urutan tab A sampai J.",
            "Hasil yang diharapkan": "Identitas dan tujuan terlihat; seluruh bagian A sampai J tersusun sistematis dan interaktif.",
            "Status": "Belum diuji",
            "Catatan / hasil aktual": ""
        }
    ]

    test_template_j = pd.DataFrame(test_rows_j)
    edited_tests_j = st.data_editor(
        test_template_j,
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
        disabled=[
            "No",
            "Fungsi yang diuji",
            "Langkah pengujian",
            "Hasil yang diharapkan"
        ],
        column_config={
            "Status": st.column_config.SelectboxColumn(
                "Status",
                options=["Belum diuji", "Berhasil", "Gagal"],
                required=True
            ),
            "Catatan / hasil aktual": st.column_config.TextColumn(
                "Catatan / hasil aktual",
                help="Tuliskan hasil yang benar-benar muncul saat pengujian."
            )
        },
        key="application_test_log_j"
    )

    total_tests_j = len(edited_tests_j)
    passed_j = int((edited_tests_j["Status"] == "Berhasil").sum())
    failed_j = int((edited_tests_j["Status"] == "Gagal").sum())
    pending_j = int((edited_tests_j["Status"] == "Belum diuji").sum())

    st.subheader("3. Ringkasan pengujian")
    test_metric_cols_j = st.columns(4)
    test_metric_cols_j[0].metric("Total skenario", total_tests_j)
    test_metric_cols_j[1].metric("Berhasil", passed_j)
    test_metric_cols_j[2].metric("Gagal", failed_j)
    test_metric_cols_j[3].metric("Belum diuji", pending_j)

    if failed_j == 0 and pending_j == 0:
        st.success(
            "Seluruh skenario telah ditandai berhasil. Pastikan catatan dan "
            "bukti screenshot sesuai dengan hasil pengujian yang sebenarnya."
        )
    elif failed_j > 0:
        st.warning(
            f"Terdapat {failed_j} skenario gagal. Perbaiki aplikasi atau jelaskan "
            "kendala sebelum menyatakan pengujian selesai."
        )
    else:
        st.info(
            f"Masih ada {pending_j} skenario yang belum diuji. Lakukan pengujian "
            "dan perbarui status berdasarkan hasil aktual."
        )

    st.subheader("4. Unduh dokumentasi pengujian")
    st.write(
        "Simpan tabel hasil pengujian sebagai lampiran laporan. Ambil screenshot "
        "dari setiap fungsi utama setelah pengujian berhasil, kemudian masukkan "
        "bukti visual tersebut ke bagian pengujian aplikasi pada laporan PDF."
    )

    test_csv_j = edited_tests_j.to_csv(index=False).encode("utf-8-sig")
    test_excel_buffer_j = io.BytesIO()
    with pd.ExcelWriter(test_excel_buffer_j, engine="openpyxl") as writer_j:
        edited_tests_j.to_excel(
            writer_j, sheet_name="Log_Pengujian", index=False
        )
        identity_j.to_excel(
            writer_j, sheet_name="Identitas_Aplikasi", index=False
        )
        pd.DataFrame({
            "Status": ["Berhasil", "Gagal", "Belum diuji"],
            "Jumlah": [passed_j, failed_j, pending_j]
        }).to_excel(
            writer_j, sheet_name="Ringkasan", index=False
        )

    download_test_cols_j = st.columns(2)
    download_test_cols_j[0].download_button(
        "Unduh log pengujian (CSV)",
        data=test_csv_j,
        file_name="QSAR_Log_Pengujian_Bagian_J.csv",
        mime="text/csv",
        key="download_test_log_csv_j"
    )
    download_test_cols_j[1].download_button(
        "Unduh dokumentasi pengujian (Excel)",
        data=test_excel_buffer_j.getvalue(),
        file_name="QSAR_Dokumentasi_Pengujian_Bagian_J.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="download_test_log_excel_j"
    )

    st.subheader("5. Checklist kelengkapan berkas pengumpulan")
    submission_checklist_j = pd.DataFrame({
        "Berkas wajib": [
            "app.py",
            "dataset.xlsx / dataset.csv",
            "requirements.txt",
            "README.txt",
            "Laporan_Project.pdf",
            "Hasil_Prediksi.xlsx",
            "model.joblib"
        ],
        "Sumber / cara memperoleh": [
            "Kode utama aplikasi dalam paket project",
            "Dataset QSAR Biodegradation yang digunakan",
            "Daftar library dan versi yang diperlukan",
            "Petunjuk instalasi, menjalankan aplikasi, dan reproduksi hasil",
            "Disusun terpisah, sekitar 10–20 halaman di luar lampiran",
            "Unduh dari Bagian H setelah prediksi/evaluasi testing dijalankan",
            "Unduh dari Bagian H setelah pipeline model dilatih dan disimpan"
        ],
        "Keterangan": [
            "Disertakan dalam paket aplikasi",
            "Disertakan dalam paket aplikasi",
            "Disertakan dalam paket aplikasi",
            "Disertakan dalam paket aplikasi",
            "Belum dibuat otomatis oleh aplikasi",
            "Dihasilkan setelah aplikasi dijalankan",
            "Dihasilkan setelah aplikasi dijalankan"
        ]
    })
    st.dataframe(
        submission_checklist_j,
        use_container_width=True,
        hide_index=True
    )
    st.warning(
        "Paket aplikasi belum menjadi ZIP pengumpulan final sampai Laporan_Project.pdf, "
        "Hasil_Prediksi.xlsx, dan model.joblib sudah dilengkapi. Ikuti ketentuan penamaan "
        "NIM_Nama_UAS_Machine_Learning.zip dari soal UAS."
    )

    st.subheader("6. Catatan akhir pengujian")
    st.text_area(
        "Catatan umum, kendala, atau tindakan perbaikan",
        placeholder=(
            "Contoh: Seluruh fungsi berjalan sesuai skenario. "
            "Jika terdapat kendala, tuliskan fungsi yang bermasalah dan "
            "langkah perbaikannya."
        ),
        key="general_test_notes_j"
    )
