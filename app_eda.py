import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="EDA QSAR Biodegradation",
    page_icon="🧪",
    layout="wide"
)

PREDICTORS_DEFAULT = ["nHM", "C%", "nO", "nN", "nX"]

st.title("Exploratory Data Analysis – QSAR Biodegradation")
st.caption(
    "Analisis awal dataset untuk aplikasi prediksi biodegradabilitas senyawa kimia "
    "menggunakan regresi logistik biner."
)

def read_uploaded_file(uploaded_file, sheet_name=None):
    """Membaca file CSV atau Excel yang diunggah pengguna."""
    file_name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()

    if file_name.endswith(".csv"):
        # Mencoba deteksi pemisah otomatis agar CSV koma/titik koma dapat dibaca.
        try:
            data = pd.read_csv(io.BytesIO(raw), sep=None, engine="python")
        except Exception:
            data = pd.read_csv(io.BytesIO(raw), encoding="latin-1")
        return data, None

    if file_name.endswith(".xlsx"):
        excel = pd.ExcelFile(io.BytesIO(raw), engine="openpyxl")
        chosen_sheet = sheet_name or excel.sheet_names[0]
        data = pd.read_excel(
            io.BytesIO(raw),
            sheet_name=chosen_sheet,
            engine="openpyxl"
        )
        return data, excel.sheet_names

    raise ValueError("Format file tidak didukung. Unggah file CSV atau XLSX.")

def target_labels(series):
    """Mengubah kode target QSAR menjadi label yang mudah dibaca."""
    if pd.api.types.is_numeric_dtype(series):
        unique_values = set(series.dropna().unique().tolist())
        if unique_values.issubset({0, 1}):
            return series.map({0: "NRB (0)", 1: "RB (1)"})
    return series.astype(str)

def show_histograms(data, numeric_columns):
    if not numeric_columns:
        st.info("Tidak ada variabel numerik yang dapat divisualisasikan.")
        return

    for start in range(0, len(numeric_columns), 2):
        cols = st.columns(2)
        for col_box, col_name in zip(cols, numeric_columns[start:start + 2]):
            fig, ax = plt.subplots(figsize=(5, 3))
            values = pd.to_numeric(data[col_name], errors="coerce").dropna()
            ax.hist(values, bins=18, edgecolor="black", linewidth=0.5)
            ax.set_title(f"Distribusi {col_name}")
            ax.set_xlabel(col_name)
            ax.set_ylabel("Frekuensi")
            fig.tight_layout()
            col_box.pyplot(fig, use_container_width=True)
            plt.close(fig)

uploaded = st.file_uploader(
    "Unggah dataset (.csv atau .xlsx)",
    type=["csv", "xlsx"],
    help="Gunakan dataset QSAR_Biodegradation_UAS.xlsx atau dataset.csv."
)

if uploaded is None:
    st.info("Unggah file CSV atau Excel untuk memulai analisis EDA.")
    st.stop()

try:
    sheet_names = None
    selected_sheet = None

    if uploaded.name.lower().endswith(".xlsx"):
        workbook = pd.ExcelFile(io.BytesIO(uploaded.getvalue()), engine="openpyxl")
        sheet_names = workbook.sheet_names
        default_sheet = (
            "Dataset_Model_UAS"
            if "Dataset_Model_UAS" in sheet_names
            else sheet_names[0]
        )
        selected_sheet = st.selectbox(
            "Pilih sheet Excel",
            options=sheet_names,
            index=sheet_names.index(default_sheet)
        )

    data, _ = read_uploaded_file(uploaded, selected_sheet)

    if data.empty:
        st.error("File berhasil dibaca, tetapi tidak memiliki baris data.")
        st.stop()

    st.subheader("1. Pratinjau Data")
    st.dataframe(data, use_container_width=True, height=360)

    st.subheader("2. Informasi Dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah pengamatan", f"{data.shape[0]:,}")
    c2.metric("Jumlah variabel", f"{data.shape[1]:,}")
    c3.metric("Jumlah sel kosong", f"{int(data.isna().sum().sum()):,}")

    dtype_table = pd.DataFrame({
        "Nama variabel": data.columns,
        "Tipe data": data.dtypes.astype(str).values,
        "Jumlah nilai terisi": data.notna().sum().values
    })
    st.markdown("**Nama variabel dan tipe data**")
    st.dataframe(dtype_table, use_container_width=True, hide_index=True)

    st.subheader("3. Missing Values")
    missing_table = pd.DataFrame({
        "Variabel": data.columns,
        "Jumlah missing": data.isna().sum().values,
        "Persentase missing (%)": (
            data.isna().mean().values * 100
        ).round(2)
    })
    st.dataframe(missing_table, use_container_width=True, hide_index=True)

    total_missing = int(data.isna().sum().sum())
    if total_missing == 0:
        st.success("Tidak ditemukan missing values pada dataset.")
    else:
        st.warning(
            f"Ditemukan {total_missing} missing values. "
            "Penanganannya perlu ditentukan pada tahap preprocessing."
        )

    st.subheader("4. Pemeriksaan Data Duplikat")
    duplicate_all = int(data.duplicated().sum())
    d1, d2 = st.columns(2)
    d1.metric("Baris duplikat penuh", f"{duplicate_all:,}")

    target_guess = "class" if "class" in data.columns else data.columns[-1]
    target_col = st.selectbox(
        "Pilih variabel target",
        options=list(data.columns),
        index=list(data.columns).index(target_guess)
    )

    numeric_predictors = [
        col for col in data.select_dtypes(include=np.number).columns
        if col != target_col
    ]

    duplicate_x = None
    if numeric_predictors:
        duplicate_x = int(data.duplicated(subset=numeric_predictors).sum())
        d2.metric("Baris berulang pada prediktor numerik", f"{duplicate_x:,}")

    st.caption(
        "Jumlah duplikat dihitung pada file/sheet yang sedang dianalisis. "
        "Pengulangan pada sebagian prediktor tidak otomatis membuktikan bahwa "
        "dua baris berasal dari senyawa yang sama."
    )

    st.subheader("5. Statistika Deskriptif")
    if numeric_predictors:
        descriptive = data[numeric_predictors].describe().T
        descriptive.index.name = "Variabel"
        st.dataframe(
            descriptive.round(4),
            use_container_width=True
        )
    else:
        st.info("Tidak ditemukan prediktor numerik.")

    st.subheader("6. Distribusi Variabel Numerik")
    if numeric_predictors:
        selected_numeric = st.multiselect(
            "Pilih variabel numerik untuk histogram",
            options=numeric_predictors,
            default=numeric_predictors
        )
        show_histograms(data, selected_numeric)

    st.subheader("7. Distribusi Kelas Target")
    target_values = data[target_col].dropna()
    target_display = target_labels(target_values)
    target_counts = target_display.value_counts()
    target_percent = target_display.value_counts(normalize=True) * 100
    target_table = pd.DataFrame({
        "Kelas": target_counts.index.astype(str),
        "Jumlah": target_counts.values,
        "Persentase (%)": target_percent.reindex(target_counts.index).round(2).values
    })
    st.dataframe(target_table, use_container_width=True, hide_index=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(
        target_counts.index.astype(str),
        target_counts.values,
        edgecolor="black",
        linewidth=0.5
    )
    ax.set_title(f"Distribusi Target: {target_col}")
    ax.set_xlabel("Kelas")
    ax.set_ylabel("Jumlah observasi")
    for bar, count, pct in zip(
        bars,
        target_counts.values,
        target_percent.reindex(target_counts.index).values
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

    st.subheader("8. Korelasi Antarvariabel Numerik")
    if len(numeric_predictors) >= 2:
        corr = data[numeric_predictors].corr(method="pearson")
        st.dataframe(corr.round(3), use_container_width=True)

        fig, ax = plt.subplots(figsize=(max(6, len(numeric_predictors) * 0.8),
                                        max(5, len(numeric_predictors) * 0.65)))
        image = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(corr.index)))
        ax.set_yticklabels(corr.index)
        for i in range(len(corr.index)):
            for j in range(len(corr.columns)):
                ax.text(
                    j, i, f"{corr.iloc[i, j]:.2f}",
                    ha="center", va="center", fontsize=8
                )
        ax.set_title("Heatmap Korelasi Pearson")
        fig.colorbar(image, ax=ax, label="Koefisien korelasi")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        pairs = upper.stack().sort_values(key=lambda x: x.abs(), ascending=False)
        if not pairs.empty:
            st.write(
                f"Korelasi absolut tertinggi antar-prediktor: "
                f"{pairs.index[0][0]} dengan {pairs.index[0][1]} "
                f"(r = {pairs.iloc[0]:.3f})."
            )
    else:
        st.info("Diperlukan minimal dua prediktor numerik untuk menghitung korelasi.")

    st.subheader("9. Catatan Analisis")
    st.write(
        "Hasil EDA menggambarkan kualitas dan pola awal data. "
        "Keputusan penghapusan duplikasi, penanganan missing values, "
        "standardisasi, dan pembagian training-testing dilakukan pada tahap "
        "preprocessing setelah karakteristik dataset diperiksa."
    )

except Exception as error:
    st.error(f"Data tidak dapat diproses: {error}")
    st.info(
        "Pastikan file berformat CSV/XLSX, memiliki baris header, "
        "dan setiap kolom memiliki struktur yang konsisten."
    )
