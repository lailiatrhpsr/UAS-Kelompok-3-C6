"""
UAS PRAKTIKUM MACHINE LEARNING
BAGIAN II - CNN
ORANG 3: KERANGKA UI STREAMLIT

Letakkan file ini di folder yang sama dengan cnn.py (folder "kode").

Jalankan dengan:
    streamlit run app.py

Alur:
- Kalau belum ada model asli di folder models/, UI tetap bisa dipakai
  dengan model dummy (prediksi acak), supaya pengembangan UI tidak
  menunggu model final selesai dilatih.
- Begitu model_Skenario_*.keras sudah ada (dari cnn.py, skenario_imbalanced.py,
  atau skenario_4_6.py), UI otomatis mendeteksinya dan bisa dipilih di
  sidebar. Model dengan AUC tertinggi di results_final.csv otomatis
  jadi default ("model terbaik") begitu results_final.csv ada.
"""

import os
import glob

import numpy as np
import pandas as pd
import streamlit as st
import joblib

import cnn  # PROJECT_DIR, MODELS_DIR, RESULTS_DIR, FEATURE_COLUMNS, reshape_for_cnn


# ============================================================
# TAMBALAN: bug TensorFlow 2.22 / Keras 3.12 (rilis Des 2026)
# ============================================================
# GlorotUniform dkk (turunan VarianceScaling) belum menerima
# parameter input_axes/output_axes di constructor-nya, padahal
# get_config() milik VarianceScaling sudah menuliskan parameter
# itu. Akibatnya model .keras lama gagal di-load dengan error:
# "GlorotUniform.__init__() got an unexpected keyword argument
# 'input_axes'".
#
# Parameter ini cuma dipakai untuk inisialisasi bobot AWAL sebelum
# training, dan bobot itu akan ditimpa oleh bobot asli hasil
# training yang tersimpan di file. Jadi aman untuk dibuang saat
# loading model lama.
def _tambal_bug_initializer_axes():
    try:
        from keras.src.initializers import random_initializers as _ri
    except ImportError:
        return

    nama_kelas_initializer = [
        "GlorotUniform", "GlorotNormal",
        "HeUniform", "HeNormal",
        "LecunUniform", "LecunNormal",
        "RandomUniform", "RandomNormal",
        "TruncatedNormal", "Orthogonal",
        "VarianceScaling",
    ]

    for nama in nama_kelas_initializer:
        kelas = getattr(_ri, nama, None)
        if kelas is None or getattr(kelas.__init__, "_sudah_ditambal", False):
            continue

        def buat_init_baru(init_asli):
            def init_baru(self, *args, **kwargs):
                kwargs.pop("input_axes", None)
                kwargs.pop("output_axes", None)
                init_asli(self, *args, **kwargs)

            init_baru._sudah_ditambal = True
            return init_baru

        kelas.__init__ = buat_init_baru(kelas.__init__)


def _tambal_bug_layer_config_baru():
    """
    Beberapa layer (Dense dkk) di Keras 3.12 sekarang menuliskan field
    config baru (mis. quantization_config) yang belum diterima balik
    oleh constructor-nya sendiri saat deserialisasi model lama.
    Sama seperti initializer di atas: field ini cuma relevan untuk
    fitur kuantisasi, tidak mempengaruhi bobot yang sudah tersimpan,
    jadi aman dibuang saat loading.
    """
    field_yang_dibuang = ["quantization_config"]

    import_target = [
        ("keras.src.layers.core.dense", "Dense"),
        ("keras.src.layers.convolutional.conv1d", "Conv1D"),
        ("keras.src.layers.convolutional.base_conv", "BaseConv"),
    ]

    for modul_path, nama_kelas in import_target:
        try:
            modul = __import__(modul_path, fromlist=[nama_kelas])
        except ImportError:
            continue

        kelas = getattr(modul, nama_kelas, None)
        if kelas is None or getattr(kelas.__init__, "_sudah_ditambal", False):
            continue

        def buat_init_baru(init_asli):
            def init_baru(self, *args, **kwargs):
                for field in field_yang_dibuang:
                    kwargs.pop(field, None)
                init_asli(self, *args, **kwargs)

            init_baru._sudah_ditambal = True
            return init_baru

        kelas.__init__ = buat_init_baru(kelas.__init__)


_tambal_bug_initializer_axes()
_tambal_bug_layer_config_baru()

RESULTS_FINAL_CSV = os.path.join(cnn.RESULTS_DIR, "results_final.csv")

st.set_page_config(
    page_title="Prediksi Kegagalan Mesin",
    page_icon="⚙️",
    layout="centered",
)


# ============================================================
# MODEL DUMMY (dipakai selama model asli belum ada)
# ============================================================
class DummyModel:
    """
    Placeholder agar UI bisa dikembangkan dan didemokan sebelum
    model CNN final selesai dilatih. Interface predict() dibuat
    identik dengan model Keras asli: predict(X) -> array (n, 1).
    """

    def predict(self, X, verbose=0):
        rng = np.random.default_rng(42)
        n = X.shape[0]
        return rng.uniform(0.05, 0.4, size=(n, 1)).astype(np.float32)


# ============================================================
# DETEKSI MODEL YANG TERSEDIA
# ============================================================
def daftar_model_tersedia():
    pola = os.path.join(cnn.MODELS_DIR, "model_Skenario_*.keras")
    return sorted(glob.glob(pola))


def model_terbaik_otomatis(daftar_file):
    """
    Pilih model dengan AUC tertinggi dari results_final.csv.
    Kalau file hasil belum ada, kembalikan model pertama saja.
    """
    if not daftar_file:
        return None

    if not os.path.exists(RESULTS_FINAL_CSV):
        return daftar_file[0]

    hasil = pd.read_csv(RESULTS_FINAL_CSV)
    hasil = hasil.sort_values("auc", ascending=False)

    for _, baris in hasil.iterrows():
        nama = f"model_{baris['skenario']}.keras"
        kandidat = os.path.join(cnn.MODELS_DIR, nama)
        if kandidat in daftar_file:
            return kandidat

    return daftar_file[0]


@st.cache_resource
def muat_model(path_model):
    if path_model is None:
        return DummyModel(), "Dummy (belum ada model final)"

    import tensorflow as tf
    model = tf.keras.models.load_model(path_model)
    nama_skenario = (
        os.path.basename(path_model).replace("model_", "").replace(".keras", "")
    )
    return model, nama_skenario


@st.cache_resource
def muat_preprocessor():
    path = os.path.join(cnn.MODELS_DIR, "preprocessor.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return None


@st.cache_resource
def muat_pca(nama_skenario):
    """
    PCA untuk skenario imbalanced (S5, S6) di-fit dari data training
    yang sudah di-resample, jadi BEDA dari PCA di Skenario 2 (di-fit
    dari data training asli). Setiap skenario PCA semestinya punya
    file PCA sendiri: pca_<nama_skenario>.pkl.

    pca_transformer.pkl (global) hanya valid untuk Skenario_2_PCA.

    Return: (objek_pca, cocok) -> cocok=False berarti file yang pas
    belum ada, jangan dipakai untuk prediksi.
    """
    path_spesifik = os.path.join(
        cnn.MODELS_DIR, f"pca_{nama_skenario}.pkl"
    )
    if os.path.exists(path_spesifik):
        return joblib.load(path_spesifik), True

    path_global = os.path.join(cnn.MODELS_DIR, "pca_transformer.pkl")
    if nama_skenario == "Skenario_2_PCA" and os.path.exists(path_global):
        return joblib.load(path_global), True

    return None, False


def ambil_metrik(nama_skenario):
    if not os.path.exists(RESULTS_FINAL_CSV):
        return None
    hasil = pd.read_csv(RESULTS_FINAL_CSV)
    baris = hasil[hasil["skenario"] == nama_skenario]
    if baris.empty:
        return None
    return baris.iloc[0].to_dict()


# ============================================================
# SIDEBAR: PEMILIHAN MODEL
# ============================================================
st.sidebar.title("Pengaturan Model")

daftar_file = daftar_model_tersedia()

if not daftar_file:
    st.sidebar.warning(
        "Belum ada model terlatih di folder `models/`. "
        "UI berjalan dengan model dummy."
    )
    path_terpilih = None
else:
    opsi = ["Otomatis (AUC tertinggi)"] + [os.path.basename(f) for f in daftar_file]
    pilihan = st.sidebar.selectbox("Pilih model", opsi, index=0)

    if pilihan == "Otomatis (AUC tertinggi)":
        path_terpilih = model_terbaik_otomatis(daftar_file)
    else:
        path_terpilih = os.path.join(cnn.MODELS_DIR, pilihan)

model, nama_skenario = muat_model(path_terpilih)
preprocessor = muat_preprocessor()

butuh_pca = "PCA" in nama_skenario
pca, pca_cocok = (
    muat_pca(nama_skenario) if butuh_pca else (None, True)
)

st.sidebar.markdown(f"**Model aktif:** `{nama_skenario}`")

if butuh_pca and not pca_cocok:
    st.sidebar.error(
        f"File `pca_{nama_skenario}.pkl` belum ada di folder `models/`. "
        "Prediksi untuk model ini dinonaktifkan sampai filenya tersedia "
        "(jangan pakai pca_transformer.pkl punya Skenario 2 — PCA-nya "
        "di-fit dari data yang berbeda)."
    )

metrik = ambil_metrik(nama_skenario)
if metrik:
    st.sidebar.markdown("**Performa model (data testing):**")
    st.sidebar.write(f"Akurasi  : {metrik['akurasi']:.3f}")
    st.sidebar.write(f"Presisi  : {metrik['presisi']:.3f}")
    st.sidebar.write(f"Recall   : {metrik['recall']:.3f}")
    st.sidebar.write(f"AUC      : {metrik['auc']:.3f}")


# ============================================================
# HALAMAN UTAMA: FORM INPUT
# ============================================================
st.title("⚙️ Prediksi Kegagalan Mesin")
st.caption(
    "Prediksi kegagalan mesin dari data sensor, berdasarkan dataset "
    "Machine Predictive Maintenance Classification (AI4I 2020)."
)

with st.form("form_prediksi"):
    col1, col2 = st.columns(2)

    with col1:
        tipe = st.selectbox("Tipe produk (Type)", ["L", "M", "H"])
        suhu_udara = st.number_input(
            "Air temperature [K]",
            min_value=250.0,
            max_value=320.0,
            value=298.0,
            step=0.1,
        )
        suhu_proses = st.number_input(
            "Process temperature [K]",
            min_value=250.0,
            max_value=320.0,
            value=308.0,
            step=0.1,
        )

    with col2:
        kecepatan = st.number_input(
            "Rotational speed [rpm]", min_value=1000, max_value=3000, value=1500
        )
        torsi = st.number_input(
            "Torque [Nm]", min_value=0.0, max_value=100.0, value=40.0, step=0.1
        )
        keausan = st.number_input(
            "Tool wear [min]", min_value=0, max_value=300, value=100
        )

    submit = st.form_submit_button(
        "Prediksi", disabled=(butuh_pca and not pca_cocok)
    )

if submit and butuh_pca and not pca_cocok:
    st.error(
        f"Tidak bisa prediksi: file PCA untuk `{nama_skenario}` belum "
        "tersedia. Minta file `pca_<nama_skenario>.pkl` dari yang "
        "menjalankan skenario ini."
    )
elif submit:
    input_df = pd.DataFrame(
        [
            {
                "Type": tipe,
                "Air temperature [K]": suhu_udara,
                "Process temperature [K]": suhu_proses,
                "Rotational speed [rpm]": kecepatan,
                "Torque [Nm]": torsi,
                "Tool wear [min]": keausan,
            }
        ]
    )[cnn.FEATURE_COLUMNS]

    if preprocessor is not None:
        X = preprocessor.transform(input_df)
        X = np.asarray(X, dtype=np.float32)
    else:
        st.warning(
            "preprocessor.pkl belum ditemukan di folder models/ — input "
            "dipakai mentah (hasil di bawah hanya untuk tes tampilan UI)."
        )
        X = input_df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)

    if pca is not None:
        X = pca.transform(X)

    X_cnn = cnn.reshape_for_cnn(X)
    probabilitas = float(model.predict(X_cnn, verbose=0).ravel()[0])
    prediksi = "Gagal" if probabilitas >= 0.5 else "Normal"

    st.subheader("Hasil Prediksi")
    if prediksi == "Gagal":
        st.error(
            f"⚠️ Prediksi: **{prediksi}** "
            f"(probabilitas gagal: {probabilitas:.2%})"
        )
    else:
        st.success(
            f"✅ Prediksi: **{prediksi}** "
            f"(probabilitas gagal: {probabilitas:.2%})"
        )

    st.progress(min(max(probabilitas, 0.0), 1.0))
    st.caption(f"Model yang dipakai: `{nama_skenario}`")
