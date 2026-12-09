
"""
UAS PRAKTIKUM MACHINE LEARNING
BAGIAN II - CNN
ORANG 1: FONDASI DAN BASELINE

Cakupan:
- Modul data: load, cek missing value, buang kolom, encoding,
  split stratified 80:20, MinMaxScaler.
- Modul model: build_cnn(), reshape input 3D, EarlyStopping.
- Skenario 1: Baseline CNN.
- Skenario 2: PCA + CNN.
- Hyperparameter tuning pada data training (validation_split),
  bukan data testing.
- Menyimpan hasil eksperimen dan log tuning.

Dataset:
Machine Predictive Maintenance Classification (AI4I 2020)
Kolom target: Target (0 = normal, 1 = gagal)
"""

import os
import time
import argparse
import itertools
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. KONFIGURASI
# ============================================================
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_COLUMN = "Target"

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

CATEGORICAL_FEATURES = ["Type"]
# ============================================================
# LOKASI FOLDER PROYEK
# ============================================================
PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(PROJECT_DIR, "dataset")
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
IMAGES_DIR = os.path.join(PROJECT_DIR, "images")

CONFUSION_MATRIX_DIR = os.path.join(
    IMAGES_DIR, "confusion_matrix"
)

ROC_CURVE_DIR = os.path.join(
    IMAGES_DIR, "roc_curve"
)

VISUALISASI_DIR = os.path.join(
    IMAGES_DIR, "visualisasi_data"
)

# Membuat folder jika belum tersedia.
for folder in [
    MODELS_DIR,
    RESULTS_DIR,
    IMAGES_DIR,
    CONFUSION_MATRIX_DIR,
    ROC_CURVE_DIR,
    VISUALISASI_DIR
]:
    os.makedirs(folder, exist_ok=True)

np.random.seed(RANDOM_STATE)
tf.keras.utils.set_random_seed(RANDOM_STATE)

# ============================================================
# 2. LOAD DATASET DAN PEMERIKSAAN AWAL
# ============================================================
def load_dataset(data_path):
    """
    Memuat dataset CSV dan memeriksa kolom yang dibutuhkan.
    """

    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()

    print("Dataset berhasil dimuat!")
    print("\n========== INFORMASI DATASET ==========")
    print("Ukuran dataset:", df.shape)
    print("\nNama kolom:")
    print(df.columns.tolist())
    print("\nLima data pertama:")
    print(df.head())

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Kolom berikut tidak ditemukan pada dataset: "
            + ", ".join(missing_columns)
            + "\nPeriksa nama kolom pada file CSV."
        )
    return df

def check_missing_values(df):
    """
    Mengecek jumlah missing value pada setiap kolom.

    Missing value pada fitur numerik diisi median.
    Missing value pada fitur kategorikal diisi modus.
    Baris dengan target kosong dihapus karena target
    tidak dapat ditebak.
    """

    print("\n========== CEK MISSING VALUE ==========")
    missing_before = df.isnull().sum()
    print("Missing value sebelum penanganan:")
    print(missing_before)
    df = df.copy()

    # Menghapus baris dengan target kosong.
    df = df.dropna(subset=[TARGET_COLUMN])

    # Mengisi missing value numerik dengan median.
    for col in NUMERIC_FEATURES:
        if df[col].isnull().any():
            df[col] = df[col].fillna(
                df[col].median()
            )

    # Mengisi missing value kategorikal dengan modus.
    for col in CATEGORICAL_FEATURES:
        if df[col].isnull().any():
            df[col] = df[col].fillna(
                df[col].mode()[0]
            )

    print("\nMissing value setelah penanganan:")
    print(
        df[FEATURE_COLUMNS + [TARGET_COLUMN]]
        .isnull()
        .sum()
    )
    return df

# ============================================================
# 3. PREPROCESSING DAN PEMBAGIAN DATA
# ============================================================
def create_onehot_encoder():
    """
    Membuat OneHotEncoder yang kompatibel dengan
    beberapa versi scikit-learn.
    """

    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False
        )

def prepare_data(data_path):
    """
    Mengembalikan:
    X_train, X_test, y_train, y_test.

    Urutan:
    1. Load dataset.
    2. Cek missing value.
    3. Buang kolom pengenal dan target leakage.
    4. Pisahkan fitur dan target.
    5. Split stratified 80:20.
    6. Encoding fitur kategorikal.
    7. MinMaxScaler.

    Scaler dan encoder hanya di-fit pada data training
    untuk mencegah data leakage.
    """

    df = load_dataset(data_path)
    df = check_missing_values(df)

    # UDI dan Product ID hanya pengenal.
    # Failure Type tidak digunakan karena dapat
    # menyebabkan target leakage.

    columns_to_drop = [
        col for col in [
            "UDI",
            "Product ID",
            "Failure Type"
        ]
        if col in df.columns
    ]

    df = df.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    unique_targets = set(y.unique())

    if not unique_targets.issubset({0, 1}):
        raise ValueError(
            "Target harus berupa klasifikasi biner 0 dan 1. "
            f"Nilai yang ditemukan: {unique_targets}"
        )

    print("\n========== DISTRIBUSI TARGET ==========")
    print(y.value_counts().sort_index())
    print("\nPersentase target:")
    print(
        (
            y.value_counts(normalize=True)
            .sort_index() * 100
        ).round(2)
    )

    # Split dilakukan sebelum scaler dan encoder di-fit.
    X_train_raw, X_test_raw, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y
        )
    )
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                MinMaxScaler(),
                NUMERIC_FEATURES
            ),
            (
                "cat",
                create_onehot_encoder(),
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop"
    )

    X_train = preprocessor.fit_transform(
        X_train_raw
    )
    X_test = preprocessor.transform(
        X_test_raw
    )
    X_train = np.asarray(
        X_train,
        dtype=np.float32
    )
    X_test = np.asarray(
        X_test,
        dtype=np.float32
    )
    y_train = np.asarray(
        y_train,
        dtype=np.int32
    )
    y_test = np.asarray(
        y_test,
        dtype=np.int32
    )

    # Simpan preprocessing untuk kebutuhan integrasi.
    joblib.dump(
        preprocessor,
        os.path.join(
            MODELS_DIR,
            "preprocessor.pkl"
        )
    )

    print("\n========== HASIL PREPROCESSING ==========")
    print("Jumlah data training:", X_train.shape[0])
    print("Jumlah data testing :", X_test.shape[0])
    print(
        "Jumlah fitur setelah encoding:",
        X_train.shape[1]
    )
    print(
        "Distribusi y_train:",
        np.unique(y_train, return_counts=True)
    )
    print(
        "Distribusi y_test:",
        np.unique(y_test, return_counts=True)
    )
    return X_train, X_test, y_train, y_test

# ============================================================
# 4. RESHAPE INPUT CNN
# ============================================================
def reshape_for_cnn(X):
    """
    CNN 1D membutuhkan input 3 dimensi:

    (jumlah_data, jumlah_fitur, jumlah_channel)
    Karena data berupa fitur tabular, setiap baris
    diubah menjadi urutan fitur dengan satu channel.
    """

    X = np.asarray(
        X,
        dtype=np.float32
    )

    return X.reshape(
        X.shape[0],
        X.shape[1],
        1
    )

# ============================================================
# 5. MEMBANGUN MODEL CNN
# ============================================================
def build_cnn(
    input_shape,
    filters=32,
    kernel_size=3,
    learning_rate=0.001
):
    """
    Membangun model CNN 1D untuk klasifikasi biner.
    Parameter dapat diubah saat hyperparameter tuning.
    Konfigurasi terbaik hasil tuning Skenario 1
    digunakan kembali untuk Skenario 2 dan skenario lainnya.
    """

    model = tf.keras.Sequential([
        tf.keras.layers.Input(
            shape=input_shape
        ),
        tf.keras.layers.Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling1D(
            pool_size=2,
            padding="same"
        ),

        tf.keras.layers.Conv1D(
            filters=filters * 2,
            kernel_size=kernel_size,
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.GlobalMaxPooling1D(),
        tf.keras.layers.Dense(
            64,
            activation="relu"
        ),

        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(
            1,
            activation="sigmoid"
        )
    ])

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate
    )

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model

def get_early_stopping():
    """
    Menghentikan training jika validation loss
    tidak mengalami perbaikan.
    """
    return tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    )

# ============================================================
# 6. EVALUASI MODEL
# ============================================================
def evaluate_model(
    model,
    X_test,
    y_test,
    train_time,
    scenario_name
):
    """
    Evaluasi model dan pengukuran waktu testing.
    Waktu testing hanya menghitung proses predict.
    """
    start_test = time.perf_counter()
    y_probability = model.predict(
        X_test,
        verbose=0
    ).ravel()
    test_time = (
        time.perf_counter() - start_test
    )
    y_prediction = (
        y_probability >= 0.5
    ).astype(int)
    accuracy = accuracy_score(
        y_test,
        y_prediction
    )
    precision = precision_score(
        y_test,
        y_prediction,
        zero_division=0
    )
    recall = recall_score(
        y_test,
        y_prediction,
        zero_division=0
    )

    try:
        auc = roc_auc_score(
            y_test,
            y_probability
        )

    except ValueError:
        auc = np.nan

    print(
        f"\n========== EVALUASI {scenario_name} =========="
    )
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"AUC       : {auc:.4f}")
    print(
        f"Training time: {train_time:.4f} detik"
    )
    print(
        f"Testing time : {test_time:.4f} detik"
    )
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_prediction,
            target_names=[
                "Normal (0)",
                "Gagal (1)"
            ],
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------
    cm = confusion_matrix(
        y_test,
        y_prediction
    )

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Gagal"],
        yticklabels=["Normal", "Gagal"]
    )
    plt.title(
        f"Confusion Matrix - {scenario_name}"
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            CONFUSION_MATRIX_DIR,
            f"confusion_matrix_{scenario_name}.png"
        ),
        dpi=300
    )
    plt.close()

    # --------------------------------------------------------
    # ROC CURVE
    # --------------------------------------------------------
    if len(np.unique(y_test)) == 2:

        fpr, tpr, _ = roc_curve(
            y_test,
            y_probability
        )
        plt.figure(figsize=(6, 5))
        plt.plot(
            fpr,
            tpr,
            label=f"AUC = {auc:.4f}"
        )
        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--"
        )
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(
            f"ROC Curve - {scenario_name}"
        )
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            os.path.join(
                ROC_CURVE_DIR,
                f"roc_curve_{scenario_name}.png"
            ),
            dpi=300
        )
        plt.close()

    return {
        "skenario": scenario_name,
        "akurasi": accuracy,
        "presisi": precision,
        "recall": recall,
        "auc": auc,
        "waktu_training": train_time,
        "waktu_testing": test_time
    }

# ============================================================
# 7. HYPERPARAMETER TUNING SKENARIO 1
# ============================================================
def tune_hyperparameters(X_train, y_train):
    """
    Tuning menggunakan validation_split dari data training.

    Data testing tidak digunakan dalam pemilihan
    hyperparameter.

    Parameter yang diuji:
    - jumlah filter
    - kernel size
    - learning rate
    - batch size
    - epoch
    """

    print(
        "\n========== HYPERPARAMETER TUNING =========="
    )
    X_train_cnn = reshape_for_cnn(
        X_train
    )
    parameter_grid = {
        "filters": [32, 64],
        "kernel_size": [3, 5],
        "learning_rate": [0.001, 0.0005],
        "batch_size": [32, 64],
        "epochs": [20, 30]
    }

    keys = list(
        parameter_grid.keys()
    )

    combinations = list(
        itertools.product(
            *[
                parameter_grid[key]
                for key in keys
            ]
        )
    )

    tuning_results = []

    best_score = -1
    best_params = None

    for index, values in enumerate(
        combinations,
        start=1
    ):

        params = dict(
            zip(keys, values)
        )

        print(
            f"\nTuning {index}/{len(combinations)}"
        )
        print("Parameter:", params)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(
            RANDOM_STATE
        )

        model = build_cnn(
            input_shape=(
                X_train_cnn.shape[1],
                X_train_cnn.shape[2]
            ),
            filters=params["filters"],
            kernel_size=params["kernel_size"],
            learning_rate=params["learning_rate"]
        )

        start_train = time.perf_counter()
        history = model.fit(
            X_train_cnn,
            y_train,
            validation_split=0.20,
            epochs=params["epochs"],
            batch_size=params["batch_size"],
            callbacks=[get_early_stopping()],
            verbose=0,
            shuffle=True
        )
        train_time = (
            time.perf_counter() - start_train
        )
        best_val_accuracy = float(
            max(history.history["val_accuracy"])
        )
        best_val_loss = float(
            min(history.history["val_loss"])
        )
        result = {
            **params,
            "validation_accuracy": best_val_accuracy,
            "validation_loss": best_val_loss,
            "training_time": train_time
        }
        tuning_results.append(result)

        print(
            f"Validation accuracy: {best_val_accuracy:.4f}"
        )
        print(
            f"Validation loss    : {best_val_loss:.4f}"
        )
        print(
            f"Training time      : {train_time:.2f} detik"
        )

        # Memilih konfigurasi dengan validation accuracy tertinggi.
        # Jika sama, pilih validation loss lebih rendah.
        if (
            best_val_accuracy > best_score
            or (
                best_val_accuracy == best_score
                and (
                    best_params is None
                    or best_val_loss
                    < best_params["validation_loss"]
                )
            )
        ):

            best_score = best_val_accuracy

            best_params = {
                **params,
                "validation_loss": best_val_loss
            }

    # Menyimpan seluruh hasil tuning.

    tuning_df = pd.DataFrame(
        tuning_results
    )

    tuning_df.to_csv(
        os.path.join(
            RESULTS_DIR,
            "hasil_hyperparameter_tuning.csv"
        ),
        index=False
    )

    print(
        "\n========== PARAMETER TERBAIK =========="
    )
    print(best_params)

    # Menyimpan konfigurasi terbaik agar
    # dapat dibagikan kepada anggota lain.
    pd.DataFrame(
        [best_params]
    ).to_csv(
        os.path.join(
            RESULTS_DIR,
            "best_cnn_config.csv"
        ),
        index=False
    )

    return best_params

# ============================================================
# 8. MENJALANKAN SATU SKENARIO
# ============================================================
def run_scenario(
    scenario_name,
    X_train,
    X_test,
    y_train,
    y_test,
    best_params
):
    """
    Training dan evaluasi satu skenario CNN.
    """

    X_train_cnn = reshape_for_cnn(
        X_train
    )
    X_test_cnn = reshape_for_cnn(
        X_test
    )

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(
        RANDOM_STATE
    )

    model = build_cnn(
        input_shape=(
            X_train_cnn.shape[1],
            X_train_cnn.shape[2]
        ),
        filters=int(best_params["filters"]),
        kernel_size=int(best_params["kernel_size"]),
        learning_rate=float(
            best_params["learning_rate"]
        )
    )

    start_train = time.perf_counter()
    model.fit(
        X_train_cnn,
        y_train,
        validation_split=0.20,
        epochs=int(best_params["epochs"]),
        batch_size=int(best_params["batch_size"]),
        callbacks=[get_early_stopping()],
        verbose=1,
        shuffle=True
    )

    train_time = (
        time.perf_counter() - start_train
    )

    metrics = evaluate_model(
        model,
        X_test_cnn,
        y_test,
        train_time,
        scenario_name
    )

    # Menyimpan model ke folder models.

    model.save(
        os.path.join(
            MODELS_DIR,
            f"model_{scenario_name}.keras"
        )
    )

    return model, metrics

# ============================================================
# 9. SKENARIO 1 - BASELINE
# ============================================================

def scenario_1_baseline(
    X_train,
    X_test,
    y_train,
    y_test,
    best_params
):
    """
    Skenario 1:

    Cek Missing Value
    -> MinMaxScaler
    -> CNN
    -> Evaluasi
    """

    print("\n\n############################################")
    print("SKENARIO 1 - BASELINE CNN")
    print("############################################")
    return run_scenario(
        "Skenario_1_Baseline",
        X_train,
        X_test,
        y_train,
        y_test,
        best_params
    )

# ============================================================
# 10. SKENARIO 2 - PCA
# ============================================================
def scenario_2_pca(
    X_train,
    X_test,
    y_train,
    y_test,
    best_params
):
    """
    Skenario 2:

    Cek Missing Value
    -> MinMaxScaler
    -> PCA
    -> CNN
    -> Evaluasi

    PCA hanya di-fit pada data training.
    Data testing hanya ditransform menggunakan
    PCA yang sudah di-fit pada data training.
    """

    print("\n\n############################################")
    print("SKENARIO 2 - PCA + CNN")
    print("############################################")
    pca = PCA(
        n_components=0.95,
        random_state=RANDOM_STATE
    )

    X_train_pca = pca.fit_transform( X_train )
    X_test_pca = pca.transform(
        X_test
    )

    print("\n========== HASIL PCA ==========")
    print("Jumlah fitur sebelum PCA:",X_train.shape[1])
    print("Jumlah komponen setelah PCA:",X_train_pca.shape[1])
    print(
        "Total explained variance ratio:",
        round(
            float(
                np.sum(
                    pca.explained_variance_ratio_
                )
            ),
            4
        )
    )

    # Menyimpan PCA untuk kebutuhan integrasi/UI.

    joblib.dump(
        pca,
        os.path.join(
            MODELS_DIR,
            "pca_transformer.pkl"
        )
    )

    return run_scenario(
        "Skenario_2_PCA",
        X_train_pca,
        X_test_pca,
        y_train,
        y_test,
        best_params
    )

# ============================================================
# 11. MENYIMPAN HASIL PERTAMA
# ============================================================
def save_results(results):
    """
    Menyimpan hasil Skenario 1 dan 2 ke CSV.
    """

    results_df = pd.DataFrame(
        results
    )

    output_path = os.path.join(
        RESULTS_DIR,
        "results_pertama.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\n========== RINGKASAN HASIL PERTAMA ==========")
    print(results_df.to_string(index=False))
    print(f"\nHasil disimpan ke: {output_path}")

# ============================================================
# 12. MAIN PROGRAM
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description=(
            "UAS ML - Orang 1 Fondasi dan Baseline CNN"
        )
    )

    parser.add_argument(
        "--data",
        type=str,
        default=os.path.join(
            DATA_DIR,
            "predictive_maintenance.csv"
        ),
        help="Path file dataset CSV"
    )
    args = parser.parse_args()

    print( "==============================================" )
    print( "UAS PRAKTIKUM MACHINE LEARNING - BAGIAN II CNN" )
    print( "PERTAMA: FONDASI DAN BASELINE" )
    print( "==============================================")
    print( "\nLokasi dataset:",args.data )
    print( "Lokasi output:",  PROJECT_DIR )

    # --------------------------------------------------------
    # PERSIAPAN DATA
    # --------------------------------------------------------
    X_train, X_test, y_train, y_test = prepare_data(
        args.data
    )

    # --------------------------------------------------------
    # HYPERPARAMETER TUNING
    # --------------------------------------------------------
    best_params = tune_hyperparameters(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # SKENARIO 1
    # --------------------------------------------------------
    _, result_s1 = scenario_1_baseline(
        X_train,
        X_test,
        y_train,
        y_test,
        best_params
    )

    # --------------------------------------------------------
    # SKENARIO 2
    # --------------------------------------------------------
    _, result_s2 = scenario_2_pca(
        X_train,
        X_test,
        y_train,
        y_test,
        best_params
    )

    # --------------------------------------------------------
    # MENYIMPAN HASIL KEDUA SKENARIO
    # --------------------------------------------------------
    save_results([ result_s1, result_s2 ])
    print( "\nProses Orang 1 selesai." )
    print( "Model tersimpan di:", MODELS_DIR )
    print( "Hasil tersimpan di:", RESULTS_DIR )
    print( "Visualisasi tersimpan di:", IMAGES_DIR )

if __name__ == "__main__":
    main()
