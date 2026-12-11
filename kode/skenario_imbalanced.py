"""
UAS PRAKTIKUM MACHINE LEARNING
BAGIAN II - CNN
ORANG 2: SKENARIO IMBALANCED (S3 dan S5, teknik A)

Satu fungsi generik run_imbalanced_scenario() dipakai untuk semua
skenario imbalanced:
- S3: resampling saja
- S4: resampling teknik lain (punya Orang 3)
- S5: PCA + resampling teknik A
- S6: PCA + resampling teknik B (punya Orang 3)

Arsitektur dan hyperparameter CNN diambil dari
results/best_cnn_config.csv, sama dengan S1 dan S2.
"""

import os
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

import cnn  # milik Orang 1: build_cnn, reshape_for_cnn, dll.
from evaluasi import evaluate_model, save_result

RESAMPLERS = {
    "SMOTE": lambda: SMOTE(random_state=cnn.RANDOM_STATE),
    "SMOTEENN": lambda: SMOTEENN(random_state=cnn.RANDOM_STATE),
    "ROS": lambda: RandomOverSampler(random_state=cnn.RANDOM_STATE),
    "RUS": lambda: RandomUnderSampler(random_state=cnn.RANDOM_STATE),
}


def load_best_params():
    """Baca konfigurasi CNN terbaik hasil tuning Orang 1."""
    path = os.path.join(cnn.RESULTS_DIR, "best_cnn_config.csv")
    return pd.read_csv(path).iloc[0].to_dict()


def _distribusi(y):
    nilai, jumlah = np.unique(y, return_counts=True)
    return dict(zip(nilai.tolist(), jumlah.tolist()))


def run_imbalanced_scenario(nomor, teknik, use_pca, data, best_params):
    """
    Menjalankan satu skenario imbalanced.

    nomor      : nomor skenario (3, 4, 5, atau 6)
    teknik     : kunci di RESAMPLERS, misal "SMOTE"
    use_pca    : True untuk S5 dan S6
    data       : tuple (X_train, X_test, y_train, y_test) dari
                 cnn.prepare_data(), sudah split dan ter-scale
    best_params: dict dari load_best_params()
    """
    if teknik not in RESAMPLERS:
        raise ValueError(f"Teknik harus salah satu dari {list(RESAMPLERS)}")

    X_train, X_test, y_train, y_test = data
    awalan_pca = "PCA_" if use_pca else ""
    scenario_name = f"Skenario_{nomor}_{awalan_pca}{teknik}"

    print("\n\n############################################")
    print(f"SKENARIO {nomor} - {'PCA + ' if use_pca else ''}{teknik} + CNN")
    print("############################################")

    # 1. PCA: fit hanya di data training, testing hanya ditransform.
    #    Pengaturannya sama dengan Skenario 2 (n_components=0.95).
    if use_pca:
        pca = PCA(n_components=0.95, random_state=cnn.RANDOM_STATE)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)
        print(f"Jumlah komponen PCA: {X_train.shape[1]}")

    # 2. Validation diambil dari data training ASLI sebelum resampling.
    #    Kalau tidak, validation_split Keras mengambil 20% data paling
    #    belakang, yaitu sampel sintetis hasil SMOTE.
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        stratify=y_train,
        random_state=cnn.RANDOM_STATE,
    )

    # 3. Resampling hanya di data training. Validation dan testing
    #    dibiarkan asli.
    print("Distribusi y_train sebelum resampling:", _distribusi(y_tr))
    X_tr, y_tr = RESAMPLERS[teknik]().fit_resample(X_tr, y_tr)
    print("Distribusi y_train sesudah resampling:", _distribusi(y_tr))

    X_tr_cnn = cnn.reshape_for_cnn(X_tr)
    X_val_cnn = cnn.reshape_for_cnn(X_val)
    X_test_cnn = cnn.reshape_for_cnn(X_test)
    y_tr = np.asarray(y_tr, dtype=np.int32)
    y_val = np.asarray(y_val, dtype=np.int32)

    # 4. Model: konfigurasi sama dengan S1 dan S2.
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(cnn.RANDOM_STATE)

    model = cnn.build_cnn(
        input_shape=(X_tr_cnn.shape[1], X_tr_cnn.shape[2]),
        filters=int(best_params["filters"]),
        kernel_size=int(best_params["kernel_size"]),
        learning_rate=float(best_params["learning_rate"]),
    )

    # 5. Waktu training hanya mengukur model.fit (aturan teknis no. 6).
    start_train = time.perf_counter()
    model.fit(
        X_tr_cnn,
        y_tr,
        validation_data=(X_val_cnn, y_val),
        epochs=int(best_params["epochs"]),
        batch_size=int(best_params["batch_size"]),
        callbacks=[cnn.get_early_stopping()],
        verbose=1,
        shuffle=True,
    )
    train_time = time.perf_counter() - start_train

    # 6. Evaluasi di data testing asli.
    metrics = evaluate_model(model, X_test_cnn, y_test, train_time, scenario_name)

    model.save(os.path.join(cnn.MODELS_DIR, f"model_{scenario_name}.keras"))
    save_result(metrics)
    return model, metrics


# ---------------- Bagian Orang 2 ----------------
def skenario_3(data, best_params, teknik="SMOTE"):
    return run_imbalanced_scenario(3, teknik, False, data, best_params)


def skenario_5(data, best_params, teknik="SMOTE"):
    return run_imbalanced_scenario(5, teknik, True, data, best_params)