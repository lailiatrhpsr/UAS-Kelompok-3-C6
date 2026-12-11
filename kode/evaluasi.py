"""
UAS PRAKTIKUM MACHINE LEARNING
BAGIAN II - CNN
ORANG 2: MODUL EVALUASI

Isi:
- evaluate_model(): akurasi, presisi, recall, AUC, waktu testing,
  confusion matrix, dan kurva ROC.
- save_result(): menulis satu baris ke results/results_final.csv.

Nama file gambar dan nama kolom CSV disamakan dengan cnn.py
(punya Orang 1) supaya tabel S1 sampai S6 bisa digabung langsung.
"""

import os
import time

import matplotlib

matplotlib.use("Agg")  # simpan gambar tanpa membuka jendela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
IMAGES_DIR = os.path.join(PROJECT_DIR, "images")
CONFUSION_MATRIX_DIR = os.path.join(IMAGES_DIR, "confusion_matrix")
ROC_CURVE_DIR = os.path.join(IMAGES_DIR, "roc_curve")
RESULTS_FINAL_CSV = os.path.join(RESULTS_DIR, "results_final.csv")

for folder in [RESULTS_DIR, CONFUSION_MATRIX_DIR, ROC_CURVE_DIR]:
    os.makedirs(folder, exist_ok=True)

KOLOM_HASIL = [
    "skenario",
    "akurasi",
    "presisi",
    "recall",
    "auc",
    "waktu_training",
    "waktu_testing",
]


def evaluate_model(model, X_test, y_test, train_time, scenario_name):
    """
    Evaluasi satu model pada data testing asli.

    Waktu testing hanya menghitung model.predict, diukur dengan
    time.perf_counter(), sama seperti di cnn.py.
    """
    start_test = time.perf_counter()
    y_probability = model.predict(X_test, verbose=0).ravel()
    test_time = time.perf_counter() - start_test

    y_prediction = (y_probability >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, y_prediction)
    precision = precision_score(y_test, y_prediction, zero_division=0)
    recall = recall_score(y_test, y_prediction, zero_division=0)

    try:
        auc = roc_auc_score(y_test, y_probability)
    except ValueError:
        auc = np.nan

    print(f"\n========== EVALUASI {scenario_name} ==========")
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"AUC       : {auc:.4f}")
    print(f"Training time: {train_time:.4f} detik")
    print(f"Testing time : {test_time:.4f} detik")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_prediction,
            target_names=["Normal (0)", "Gagal (1)"],
            zero_division=0,
        )
    )

    _simpan_confusion_matrix(y_test, y_prediction, scenario_name)
    _simpan_roc(y_test, y_probability, auc, scenario_name)

    return {
        "skenario": scenario_name,
        "akurasi": accuracy,
        "presisi": precision,
        "recall": recall,
        "auc": auc,
        "waktu_training": train_time,
        "waktu_testing": test_time,
    }


def _simpan_confusion_matrix(y_test, y_prediction, scenario_name):
    cm = confusion_matrix(y_test, y_prediction)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Gagal"])
    ax.set_yticklabels(["Normal", "Gagal"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - {scenario_name}")

    batas = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]:d}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > batas else "black",
            )
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(
        os.path.join(CONFUSION_MATRIX_DIR, f"confusion_matrix_{scenario_name}.png"),
        dpi=300,
    )
    plt.close(fig)


def _simpan_roc(y_test, y_probability, auc, scenario_name):
    if len(np.unique(y_test)) != 2:
        return

    fpr, tpr, _ = roc_curve(y_test, y_probability)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve - {scenario_name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        os.path.join(ROC_CURVE_DIR, f"roc_curve_{scenario_name}.png"),
        dpi=300,
    )
    plt.close(fig)


def save_result(metrics, path=RESULTS_FINAL_CSV):
    """
    Menambah satu baris ke results_final.csv.
    Jika skenario yang sama dijalankan ulang, barisnya diganti
    (tidak dobel).
    """
    baru = pd.DataFrame([metrics])[KOLOM_HASIL]

    if os.path.exists(path):
        lama = pd.read_csv(path)
        lama = lama[lama["skenario"] != metrics["skenario"]]
        baru = pd.concat([lama, baru], ignore_index=True)

    # Urutkan berdasarkan nomor skenario (Skenario_<n>_...)
    baru["_urut"] = baru["skenario"].str.extract(r"Skenario_(\d+)").astype(int)
    baru = baru.sort_values("_urut").drop(columns="_urut").reset_index(drop=True)

    baru.to_csv(path, index=False)
    return baru