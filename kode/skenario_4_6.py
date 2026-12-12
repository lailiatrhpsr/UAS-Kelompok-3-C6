"""
UAS PRAKTIKUM MACHINE LEARNING
BAGIAN II - CNN
ORANG 3: SKENARIO 4 DAN 6 (TEKNIK IMBALANCED B = SMOTEENN)

Menjalankan S4 (SMOTEENN) dan S6 (PCA + SMOTEENN) secara independen,
memakai modul yang sama dengan Orang 1 (cnn.py) dan Orang 2
(evaluasi.py, skenario_imbalanced.py), supaya hasilnya konsisten
saat digabung ke notebook final oleh Orang 2.

Letakkan file ini di folder yang sama dengan cnn.py, evaluasi.py,
dan skenario_imbalanced.py (folder "kode").

Syarat sebelum dijalankan:
- cnn.py sudah pernah dijalankan minimal sekali, supaya
  results/best_cnn_config.csv sudah ada.
- Package imbalanced-learn sudah terinstall:
      pip install imbalanced-learn

Cara pakai:
    python skenario_4_6.py
    python skenario_4_6.py --teknik SMOTEENN
    python skenario_4_6.py --data "path/ke/predictive_maintenance.csv"
"""

import sys
sys.dont_write_bytecode = True

import argparse
import os

import cnn
from skenario_imbalanced import RESAMPLERS, load_best_params, run_imbalanced_scenario

TEKNIK_B_DEFAULT = "SMOTEENN"


def main():
    parser = argparse.ArgumentParser(
        description="UAS ML CNN - Orang 3: Skenario 4 dan 6"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=os.path.join(cnn.DATA_DIR, "predictive_maintenance.csv"),
        help="Path file dataset CSV",
    )
    parser.add_argument(
        "--teknik",
        default=TEKNIK_B_DEFAULT,
        choices=list(RESAMPLERS),
        help=f"Teknik imbalanced B. Default: {TEKNIK_B_DEFAULT}",
    )
    args = parser.parse_args()

    print("==============================================")
    print("UAS PRAKTIKUM MACHINE LEARNING - BAGIAN II CNN")
    print(f"ORANG 3: SKENARIO 4 DAN 6 ({args.teknik})")
    print("==============================================")

    # prepare_data() deterministik (random_state tetap), jadi split
    # yang dihasilkan di sini identik dengan punya Orang 1 dan Orang 2.
    data = cnn.prepare_data(args.data)

    # Pakai konfigurasi CNN hasil tuning Orang 1, tidak tuning ulang.
    best_params = load_best_params()
    print("\nKonfigurasi CNN dipakai:", best_params)

    # Skenario 4: resampling teknik B saja, tanpa PCA.
    _, hasil_s4 = run_imbalanced_scenario(
        4, args.teknik, False, data, best_params
    )

    # Skenario 6: PCA + resampling teknik B.
    _, hasil_s6 = run_imbalanced_scenario(
        6, args.teknik, True, data, best_params
    )

    print("\n========== RINGKASAN SKENARIO 4 DAN 6 ==========")
    print("S4:", hasil_s4)
    print("S6:", hasil_s6)
    print(f"\nModel tersimpan di : {cnn.MODELS_DIR}")
    print(
        "Hasil tergabung di :",
        os.path.join(cnn.RESULTS_DIR, "results_final.csv"),
    )
    print(f"Gambar tersimpan di: {cnn.IMAGES_DIR}")


if __name__ == "__main__":
    main()