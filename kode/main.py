import sys

sys.dont_write_bytecode = True 

import argparse
import os

import pandas as pd

import cnn
from evaluasi import RESULTS_FINAL_CSV, save_result
from skenario_imbalanced import (
    RESAMPLERS,
    load_best_params,
    run_imbalanced_scenario,
    skenario_3,
    skenario_5,
)


def main():
    parser = argparse.ArgumentParser(description="UAS ML CNN - run final S1 sampai S6")
    parser.add_argument(
        "--data",
        type=str,
        default=os.path.join(cnn.DATA_DIR, "predictive_maintenance.csv"),
        help="Path file dataset CSV",
    )
    parser.add_argument(
        "--teknik-a",
        default="SMOTE",
        choices=list(RESAMPLERS),
        help="Teknik imbalanced A (S3 dan S5). Default: SMOTE",
    )
    parser.add_argument(
        "--teknik-b",
        default=None,
        choices=list(RESAMPLERS),
        help="Teknik imbalanced B (S4 dan S6). Kalau kosong, S4 dan S6 dilewati",
    )
    parser.add_argument(
        "--hanya-saya",
        action="store_true",
        help="Jalankan hanya S3 dan S5 (tanpa S1, S2, S4, S6)",
    )
    args = parser.parse_args()

    if args.teknik_b == args.teknik_a:
        parser.error("Teknik A dan B harus berbeda.")

    # Data disiapkan sekali, dipakai semua skenario.
    data = cnn.prepare_data(args.data)
    X_train, X_test, y_train, y_test = data

    # Konfigurasi CNN terbaik dari tuning Orang 1 (tidak tuning ulang).
    best_params = load_best_params()
    print("\nKonfigurasi CNN dipakai:", best_params)

    if not args.hanya_saya:
        _, hasil_s1 = cnn.scenario_1_baseline(X_train, X_test, y_train, y_test, best_params)
        save_result(hasil_s1)
        _, hasil_s2 = cnn.scenario_2_pca(X_train, X_test, y_train, y_test, best_params)
        save_result(hasil_s2)

    skenario_3(data, best_params, args.teknik_a)

    if args.teknik_b and not args.hanya_saya:
        run_imbalanced_scenario(4, args.teknik_b, False, data, best_params)

    skenario_5(data, best_params, args.teknik_a)

    if args.teknik_b and not args.hanya_saya:
        run_imbalanced_scenario(6, args.teknik_b, True, data, best_params)

    tabel = pd.read_csv(RESULTS_FINAL_CSV)
    print("\n========== RINGKASAN HASIL FINAL ==========")
    print(tabel.to_string(index=False))
    print(f"\nTersimpan di: {RESULTS_FINAL_CSV}")


if __name__ == "__main__":
    main()