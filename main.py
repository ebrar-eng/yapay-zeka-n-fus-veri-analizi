"""
Modül 6: Panel Veri Analizi - Ana Çalıştırma Dosyası.
Tüm veri ön işleme, Hausman testi, modelleme, hata analizi ve
SHAP / Permutation Importance adımlarını uçtan uca yürütür.
"""
import json
import pandas as pd

from src.config import DATA_PATH, FIGURES_DIR, GBR_FEATURE_COLS, OUTPUT_DIR, RANDOM_STATE, TARGET_COL
from src.explainability import (
    generate_error_analysis,
    generate_model_comparison_plot,
    generate_permutation_importance,
    generate_shap_summary,
)
from src.models import train_and_evaluate_models
from src.preprocessing import prepare_train_test_panels


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Veri seti yükleniyor...")
    df = pd.read_csv(DATA_PATH)

    print("2. Panel yapı kontrolü ve sızıntısız ön işleme yapılıyor...")
    data_bundle = prepare_train_test_panels(df)

    print("3. Sabit Etkiler, Rassal Etkiler, Hausman Testi ve Panel GBR eğitiliyor...")
    model_results = train_and_evaluate_models(data_bundle)

    best_model_name = min(
        model_results["metrics_test"],
        key=lambda m: model_results["metrics_test"][m]["Panel_RMSE"],
    )

    print("4. Görseller, SHAP ve Permutation Importance üretiliyor...")
    X_test_gbr = data_bundle["test_panel"][GBR_FEATURE_COLS]
    y_test = data_bundle["test_panel"][TARGET_COL]

    shap_out = generate_shap_summary(model_results["gbr_model"], X_test_gbr, FIGURES_DIR)
    perm_out = generate_permutation_importance(
        model_results["gbr_model"], X_test_gbr, y_test, FIGURES_DIR
    )
    comp_path = generate_model_comparison_plot(model_results["metrics_test"], FIGURES_DIR)
    err_out = generate_error_analysis(
        y_true=model_results["predictions_test"]["y_true"],
        y_pred=model_results["predictions_test"][best_model_name],
        best_model_name=best_model_name,
        figures_dir=FIGURES_DIR,
    )

    summary = {
        "random_state": RANDOM_STATE,
        "structure_info": data_bundle["structure_info"],
        "interpolated_records": data_bundle["interpolated_records"],
        "n_common_entities": data_bundle["n_common_entities"],
        "train_obs": int(len(data_bundle["train_panel"])),
        "test_obs": int(len(data_bundle["test_panel"])),
        "train_year_range": [
            int(data_bundle["train_panel"].index.get_level_values(1).min()),
            int(data_bundle["train_panel"].index.get_level_values(1).max()),
        ],
        "test_year_range": [
            int(data_bundle["test_panel"].index.get_level_values(1).min()),
            int(data_bundle["test_panel"].index.get_level_values(1).max()),
        ],
        "clipped_counts_train": data_bundle["clipped_counts_train"],
        "clipped_counts_test": data_bundle["clipped_counts_test"],
        "hausman": model_results["hausman"],
        "fe_params": model_results["fe_params"],
        "re_params": model_results["re_params"],
        "metrics_train": model_results["metrics_train"],
        "metrics_test": model_results["metrics_test"],
        "best_model_name": best_model_name,
        "shap_ranking": shap_out["ranking"],
        "permutation_ranking": perm_out["ranking"],
        "error_analysis": {
            "best_model_name": err_out["best_model_name"],
            "within_0_5_pct_share": err_out["within_0_5_pct_share"],
            "within_1_0_pct_share": err_out["within_1_0_pct_share"],
            "top_errors": err_out["top_errors"],
        },
        "figures": {
            "shap": shap_out["path"],
            "permutation": perm_out["path"],
            "comparison": comp_path,
            "error_analysis": err_out["path"],
        },
    }

    results_path = OUTPUT_DIR / "results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n--- TAMAMLANDI ---")
    print("Hausman Testi:", summary["hausman"])
    print("Test Metrikleri:", json.dumps(summary["metrics_test"], ensure_ascii=False, indent=2))
    print("Train Metrikleri:", json.dumps(summary["metrics_train"], ensure_ascii=False, indent=2))
    print("SHAP Sıralaması:", summary["shap_ranking"])
    print("Permutation Sıralaması:", summary["permutation_ranking"])
    print("Hata Analizi:", summary["error_analysis"])


if __name__ == "__main__":
    main()
