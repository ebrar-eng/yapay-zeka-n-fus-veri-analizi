"""
Açıklanabilirlik (Feature Importance) ve Hata Analizi görselleştirme modülü:
- Oyun teorisi temelli SHAP Summary Plot
- Permutation Importance sıralaması
- Model karşılaştırma grafiği
- Hata analizi (gerçek vs tahmin ve kalıntı dağılımı)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from src.config import FEATURE_LABELS_TR, RANDOM_STATE

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def generate_shap_summary(
    gbr_model,
    X_test: pd.DataFrame,
    figures_dir: Path,
) -> dict:
    """TreeExplainer ile SHAP değerlerini hesaplar ve Summary Plot kaydeder."""
    explainer = shap.TreeExplainer(gbr_model)
    shap_values = explainer.shap_values(X_test)

    display_names = [FEATURE_LABELS_TR[c] for c in X_test.columns]
    X_display = X_test.copy()
    X_display.columns = display_names

    plt.figure(figsize=(7.0, 4.0), dpi=220)
    shap.summary_plot(
        shap_values,
        X_display,
        show=False,
        plot_size=(7.0, 4.0),
    )
    plt.title("SHAP Özet Grafiği (Panel Gradient Boosting - Test Seti)", fontsize=11, fontweight="bold", pad=10)
    plt.xlabel("SHAP Değeri (Tahmine Katkı - % Puan)", fontsize=9.5)
    plt.tight_layout()
    out_path = figures_dir / "shap_summary_plot.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close("all")

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    ranking = sorted(
        [
            {"feature": col, "label": FEATURE_LABELS_TR[col], "mean_abs_shap": round(float(val), 4)}
            for col, val in zip(X_test.columns, mean_abs_shap)
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )
    return {"path": str(out_path), "ranking": ranking}


def generate_permutation_importance(
    gbr_model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    figures_dir: Path,
) -> dict:
    """Test seti üzerinde Permutation Importance hesaplar ve yatay bar grafiği kaydeder."""
    perm = permutation_importance(
        gbr_model,
        X_test,
        y_test,
        n_repeats=20,
        random_state=RANDOM_STATE,
        scoring="neg_root_mean_squared_error",
    )
    importances = perm.importances_mean
    stds = perm.importances_std

    order = np.argsort(importances)
    labels = [FEATURE_LABELS_TR[X_test.columns[i]] for i in order]
    vals = importances[order]
    errs = stds[order]

    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=220)
    bars = ax.barh(labels, vals, xerr=errs, color="#2563eb", edgecolor="#1e3a8a", alpha=0.9, capsize=3)
    ax.set_xlabel("RMSE Artışı (Öznitelik Karıştırıldığında Hata Büyümesi)", fontsize=9.5)
    ax.set_title("Permutation Importance Sıralaması (Test Seti, 20 Tekrar)", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    max_val = max(vals) if len(vals) else 1.0
    for bar, v in zip(bars, vals):
        ax.text(v + max_val * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.5)

    ax.set_xlim(0, max_val * 1.18)
    plt.tight_layout()
    out_path = figures_dir / "permutation_importance.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    ranking = sorted(
        [
            {
                "feature": col,
                "label": FEATURE_LABELS_TR[col],
                "importance_mean": round(float(m), 4),
                "importance_std": round(float(s), 4),
            }
            for col, m, s in zip(X_test.columns, importances, stds)
        ],
        key=lambda x: x["importance_mean"],
        reverse=True,
    )
    return {"path": str(out_path), "ranking": ranking}


def generate_model_comparison_plot(metrics_test: dict, figures_dir: Path) -> str:
    """Üç modelin Test seti R² bileşenleri ve Panel RMSE karşılaştırmasını çizer."""
    models = list(metrics_test.keys())
    within_vals = [metrics_test[m]["Within_R2"] for m in models]
    overall_vals = [metrics_test[m]["Overall_R2"] for m in models]
    rmse_vals = [metrics_test[m]["Panel_RMSE"] for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.5), dpi=220)

    x = np.arange(len(models))
    w = 0.34
    b1 = ax1.bar(x - w / 2, within_vals, width=w, label="Within-R²", color="#0f766e")
    b2 = ax1.bar(x + w / 2, overall_vals, width=w, label="Overall-R²", color="#2563eb")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Sabit Etkiler\n(FE)", "Rassal Etkiler\n(RE)", "Panel\nGBR"], fontsize=9)
    ax1.set_ylim(0, 1.22)
    ax1.set_ylabel("Açıklayıcılık (R²)", fontsize=9.5)
    ax1.set_title("Test Seti R² Karşılaştırması", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    colors = ["#0f766e", "#64748b", "#2563eb"]
    b3 = ax2.bar(x, rmse_vals, width=0.5, color=colors)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Sabit Etkiler\n(FE)", "Rassal Etkiler\n(RE)", "Panel\nGBR"], fontsize=9)
    ax2.set_ylabel("Panel RMSE (% Puan)", fontsize=9.5)
    ax2.set_title("Test Seti Panel RMSE (Düşük = İyi)", fontsize=10.5, fontweight="bold", pad=8)
    ax2.set_ylim(0, max(rmse_vals) * 1.22)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + max(rmse_vals) * 0.025, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    out_path = figures_dir / "model_comparison.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def generate_error_analysis(
    y_true: pd.Series,
    y_pred: pd.Series,
    best_model_name: str,
    figures_dir: Path,
) -> dict:
    """En iyi model için Gerçek vs Tahmin ve Kalıntı (Residual) analizini üretir."""
    residuals = y_true - y_pred
    abs_err = residuals.abs()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.4), dpi=220)

    ax1.scatter(y_true, y_pred, alpha=0.35, s=14, color="#2563eb", edgecolors="none")
    lims = [min(y_true.min(), y_pred.min()) - 0.3, max(y_true.max(), y_pred.max()) + 0.3]
    ax1.plot(lims, lims, "r--", linewidth=1.2, label="Mükemmel Tahmin (y = x)")
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_xlabel("Gerçek Artış Hızı (%)", fontsize=9.5)
    ax1.set_ylabel("Tahmin Edilen Artış Hızı (%)", fontsize=9.5)
    ax1.set_title(f"Gerçek vs Tahmin ({best_model_name})", fontsize=10, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8, loc="upper left")
    ax1.grid(linestyle="--", alpha=0.35)

    ax2.hist(residuals, bins=35, color="#0f766e", edgecolor="#ffffff", alpha=0.85)
    ax2.axvline(0, color="#dc2626", linestyle="--", linewidth=1.2)
    ax2.set_xlabel("Tahmin Hatası / Kalıntı (Gerçek - Tahmin)", fontsize=9.5)
    ax2.set_ylabel("Gözlem Sayısı", fontsize=9.5)
    ax2.set_title("Test Seti Kalıntı Dağılımı", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_path = figures_dir / "error_analysis.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    err_df = pd.DataFrame(
        {
            "Country": y_true.index.get_level_values(0),
            "Year": y_true.index.get_level_values(1),
            "Actual": y_true.values,
            "Predicted": y_pred.values,
            "Abs_Error": abs_err.values,
        }
    ).sort_values("Abs_Error", ascending=False)

    top_errors = [
        {
            "Country": str(r["Country"]),
            "Year": int(r["Year"]),
            "Actual": round(float(r["Actual"]), 3),
            "Predicted": round(float(r["Predicted"]), 3),
            "Abs_Error": round(float(r["Abs_Error"]), 3),
        }
        for _, r in err_df.head(5).iterrows()
    ]

    within_half_pct = float((abs_err <= 0.5).mean() * 100.0)
    within_one_pct = float((abs_err <= 1.0).mean() * 100.0)

    return {
        "path": str(out_path),
        "best_model_name": best_model_name,
        "within_0_5_pct_share": round(within_half_pct, 2),
        "within_1_0_pct_share": round(within_one_pct, 2),
        "top_errors": top_errors,
    }
