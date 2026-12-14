"""
Panel ekonometri ve makine öğrenmesi modelleri:
- Sabit Etkiler (Fixed Effects - PanelOLS / Within tahmincisi)
- Rassal Etkiler (Random Effects - Swamy-Arora GLS)
- Hausman Testi (FE vs RE seçimi)
- Panel Tabanlı Gradient Boosting (GBR)
- Probleme özgü değerlendirme metrikleri: Within-R2, Between-R2, Overall-R2, AIC, BIC, Panel RMSE
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor

from src.config import FEATURE_COLS, GBR_FEATURE_COLS, RANDOM_STATE, TARGET_COL

try:
    from linearmodels.panel import PanelOLS, RandomEffects
    HAS_LINEARMODELS = True
except ImportError:
    HAS_LINEARMODELS = False


def add_constant_col(df: pd.DataFrame) -> pd.DataFrame:
    """statsmodels bağımlılığı olmadan sabit terim (const = 1.0) ekler."""
    out = df.copy()
    if "const" not in out.columns:
        out.insert(0, "const", 1.0)
    return out


def compute_panel_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    n_params: int | None = None,
) -> dict:
    """
    Panel veri modellerinin ortak kıyaslaması için:
    Within-R², Between-R², Overall-R², Panel RMSE ve (eğitim setinde) AIC / BIC hesaplar.
    """
    df_eval = pd.DataFrame({"y": y_true.values, "yhat": y_pred.values}, index=y_true.index)
    residuals = df_eval["y"] - df_eval["yhat"]

    rmse = float(np.sqrt(np.mean(residuals**2)))

    ss_res_overall = float(np.sum(residuals**2))
    ss_tot_overall = float(np.sum((df_eval["y"] - df_eval["y"].mean()) ** 2))
    overall_r2 = 1.0 - (ss_res_overall / ss_tot_overall) if ss_tot_overall > 0 else np.nan

    entity_means = df_eval.groupby(level=0).transform("mean")
    y_within = df_eval["y"] - entity_means["y"]
    yhat_within = df_eval["yhat"] - entity_means["yhat"]
    ss_res_within = float(np.sum((y_within - yhat_within) ** 2))
    ss_tot_within = float(np.sum(y_within**2))
    within_r2 = 1.0 - (ss_res_within / ss_tot_within) if ss_tot_within > 0 else np.nan

    ent_df = df_eval.groupby(level=0).mean()
    ss_res_between = float(np.sum((ent_df["y"] - ent_df["yhat"]) ** 2))
    ss_tot_between = float(np.sum((ent_df["y"] - ent_df["y"].mean()) ** 2))
    between_r2 = 1.0 - (ss_res_between / ss_tot_between) if ss_tot_between > 0 else np.nan

    metrics = {
        "Within_R2": round(within_r2, 4),
        "Between_R2": round(between_r2, 4),
        "Overall_R2": round(overall_r2, 4),
        "Panel_RMSE": round(rmse, 4),
    }

    if n_params is not None:
        n_obs = len(df_eval)
        rss = max(ss_res_overall, 1e-12)
        aic = n_obs * np.log(rss / n_obs) + 2 * n_params
        bic = n_obs * np.log(rss / n_obs) + n_params * np.log(n_obs)
        metrics["AIC"] = round(float(aic), 2)
        metrics["BIC"] = round(float(bic), 2)

    return metrics


def run_hausman_test_from_arrays(
    b_fe: np.ndarray,
    b_re: np.ndarray,
    cov_fe: np.ndarray,
    cov_re: np.ndarray,
    n_features: int,
) -> dict:
    """
    Sabit Etkiler (FE) ve Rassal Etkiler (RE) katsayıları arasında Hausman testi uygular.
    H0: Birim etkileri açıklayıcı değişkenlerle ilişkisizdir (RE tutarlı ve etkindir).
    H1: Birim etkileri açıklayıcı değişkenlerle ilişkilidir (FE tutarlı, RE tutarsızdır).
    """
    diff = b_fe - b_re
    cov_diff = cov_fe - cov_re

    try:
        inv_cov = np.linalg.inv(cov_diff)
        stat = float(diff.T @ inv_cov @ diff)
        if stat < 0:
            inv_cov = np.linalg.pinv(cov_diff)
            stat = float(abs(diff.T @ inv_cov @ diff))
    except np.linalg.LinAlgError:
        inv_cov = np.linalg.pinv(cov_diff)
        stat = float(abs(diff.T @ inv_cov @ diff))

    p_value = float(1.0 - stats.chi2.cdf(stat, n_features))
    preferred = "Sabit Etkiler (Fixed Effects)" if p_value < 0.05 else "Rassal Etkiler (Random Effects)"

    return {
        "chi2_stat": round(stat, 4),
        "df": n_features,
        "p_value": p_value,
        "preferred_model": preferred,
        "reject_h0": bool(p_value < 0.05),
    }


def _fit_panel_econometrics_fallback(
    y_train: pd.Series,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    feature_cols: list[str],
) -> dict:
    """
    Windows Uygulama Denetimi gibi ortamlarda derlenmiş Cython/DLL dosyaları
    engellenirse saf NumPy/Pandas/SciPy ile birebir Within (FE) ve Swamy-Arora (RE)
    tahmincilerini çalıştırır.
    """
    entities_tr = y_train.index.get_level_values(0)
    entities_te = X_test.index.get_level_values(0)

    # 1. Fixed Effects (Within Estimator)
    y_mean_ent = y_train.groupby(level=0).transform("mean")
    X_mean_ent = X_train[feature_cols].groupby(level=0).transform("mean")
    y_w = (y_train - y_mean_ent).values
    X_w = (X_train[feature_cols] - X_mean_ent).values

    beta_fe = np.linalg.lstsq(X_w, y_w, rcond=None)[0]
    resid_fe = y_w - X_w @ beta_fe
    n_obs = len(y_w)
    n_ent = entities_tr.nunique()
    k = len(feature_cols)
    s2_fe = float((resid_fe @ resid_fe) / (n_obs - n_ent - k))
    cov_fe = s2_fe * np.linalg.inv(X_w.T @ X_w)

    ent_y_m = y_train.groupby(level=0).mean()
    ent_X_m = X_train[feature_cols].groupby(level=0).mean()
    alpha_fe = ent_y_m - (ent_X_m.values @ beta_fe)

    fe_train_pred = pd.Series(
        (X_train[feature_cols].values @ beta_fe) + entities_tr.map(alpha_fe).values,
        index=y_train.index,
    )
    fe_test_pred = pd.Series(
        (X_test[feature_cols].values @ beta_fe) + entities_te.map(alpha_fe).values,
        index=X_test.index,
    )

    # 2. Random Effects (Swamy-Arora GLS)
    X_b = np.column_stack([np.ones(n_ent), ent_X_m.values])
    y_b = ent_y_m.values
    beta_b = np.linalg.lstsq(X_b, y_b, rcond=None)[0]
    resid_b = y_b - X_b @ beta_b
    s2_b = float((resid_b @ resid_b) / max(n_ent - k - 1, 1))
    t_bar = float(y_train.groupby(level=0).size().mean())
    sigma2_u = max(s2_b - s2_fe / t_bar, 0.0)

    t_i = y_train.groupby(level=0).transform("size").values
    theta_i = 1.0 - np.sqrt(s2_fe / (s2_fe + t_i * sigma2_u))

    X_re_full = add_constant_col(X_train[feature_cols])
    X_re_mean = X_re_full.groupby(level=0).transform("mean")
    y_gls = (y_train - theta_i * y_mean_ent).values
    X_gls = (X_re_full - theta_i[:, None] * X_re_mean).values

    beta_re_full = np.linalg.lstsq(X_gls, y_gls, rcond=None)[0]
    resid_re = y_gls - X_gls @ beta_re_full
    s2_re = float((resid_re @ resid_re) / (n_obs - k - 1))
    cov_re_full = s2_re * np.linalg.inv(X_gls.T @ X_gls)

    beta_re = beta_re_full[1:]
    cov_re = cov_re_full[1:, 1:]

    X_test_full = add_constant_col(X_test[feature_cols])
    re_train_pred = pd.Series(X_re_full.values @ beta_re_full, index=y_train.index)
    re_test_pred = pd.Series(X_test_full.values @ beta_re_full, index=X_test.index)

    hausman = run_hausman_test_from_arrays(beta_fe, beta_re, cov_fe, cov_re, k)

    return {
        "hausman": hausman,
        "fe_params": {col: round(float(val), 4) for col, val in zip(feature_cols, beta_fe)},
        "re_params": {col: round(float(val), 4) for col, val in zip(feature_cols, beta_re)},
        "fe_train_pred": fe_train_pred,
        "fe_test_pred": fe_test_pred,
        "re_train_pred": re_train_pred,
        "re_test_pred": re_test_pred,
    }


def train_and_evaluate_models(data_bundle: dict) -> dict:
    """
    FE, RE ve Panel Tabanlı Gradient Boosting modellerini eğitir,
    Hausman testini çalıştırır ve eğitim/test metriklerini döndürür.
    """
    train_panel = data_bundle["train_panel"]
    test_panel = data_bundle["test_panel"]

    y_train = train_panel[TARGET_COL]
    y_test = test_panel[TARGET_COL]

    X_train_lm = add_constant_col(train_panel[FEATURE_COLS])
    X_test_lm = add_constant_col(test_panel[FEATURE_COLS])

    if HAS_LINEARMODELS:
        try:
            # 1. Sabit Etkiler (Fixed Effects - Entity Effects)
            fe_model = PanelOLS(y_train, X_train_lm, entity_effects=True)
            fe_res = fe_model.fit(cov_type="clustered", cluster_entity=True)

            fe_effects = fe_res.estimated_effects["estimated_effects"].groupby(level=0).first()
            fe_train_pred = pd.Series(
                (
                    fe_res.predict(X_train_lm)["predictions"]
                    + train_panel.index.get_level_values(0).map(fe_effects).values
                ).values,
                index=y_train.index,
            )
            fe_test_pred = pd.Series(
                (
                    fe_res.predict(X_test_lm)["predictions"]
                    + test_panel.index.get_level_values(0).map(fe_effects).values
                ).values,
                index=y_test.index,
            )

            # 2. Rassal Etkiler (Random Effects)
            re_model = RandomEffects(y_train, X_train_lm)
            re_res = re_model.fit(cov_type="clustered", cluster_entity=True)

            re_train_pred = pd.Series(re_res.predict(X_train_lm)["predictions"].values, index=y_train.index)
            re_test_pred = pd.Series(re_res.predict(X_test_lm)["predictions"].values, index=y_test.index)

            # Hausman Testi (standart kovaryans varsayımı altında)
            fe_unclustered = PanelOLS(y_train, X_train_lm, entity_effects=True).fit()
            re_unclustered = RandomEffects(y_train, X_train_lm).fit()
            hausman = run_hausman_test_from_arrays(
                fe_unclustered.params[FEATURE_COLS].values,
                re_unclustered.params[FEATURE_COLS].values,
                fe_unclustered.cov.loc[FEATURE_COLS, FEATURE_COLS].values,
                re_unclustered.cov.loc[FEATURE_COLS, FEATURE_COLS].values,
                len(FEATURE_COLS),
            )
            fe_params = {col: round(float(fe_res.params[col]), 4) for col in FEATURE_COLS}
            re_params = {col: round(float(re_res.params[col]), 4) for col in FEATURE_COLS}
        except ImportError:
            econ = _fit_panel_econometrics_fallback(y_train, train_panel[FEATURE_COLS], test_panel[FEATURE_COLS], FEATURE_COLS)
            hausman = econ["hausman"]
            fe_params = econ["fe_params"]
            re_params = econ["re_params"]
            fe_train_pred = econ["fe_train_pred"]
            fe_test_pred = econ["fe_test_pred"]
            re_train_pred = econ["re_train_pred"]
            re_test_pred = econ["re_test_pred"]
    else:
        econ = _fit_panel_econometrics_fallback(y_train, train_panel[FEATURE_COLS], test_panel[FEATURE_COLS], FEATURE_COLS)
        hausman = econ["hausman"]
        fe_params = econ["fe_params"]
        re_params = econ["re_params"]
        fe_train_pred = econ["fe_train_pred"]
        fe_test_pred = econ["fe_test_pred"]
        re_train_pred = econ["re_train_pred"]
        re_test_pred = econ["re_test_pred"]

    # 3. Panel Tabanlı Gradient Boosting (ölçeklenmiş gecikmeler + eğitimden öğrenilen birim baz etkisi)
    gbr_model = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        min_samples_leaf=15,
        random_state=RANDOM_STATE,
    )
    gbr_model.fit(train_panel[GBR_FEATURE_COLS], y_train)

    gbr_train_pred = pd.Series(gbr_model.predict(train_panel[GBR_FEATURE_COLS]), index=y_train.index)
    gbr_test_pred = pd.Series(gbr_model.predict(test_panel[GBR_FEATURE_COLS]), index=y_test.index)

    n_entities = data_bundle["n_common_entities"]
    n_fe_params = len(FEATURE_COLS) + n_entities
    n_re_params = len(FEATURE_COLS) + 2
    n_gbr_params = len(GBR_FEATURE_COLS) + gbr_model.n_estimators

    results = {
        "hausman": hausman,
        "fe_params": fe_params,
        "re_params": re_params,
        "metrics_train": {
            "Sabit Etkiler (FE)": compute_panel_metrics(y_train, fe_train_pred, n_params=n_fe_params),
            "Rassal Etkiler (RE)": compute_panel_metrics(y_train, re_train_pred, n_params=n_re_params),
            "Panel Gradient Boosting": compute_panel_metrics(y_train, gbr_train_pred, n_params=n_gbr_params),
        },
        "metrics_test": {
            "Sabit Etkiler (FE)": compute_panel_metrics(y_test, fe_test_pred),
            "Rassal Etkiler (RE)": compute_panel_metrics(y_test, re_test_pred),
            "Panel Gradient Boosting": compute_panel_metrics(y_test, gbr_test_pred),
        },
        "predictions_test": {
            "y_true": y_test,
            "Sabit Etkiler (FE)": fe_test_pred,
            "Rassal Etkiler (RE)": re_test_pred,
            "Panel Gradient Boosting": gbr_test_pred,
        },
        "gbr_model": gbr_model,
    }
    return results
