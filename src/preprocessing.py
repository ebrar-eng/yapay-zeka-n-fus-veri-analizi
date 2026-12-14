"""
Panel veri ön işleme modülü:
1. Dengeli / dengesiz panel kontrolü
2. Ara eksik yılların doğrusal interpolasyonu (yalnızca ülke içi ara boşluklar)
3. Gecikmeli (lag) özniteliklerin oluşturulması
4. Zamansal eğitim / test ayrımı (veri sızıntısını önlemek için)
5. Aykırı değer baskılama (winsorization), RobustScaler ve birim/zaman merkezlemesi (demeaning)
   -> Tüm istatistiksel parametreler YALNIZCA eğitim seti üzerinde fit edilir.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from src.config import FEATURE_COLS, TARGET_COL, TEST_START_YEAR, TRAIN_END_YEAR


def inspect_panel_structure(df: pd.DataFrame) -> dict:
    """Panelin dengeli/dengesiz durumunu ve eksik gözlem yapısını kontrol eder."""
    n_entities = int(df["Country"].nunique())
    min_year = int(df["Year"].min())
    max_year = int(df["Year"].max())
    n_years = int(df["Year"].nunique())
    total_obs = int(len(df))
    expected_balanced = n_entities * n_years

    counts = df.groupby("Country")["Year"].count()
    unbalanced_entities = counts[counts < n_years].to_dict()
    is_balanced = len(unbalanced_entities) == 0

    missing_by_col = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}

    return {
        "n_entities": n_entities,
        "min_year": min_year,
        "max_year": max_year,
        "n_years": n_years,
        "total_obs": total_obs,
        "expected_balanced_obs": expected_balanced,
        "missing_country_year_cells": expected_balanced - total_obs,
        "is_balanced": is_balanced,
        "unbalanced_entities": {str(k): int(v) for k, v in unbalanced_entities.items()},
        "missing_by_col": missing_by_col,
    }


def interpolate_internal_missing_years(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """
    Her ülke için yalnızca kendi başlangıç ve bitiş yılı arasındaki eksik ara yılları
    tamamlar ve doğrusal interpolasyon uygular. Başlangıç/bitiş dışına yapay ekstrapolasyon
    yapılmaz.
    """
    df = df.sort_values(["Country", "Year"]).copy()
    filled_parts = []
    interpolated_records = []

    for country, group in df.groupby("Country", sort=False):
        yr_min, yr_max = int(group["Year"].min()), int(group["Year"].max())
        full_years = pd.DataFrame({"Year": range(yr_min, yr_max + 1)})
        merged = full_years.merge(group, on="Year", how="left")

        missing_years = merged.loc[merged["Population"].isna(), "Year"].tolist()
        if missing_years:
            merged["Country"] = country
            merged["ISO3"] = group["ISO3"].iloc[0]
            merged["Population"] = merged["Population"].interpolate(method="linear")
            # Nüfus interpolasyonundan sonra artış ve artış hızı tutarlı biçimde yeniden hesaplanır
            merged["Population Growth"] = merged["Population"].diff()
            merged["Growth Rate (%)"] = (
                merged["Population Growth"] / merged["Population"].shift(1) * 100.0
            )
            merged["Decade"] = (merged["Year"] // 10 * 10).astype(str) + "s"
            interpolated_records.append(
                {
                    "Country": country,
                    "interpolated_years": [int(y) for y in missing_years],
                    "count": len(missing_years),
                }
            )
        filled_parts.append(merged)

    result = pd.concat(filled_parts, ignore_index=True)
    return result, interpolated_records


def build_panel_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Veri sızıntısı oluşturmadan yalnızca geçmiş dönem bilgilerine dayalı
    panel özniteliklerini üretir.
    """
    df = df.sort_values(["Country", "Year"]).copy()
    grp = df.groupby("Country")

    df["lag1_growth"] = grp[TARGET_COL].shift(1)
    df["lag2_growth"] = grp[TARGET_COL].shift(2)
    df["lag3_growth"] = grp[TARGET_COL].shift(3)

    lag1_pop = grp["Population"].shift(1)
    df["lag1_log_pop"] = np.log(lag1_pop.clip(lower=1.0))

    lag1_pop_growth = grp["Population Growth"].shift(1)
    df["lag1_signed_log_diff"] = np.sign(lag1_pop_growth) * np.log1p(np.abs(lag1_pop_growth))

    df["time_trend"] = (df["Year"] - 1960).astype(float)

    # Gecikmeli değişkenlerin eksik olduğu ilk yıllar çıkarılır
    model_df = df.dropna(subset=FEATURE_COLS + [TARGET_COL]).copy()
    return model_df


def prepare_train_test_panels(df: pd.DataFrame) -> dict:
    """
    Tüm ön işleme adımlarını yalnızca eğitim seti üzerinde fit ederek
    eğitim ve test panel veri setlerini hazırlar.
    """
    structure_info = inspect_panel_structure(df)
    df_interp, interp_log = interpolate_internal_missing_years(df)
    model_df = build_panel_features(df_interp)

    train_df = model_df[model_df["Year"] <= TRAIN_END_YEAR].copy()
    test_df = model_df[model_df["Year"] >= TEST_START_YEAR].copy()

    # Yalnızca her iki sette de gözlemi bulunan ülkeler tutulur (tutarlı panel kıyaslaması için)
    common_entities = sorted(set(train_df["Country"]).intersection(set(test_df["Country"])))
    train_df = train_df[train_df["Country"].isin(common_entities)].copy()
    test_df = test_df[test_df["Country"].isin(common_entities)].copy()

    # 1. Aykırı Değer Baskılama (Winsorization: %1 - %99 sınırları SADECE train'de hesaplanır)
    clip_bounds = {}
    clipped_counts_train = {}
    clipped_counts_test = {}
    for col in FEATURE_COLS + [TARGET_COL]:
        if col == "time_trend":
            continue
        low = float(train_df[col].quantile(0.01))
        high = float(train_df[col].quantile(0.99))
        clip_bounds[col] = (low, high)
        clipped_counts_train[col] = int(((train_df[col] < low) | (train_df[col] > high)).sum())
        clipped_counts_test[col] = int(((test_df[col] < low) | (test_df[col] > high)).sum())
        train_df[col] = train_df[col].clip(lower=low, upper=high)
        test_df[col] = test_df[col].clip(lower=low, upper=high)

    # 2. Ölçeklendirme (RobustScaler SADECE train'de fit edilir)
    scaler = RobustScaler()
    train_scaled = train_df.copy()
    test_scaled = test_df.copy()
    train_scaled[FEATURE_COLS] = scaler.fit_transform(train_df[FEATURE_COLS])
    test_scaled[FEATURE_COLS] = scaler.transform(test_df[FEATURE_COLS])

    # 3. Birim ve Zaman Etkilerinin Merkezlenmesi (Demeaning - SADECE train referansları ile)
    entity_means_train = train_scaled.groupby("Country")[FEATURE_COLS + [TARGET_COL]].mean()
    time_means_train = train_scaled.groupby("Year")[TARGET_COL].mean()
    grand_mean_train = float(train_scaled[TARGET_COL].mean())

    # Panel Gradient Boosting için eğitim setinden öğrenilen birim baz seviyesi eklenir
    train_scaled["entity_baseline"] = train_scaled["Country"].map(entity_means_train[TARGET_COL])
    test_scaled["entity_baseline"] = test_scaled["Country"].map(entity_means_train[TARGET_COL])

    # Panel index oluşturma (Country, Year)
    train_panel = train_scaled.set_index(["Country", "Year"]).sort_index()
    test_panel = test_scaled.set_index(["Country", "Year"]).sort_index()

    return {
        "structure_info": structure_info,
        "interpolated_records": interp_log,
        "train_panel": train_panel,
        "test_panel": test_panel,
        "train_raw": train_df.set_index(["Country", "Year"]).sort_index(),
        "test_raw": test_df.set_index(["Country", "Year"]).sort_index(),
        "scaler": scaler,
        "clip_bounds": clip_bounds,
        "clipped_counts_train": clipped_counts_train,
        "clipped_counts_test": clipped_counts_test,
        "entity_means_train": entity_means_train,
        "time_means_train": time_means_train,
        "grand_mean_train": grand_mean_train,
        "n_common_entities": len(common_entities),
    }
