"""
Proje genelinde kullanılan sabit ayarlar ve dosya yolları.
Tekrarlanabilirlik için random_state sabitlenmiştir.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "countries_population.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

RANDOM_STATE = 42

# Zamansal eğitim/test ayrımı (veri sızıntısını önlemek için)
TRAIN_END_YEAR = 2008
TEST_START_YEAR = 2009

# Modelde kullanılacak hedef ve bağımsız değişkenler
TARGET_COL = "Growth Rate (%)"
FEATURE_COLS = [
    "lag1_growth",
    "lag2_growth",
    "lag3_growth",
    "lag1_log_pop",
    "lag1_signed_log_diff",
    "time_trend",
]

GBR_FEATURE_COLS = FEATURE_COLS + ["entity_baseline"]

FEATURE_LABELS_TR = {
    "lag1_growth": "1 Yıl Gecikmeli Artış Hızı (t-1)",
    "lag2_growth": "2 Yıl Gecikmeli Artış Hızı (t-2)",
    "lag3_growth": "3 Yıl Gecikmeli Artış Hızı (t-3)",
    "lag1_log_pop": "1 Yıl Gecikmeli Log Nüfus (t-1)",
    "lag1_signed_log_diff": "1 Yıl Gecikmeli Log Nüfus Değişimi",
    "time_trend": "Zaman Eğilimi (Yıl - 1960)",
    "entity_baseline": "Birim Etkisi (Ülke Baz Seviyesi)",
}
