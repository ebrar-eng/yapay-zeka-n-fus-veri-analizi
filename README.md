## Ülke Nüfus Artış Hızı Modellemesi

Bu proje, Kaggle üzerinden temin edilen Dünya Bankası kaynaklı ülke nüfus veri seti (`countries_population.csv`) kullanılarak **Panel Veri Analizi** modülü kapsamında hazırlanmıştır.

## Proje Klasör Yapısı

```text
yapay_zeka_nüfus_veri_projesi/
├── data/
│   └── countries_population.csv   # Ham veri seti
├── src/
│   ├── __init__.py
│   ├── config.py                  # Sabit ayarlar (random_state=42) ve yollar
│   ├── preprocessing.py           # Dengesiz panel kontrolü, interpolasyon, ölçekleme, demeaning
│   ├── models.py                  # Sabit Etkiler (FE), Rassal Etkiler (RE), Hausman Testi, Panel GBR
│   └── explainability.py          # SHAP, Permutation Importance ve hata analizi grafikleri
├── outputs/
│   ├── figures/                   # Oluşturulan grafikler (PNG)
│   └── results.json               # Model metrikleri ve test sonuçları
├── main.py                        # Tüm süreci uçtan uca çalıştıran ana dosya
└── requirements.txt               # Gerekli Python kütüphaneleri
```

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
python main.py
```

Tüm rastgelelik barındıran adımlarda tekrarlanabilirlik için `random_state = 42` sabitlenmiştir. Veri sızıntısını önlemek adına aykırı değer baskılama, `RobustScaler` ölçeklendirme ve birim etkilerinin merkezlenmesi yalnızca eğitim seti (1964–2008) üzerinde öğrenilip test setine (2009–2018) uygulanmıştır.
#
