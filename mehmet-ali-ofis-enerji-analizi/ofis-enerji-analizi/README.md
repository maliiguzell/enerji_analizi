# Akıllı Ofis Enerji Planlama ve Tüketim Tahmin Sistemi

**Teslim eden:** Mehmet Ali Güzel

Bu çalışma geçmiş cihaz tüketimi ve çevresel ölçümlerle ertesi günün Appliances enerjisini tahmin eder. Haftalık naive, ElasticNet ve HistGradientBoosting karşılaştırılır; sistem otomatik karar vermez.

**Ana teslim raporu:** [RAPOR.md](RAPOR.md)

## Dosyalar

- `analiz.py`: ham veriden sonuçlara tek çalıştırılabilir analiz
- `data/raw/energydata_complete.csv`: UCI orijinal veri seti
- `data/processed/`: günlük tablo ve model matrisi
- `tables/`: kalite, deney, final test ve yorum tabloları
- `figures/`: raporda kullanılan grafikler
- `requirements.txt`: ortam bağımlılıkları

## Çalıştırma

Python 3.12 ile proje klasöründe:

```bash
python -m venv .venv
```

Windows PowerShell: `.venv\Scripts\Activate.ps1`  
Linux/macOS: `source .venv/bin/activate`

```bash
pip install -r requirements.txt
python analiz.py
```

Ham veri paket içinde bulunur; gerekirse [resmî ZIP'i](https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip) indirip CSV'yi `data/raw/` içine koyun.

Candanedo, L. (2017). Appliances Energy Prediction [Dataset]. UCI Machine Learning Repository. DOI: [10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G). Veri lisansı: CC BY 4.0. İndirme: 20.12.2026.
