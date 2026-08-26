"""
api.py
=======

Güneş enerjisi üretim tahmini projesinin FastAPI arka ucu (backend).

React (Vite) ön yüzünün tükettiği dört şeyi sunar:
    - `/api/metrics`   : Kısa vadeli (nowcasting) XGBoost modelinin test
                         metrikleri.
    - `/api/forecast`  : `results/tomorrow_forecast.csv`'deki gün öncesi
                         tahminin, Recharts'ın doğrudan çizebileceği
                         JSON dizisi.
    - `/api/reports`   : `data/processed_data.csv`'den (2.7M satır) türetilen
                         GÜNLÜK toplam üretim özetinin, `range` parametresine
                         göre (1week/1month/1year) filtrelenmiş/gruplanmış hali.
    - `/static/...`    : `results/` klasöründeki SHAP grafikleri (ör.
                         `shap_summary.png`, `shap_waterfall.png`) statik
                         dosya olarak.

Kullanım:
    python src/api.py
    (veya: uvicorn src.api:app --reload)
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# ----------------------------------------------------------------------------
# Loglama
# ----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("api")

# ----------------------------------------------------------------------------
# Sabitler / Konfigürasyon
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
FORECAST_CSV_PATH = RESULTS_DIR / "tomorrow_forecast.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed_data.csv"
DAILY_SUMMARY_PATH = DATA_DIR / "daily_summary.csv"

# Kısa vadeli (nowcasting) XGBoost modelinin Aşama 2/2.1'deki test seti
# değerlendirme sonuçları (bkz. src/xgboost_predictor.py çıktısı).
# Burada sabit (hardcoded) tutuluyor: her istek için tüm veri
# hattını/eğitim betiğini yeniden çalıştırmak API'yi gereksiz yere
# yavaşlatır ve ağırlaştırır; bu değerler ilgili betik her yeniden
# çalıştırıldığında elle güncellenebilir.
SHORT_TERM_METRICS = {
    "RMSE": 1.85,
    "MAE": 0.55,
    "R2": 0.96,
    "nRMSE": 35.02,
}

# `results/tomorrow_forecast.csv`'deki hava durumu sütunu (processed_data.csv
# ile eğitimde kullanılan adlandırma) -> ön yüze dönen JSON alan adı.
# `/api/forecast`, bu sütunlardan dosyada GERÇEKTEN BULUNANLARI ekler; hepsi
# zorunlu değildir (bkz. get_forecast()).
WEATHER_COLUMN_MAP = {
    "AirTemperature": "temperature",
    "ApparentTemperature": "apparentTemperature",
    "DewPointTemperature": "dewPoint",
    "RelativeHumidity": "humidity",
    "WindSpeed": "windSpeed",
    "WindDirection": "windDirection",
}

HOST = "0.0.0.0"
PORT = 8000

# `/api/reports` için bellekte tutulan günlük özet (startup'ta bir kez
# doldurulur; bkz. build_daily_summary() ve lifespan()).
DAILY_SUMMARY_DF: pd.DataFrame | None = None


# ----------------------------------------------------------------------------
# Günlük Özet: processed_data.csv (2.7M satır) -> data/daily_summary.csv
# ----------------------------------------------------------------------------
def build_daily_summary(force_rebuild: bool = False) -> pd.DataFrame:
    """`data/processed_data.csv`'den (sadece Timestamp + SolarGeneration
    sütunları) GÜNLÜK toplam üretim özetini çıkarır.

    2.7M satırlık ham dosyayı her istekte (hatta her sunucu başlangıcında)
    yeniden okumamak için: sonuç `data/daily_summary.csv` olarak diske
    kaydedilir ve bir dahaki açılışta doğrudan oradan okunur; ayrıca
    sunucu çalıştığı sürece `DAILY_SUMMARY_DF` içinde bellekte tutulur.
    """
    if DAILY_SUMMARY_PATH.exists() and not force_rebuild:
        logger.info("Günlük özet cache'ten okunuyor: %s", DAILY_SUMMARY_PATH)
        return pd.read_csv(DAILY_SUMMARY_PATH, parse_dates=["date"])

    if not PROCESSED_DATA_PATH.exists():
        logger.warning(
            "%s bulunamadı; /api/reports boş dönecek. Önce "
            "'python src/data_pipeline.py' komutunu çalıştırın.",
            PROCESSED_DATA_PATH.name,
        )
        return pd.DataFrame(columns=["date", "energy_kwh"])

    logger.info(
        "Günlük özet %s dosyasından hesaplanıyor (ilk açılışta bir kez)...",
        PROCESSED_DATA_PATH.name,
    )
    raw = pd.read_csv(
        PROCESSED_DATA_PATH,
        usecols=["Timestamp", "SolarGeneration"],
        parse_dates=["Timestamp"],
    )
    raw["date"] = raw["Timestamp"].dt.floor("D")

    # Her satır 15 dakikalık bir periyodu temsil eder: enerji (kWh) =
    # güç (kW) x 0.25 saat. Tüm sahalar (CampusKey/SiteKey) tek bir günlük
    # toplamda birleştirilir -> günlük TOPLAM portföy üretimi.
    daily = (
        raw.groupby("date")["SolarGeneration"]
        .sum()
        .mul(0.25)
        .rename("energy_kwh")
        .reset_index()
        .sort_values("date")
        .reset_index(drop=True)
    )

    DAILY_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(DAILY_SUMMARY_PATH, index=False)
    logger.info("Günlük özet kaydedildi: %s (%d gün)", DAILY_SUMMARY_PATH, len(daily))

    return daily


@asynccontextmanager
async def lifespan(app: FastAPI):
    global DAILY_SUMMARY_DF
    DAILY_SUMMARY_DF = build_daily_summary()
    yield


# ----------------------------------------------------------------------------
# 1) Kurulum: FastAPI Uygulaması ve CORS
# ----------------------------------------------------------------------------
app = FastAPI(
    title="Solar Forecasting API",
    description="Güneş enerjisi üretim tahmini MVP'si için arka uç servisi.",
    version="1.0.0",
    lifespan=lifespan,
)

# React (Vite) yerel geliştirme sunucusu farklı bir portta (ör. 5173)
# çalıştığından, tarayıcı bunu farklı bir "origin" olarak görür ve CORS
# politikası devreye girer. MVP/geliştirme aşamasında tüm kökenlere
# ("*") izin veriliyor; üretime alınırken belirli origin(ler)e
# daraltılması önerilir.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,  # allow_origins=["*"] ile birlikte credentials
    allow_methods=["*"],       # tarayıcı güvenlik kısıtı gereği kapalı tutuldu.
    allow_headers=["*"],
)

# ----------------------------------------------------------------------------
# 3) Statik Dosyalar (XAI Görselleri)
# ----------------------------------------------------------------------------
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=RESULTS_DIR), name="static")


# ----------------------------------------------------------------------------
# 2) Rotalar (Endpoints)
# ----------------------------------------------------------------------------
@app.get("/api/metrics")
def get_metrics() -> dict:
    """Kısa vadeli (nowcasting) XGBoost modelinin test seti metriklerini
    JSON olarak döner."""
    return SHORT_TERM_METRICS


@app.get("/api/forecast")
def get_forecast() -> list[dict]:
    """`results/tomorrow_forecast.csv`'yi okuyup, 'timestamp' ve 'power'
    alanlarının yanında dosyada BULUNAN hava durumu sütunlarını da (bkz.
    WEATHER_COLUMN_MAP) içeren bir JSON dizisi (Recharts uyumlu) döner.
    `predict_tomorrow.py`'nin ürettiği hava durumu sütunları Open-Meteo'dan
    gelir (bkz. o dosyadaki OPEN_METEO_TO_TRAINING_COL eşlemesi).

    Örnek: [{"timestamp": "2026-08-25T11:00:00", "power": 8.67,
              "temperature": 24.1, "humidity": 61.0, "windSpeed": 12.3, ...}]
    """
    if not FORECAST_CSV_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"{FORECAST_CSV_PATH.name} bulunamadı. Önce "
                "'python src/predict_tomorrow.py' komutunu çalıştırın."
            ),
        )

    df = pd.read_csv(FORECAST_CSV_PATH, parse_dates=["Timestamp"])

    # Dosyada gerçekten bulunan hava durumu sütunları (hepsi olmayabilir,
    # bu yüzden dinamik olarak tespit ediliyor) JSON'a dahil edilir.
    present_weather_cols = [c for c in WEATHER_COLUMN_MAP if c in df.columns]

    forecast = []
    for row in df.itertuples(index=False):
        entry = {
            "timestamp": row.Timestamp.isoformat(),
            "power": round(float(row.Power), 4),
        }
        for col in present_weather_cols:
            value = getattr(row, col)
            entry[WEATHER_COLUMN_MAP[col]] = None if pd.isna(value) else round(float(value), 2)
        forecast.append(entry)

    return forecast


@app.get("/api/reports")
def get_reports(
    time_range: Literal["1week", "1month", "1year"] = Query("1week", alias="range"),
) -> dict:
    """`data/processed_data.csv`'den türetilen günlük özeti, `range`
    parametresine göre filtreleyip/gruplayıp döner.

    Veri setindeki EN BÜYÜK (en son) tarih "Bugün" (current_date) kabul
    edilir ve oradan geriye doğru gidilir:
        - 1week  : son 7 gün, günlük bazda.
        - 1month : son 30 gün, günlük bazda.
        - 1year  : son 365 gün, AYLIK bazda gruplanmış.
    """
    if DAILY_SUMMARY_DF is None or DAILY_SUMMARY_DF.empty:
        raise HTTPException(
            status_code=503,
            detail=(
                "Günlük özet verisi henüz hazır değil. Önce "
                "'python src/data_pipeline.py' komutunu çalıştırıp API'yi "
                "yeniden başlatın."
            ),
        )

    current_date = DAILY_SUMMARY_DF["date"].max()

    if time_range in ("1week", "1month"):
        days_back = 6 if time_range == "1week" else 29
        start = current_date - pd.Timedelta(days=days_back)
        subset = DAILY_SUMMARY_DF[DAILY_SUMMARY_DF["date"] >= start]
        data = [
            {"period": row.date.strftime("%Y-%m-%d"), "energy_kwh": round(float(row.energy_kwh), 2)}
            for row in subset.itertuples(index=False)
        ]
    else:  # "1year" -> aylık bazda grupla
        start = current_date - pd.Timedelta(days=364)
        subset = DAILY_SUMMARY_DF[DAILY_SUMMARY_DF["date"] >= start].copy()
        subset["month"] = subset["date"].dt.to_period("M")
        monthly = subset.groupby("month")["energy_kwh"].sum().reset_index()
        data = [
            {"period": str(row.month), "energy_kwh": round(float(row.energy_kwh), 2)}
            for row in monthly.itertuples(index=False)
        ]

    return {
        "range": time_range,
        "current_date": current_date.strftime("%Y-%m-%d"),
        "data": data,
    }


# ----------------------------------------------------------------------------
# 4) Çalıştırma
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    print("FastAPI servisi hazır. 'python src/api.py' komutu ile başlatabilirsiniz.")
    uvicorn.run(app, host=HOST, port=PORT)
