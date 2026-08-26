"""
predict_tomorrow.py
=====================

Gün Öncesi (Day-Ahead) Tahmin — Gerçek Zamanlı Çıkarım (Inference).

Open-Meteo API'sinden Melbourne için önümüzdeki 2 günün saatlik hava
durumu tahminini çeker, `src/train_day_ahead.py` ile eğitilmiş
`data/day_ahead_model.json` modelinin beklediği özellik matrisini
(döngüsel zaman özellikleri + hava durumu + Clear Sky GHI + hava durumu
rolling-mean/trend özellikleri) yeniden kurar ve 15 dakikalık periyotlarla
'Power' tahmini üretir.

Not (bkz. proje geçmişi): Open-Meteo'nun sunduğu ham değişkenler
(temperature_2m, apparent_temperature, dew_point_2m, relative_humidity_2m,
wind_speed_10m, wind_direction_10m), day-ahead modelinin eğitildiği
`processed_data.csv` hava durumu sütunlarıyla (ApparentTemperature,
AirTemperature, DewPointTemperature, RelativeHumidity, WindSpeed,
WindDirection) BİREBİR eşleşecek şekilde seçildi ve yeniden adlandırıldı;
aksi halde model, hiç görmediği özelliklerle (cloudcover, direct_radiation
gibi) veya eksik özelliklerle karşı karşıya kalırdı.

Model artık (bkz. train_day_ahead.py) Clear Sky GHI (pvlib) ve hava durumu
rolling-mean/trend özellikleriyle de eğitildiğinden, bu modül tahmin
üretmeden önce AYNI özellik mühendisliğini (aynı fonksiyonları import
ederek) bu 48 saatlik hava durumu serisi üzerinde de uyguluyor.

Kullanım:
    python src/predict_tomorrow.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import requests
from xgboost import XGBRegressor

from data_pipeline import NIGHT_HOURS
from train_day_ahead import add_weather_trend_features, compute_clear_sky_ghi
from xgboost_predictor import BASE_DIR, DATA_DIR, WEATHER_COLS, add_time_features

# ----------------------------------------------------------------------------
# Loglama
# ----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("predict_tomorrow")

# ----------------------------------------------------------------------------
# Sabitler / Konfigürasyon
# ----------------------------------------------------------------------------
RESULTS_DIR = BASE_DIR / "results"
OUTPUT_PATH = RESULTS_DIR / "tomorrow_forecast.csv"

MODEL_PATH = DATA_DIR / "day_ahead_model.json"
FEATURES_PATH = DATA_DIR / "day_ahead_features.json"

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
LATITUDE = -37.72
LONGITUDE = 145.05
FORECAST_DAYS = 2

# Open-Meteo değişken adı -> eğitimde kullanılan sütun adı. WEATHER_COLS
# (xgboost_predictor) ile BİREBİR aynı hedef sütunlara eşleniyor.
OPEN_METEO_TO_TRAINING_COL = {
    "temperature_2m": "AirTemperature",
    "apparent_temperature": "ApparentTemperature",
    "dew_point_2m": "DewPointTemperature",
    "relative_humidity_2m": "RelativeHumidity",
    "wind_speed_10m": "WindSpeed",
    "wind_direction_10m": "WindDirection",
}

FREQ = "15min"
TARGET_COL = "Power"


# ----------------------------------------------------------------------------
# 1) Open-Meteo'dan Hava Durumu Tahmini Çekme
# ----------------------------------------------------------------------------
def fetch_weather_forecast(
    latitude: float = LATITUDE,
    longitude: float = LONGITUDE,
    forecast_days: int = FORECAST_DAYS,
) -> pd.DataFrame:
    """Open-Meteo'dan saatlik hava durumu tahminini çeker ve eğitimdeki
    sütun adlarıyla birebir eşleşen bir DataFrame olarak döndürür."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(OPEN_METEO_TO_TRAINING_COL.keys()),
        "forecast_days": forecast_days,
        # "auto": koordinatlara göre yerel saat dilimi (Melbourne) seçilir;
        # bu sayede zaman damgaları, eğitim verisiyle aynı (tz'siz, yerel
        # saat) biçimde gelir.
        "timezone": "auto",
    }
    logger.info(
        "Open-Meteo'dan hava durumu tahmini çekiliyor (lat=%s, lon=%s, %d gün)...",
        latitude,
        longitude,
        forecast_days,
    )
    try:
        response = requests.get(OPEN_METEO_URL, params=params, timeout=20)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Open-Meteo API isteği başarısız oldu: {exc}") from exc

    payload = response.json()
    hourly = payload["hourly"]

    df = pd.DataFrame({"Timestamp": pd.to_datetime(hourly["time"])})
    for om_name, train_name in OPEN_METEO_TO_TRAINING_COL.items():
        df[train_name] = hourly[om_name]

    logger.info(
        "Hava durumu tahmini alındı: %d saatlik satır (%s -> %s), saat dilimi=%s",
        len(df),
        df["Timestamp"].min(),
        df["Timestamp"].max(),
        payload.get("timezone"),
    )
    return df


# ----------------------------------------------------------------------------
# 2) Saatlik -> 15 Dakikalık Genişletme
# ----------------------------------------------------------------------------
def resample_to_15min(df: pd.DataFrame, freq: str = FREQ) -> pd.DataFrame:
    """Saatlik hava durumu verisini 15 dakikalık periyotlara genişletir;
    ara noktalar zamana bağlı enterpolasyon ile doldurulur (Aşama 1'deki
    veri ön işleme mantığıyla tutarlı olması için ffill değil, `time`
    enterpolasyonu tercih edildi — sıcaklık/nem gibi değişkenler saatler
    arasında kademeli/doğrusal değişir)."""
    df = df.set_index("Timestamp").sort_index()
    full_index = pd.date_range(df.index.min(), df.index.max(), freq=freq)
    df = df.reindex(full_index)
    df.index.name = "Timestamp"

    df[WEATHER_COLS] = df[WEATHER_COLS].interpolate(method="time", limit_direction="both")

    df = df.reset_index()
    logger.info("15 dakikalık periyotlara genişletildi: %d satır.", len(df))
    return df


# ----------------------------------------------------------------------------
# 3) Model Yükleme ve Tahmin
# ----------------------------------------------------------------------------
def load_day_ahead_model(
    model_path: Path = MODEL_PATH, features_path: Path = FEATURES_PATH
) -> tuple[XGBRegressor, list[str]]:
    logger.info("Day-ahead model yükleniyor: %s", model_path)
    model = XGBRegressor()
    model.load_model(str(model_path))

    with open(features_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    return model, cfg["feature_columns"]


def predict_power(
    df: pd.DataFrame, model: XGBRegressor, feature_cols: list[str]
) -> pd.DataFrame:
    """Döngüsel zaman özelliklerini üretir, modelin beklediği özellik
    matrisini (sütun adı ve sırası eğitimle birebir aynı) kurar ve
    'Power' tahminini hesaplar. Gece saatlerindeki tahminler, fiziksel
    gerçeğe uygun olarak doğrudan 0'a eşitlenir."""
    df = add_time_features(df)

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Modelin beklediği şu sütunlar üretilemedi: {missing}")

    X_future = df[feature_cols]
    df[TARGET_COL] = model.predict(X_future)

    is_night = df["Timestamp"].dt.hour.isin(NIGHT_HOURS)
    df.loc[is_night, TARGET_COL] = 0.0
    # Gündüz de olsa üretim asla negatif olamaz (model gürültüsüne karşı).
    df[TARGET_COL] = df[TARGET_COL].clip(lower=0)

    return df


# ----------------------------------------------------------------------------
# Ana Akış
# ----------------------------------------------------------------------------
def run(output_path: Path = OUTPUT_PATH) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    weather_df = fetch_weather_forecast()
    weather_df = resample_to_15min(weather_df)

    # train_day_ahead.py ile BİREBİR aynı özellik mühendisliği: Clear Sky
    # GHI (bu şehrin kendi koordinatlarıyla) + hava durumu rolling-mean/trend.
    # group_cols=None: burada tek bir genel lokasyonun sürekli 48 saatlik
    # serisi var, saha bazlı gruplamaya gerek yok.
    weather_df["clear_sky_ghi"] = compute_clear_sky_ghi(
        weather_df["Timestamp"], LATITUDE, LONGITUDE
    ).to_numpy()
    weather_df = add_weather_trend_features(weather_df, group_cols=None)

    model, feature_cols = load_day_ahead_model()
    forecast_df = predict_power(weather_df, model, feature_cols)

    output_cols = ["Timestamp"] + WEATHER_COLS + ["clear_sky_ghi"] + [TARGET_COL]
    result = forecast_df[output_cols]

    print("\n" + "=" * 100)
    print("Yarınki (Gün Öncesi) Üretim Tahmini — İlk 10 Satır")
    print("=" * 100)
    print(result.head(10).to_string(index=False))

    result.to_csv(output_path, index=False)
    logger.info("Tahmin sonuçları kaydedildi: %s (%d satır)", output_path, len(result))

    return result


if __name__ == "__main__":
    run()
