"""
train_day_ahead.py
====================

Gün Öncesi (Day-Ahead) Tahmin — Model Eğitimi.

`src/xgboost_predictor.py`'daki "nowcasting" modeli, bir önceki 15 dakika/
1 saat/24 saatlik gerçek üretim değerlerine (lag_*, rolling_*) dayanıyor.
Ancak gün öncesi tahmininde, tahmin anında (t) sahanın yakın geçmişteki
gerçek üretimi ELİMİZDE OLMAZ — sadece bir hava durumu tahmin servisinden
gelecek zaman dilimleri için hava durumu tahmini bulunur. Bu yüzden bu
modül:
    - 'lag_' ve 'rolling_' ile başlayan TÜM özellikleri (gerçek üretime
      dayalı) eğitim setinden çıkarır (aslında bu modül onları hiç
      ÜRETMEZ — bkz. aşağıdaki not).
    - Sadece döngüsel (sin/cos) zaman özellikleri, hava durumu özellikleri
      VE aşağıdaki iki yeni, sızıntısız özellik grubuyla ayrı bir
      XGBRegressor eğitir:
        1) Clear Sky GHI (pvlib, Ineichen modeli) — sahanın koordinatlarına
           göre o anın teorik (bulutsuz) güneş ışınımı. Modelin "bugün
           mevsimsel/astronomik olarak ne kadar güneş alınabilir" bilgisini
           doğrudan öğrenmesini sağlar.
        2) Hava durumu rolling-mean (3h/6h) ve saatlik trend özellikleri —
           SADECE hava durumu sütunları üzerinden (Power/lag KULLANILMAZ),
           meteorolojik ivmeyi (ör. hızla soğuyan/bulutlanan bir gökyüzü)
           yakalamak için.
    - Aynı kronolojik %80/%20 Train/Test kesim mantığını kullanır.
    - Modeli `data/day_ahead_model.json` olarak kaydeder.

Not: `add_lag_and_rolling_features()` bilinçli olarak ÇAĞRILMIYOR (sadece
üretilip sonra atılmıyor). Böylece her sahanın ilk 24 saatlik verisi de
(nowcasting modelinde lag_24h nedeniyle dropna ile silinen satırlar)
eğitim setinde kalır — gün öncesi modeli için bu veri kaybına hiç gerek
yoktur.

Sızıntı (leakage) yok çünkü:
    - Clear Sky GHI, sadece zaman damgası + coğrafi konumdan hesaplanan
      DETERMİNİSTİK bir astronomi değeridir; hiçbir üretim verisi içermez.
    - Hava durumu rolling/trend özellikleri SADECE hava durumu sütunlarından
      (ApparentTemperature, AirTemperature, ...) türetilir; pencereler
      geriye dönük (trailing) hesaplanır ve gün öncesi tahmininde TÜM 48
      saatlik hava durumu ufku zaten önceden bilindiğinden (bkz.
      predict_tomorrow.py), bu bir "gelecek bilgisi sızıntısı" değildir —
      nowcasting modelindeki Power lag'lerinin aksine, burada toplanan
      değer hedef değişken (Power) DEĞİL, dışsal bir girdi (hava durumu).

Kullanım:
    python src/train_day_ahead.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib
from xgboost import XGBRegressor

from xgboost_predictor import (
    DATA_DIR,
    GROUP_COLS,
    INPUT_PATH,
    TARGET_COL,
    WEATHER_COLS,
    add_time_features,
    chronological_split,
    compute_metrics,
    load_data,
)

# ----------------------------------------------------------------------------
# Loglama
# ----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_day_ahead")

# ----------------------------------------------------------------------------
# Sabitler / Konfigürasyon
# ----------------------------------------------------------------------------
MODEL_PATH = DATA_DIR / "day_ahead_model.json"
FEATURES_PATH = DATA_DIR / "day_ahead_features.json"
SOLAR_SITE_DETAILS_PATH = DATA_DIR / "Solar_Site_Details.csv"

# add_time_features() tarafından üretilen sütun adlarıyla BİREBİR aynı
# olmalı (bkz. xgboost_predictor.add_time_features).
TIME_FEATURE_COLS = [
    "hour_sin", "hour_cos",
    "day_sin", "day_cos",
    "month_sin", "month_cos",
    "dayofweek_sin", "dayofweek_cos",
]

EXCLUDED_PREFIXES = ("lag_", "rolling_")

# Tüm sahaların bulunduğu Victoria/Avustralya bölgesi için ortak saat dilimi
# (Open-Meteo'nun predict_tomorrow.py'de "auto" ile çözdüğü değerle aynı).
TIMEZONE = "Australia/Melbourne"

# Solar_Site_Details.csv'de koordinatı eksik olan (veya dosyanın kendisi
# bulunamayan) bir kampüs için kullanılan varsayılan konum: CampusKey=1
# (Melbourne) — predict_tomorrow.py'nin hava durumu tahmini çektiği,
# projedeki fiili "merkez" kampüs ile aynı.
DEFAULT_LATITUDE = -37.718287
DEFAULT_LONGITUDE = 145.050975

# "Son 3 ve 6 saatlik hava durumu rolling mean" (15 dakikalık adım varsayımıyla).
WEATHER_ROLLING_WINDOWS = {
    "rolling_mean_3h": 12,
    "rolling_mean_6h": 24,
}
# "Bir önceki saate göre hava değişimi" (1 saat = 4 x 15 dakika).
WEATHER_TREND_STEPS = 4


# ----------------------------------------------------------------------------
# 1) Clear Sky GHI (pvlib)
# ----------------------------------------------------------------------------
def compute_clear_sky_ghi(
    timestamps: pd.Series, latitude: float, longitude: float, tz: str = TIMEZONE
) -> pd.Series:
    """Verilen zaman damgaları için pvlib (Ineichen modeli) ile teorik
    "Clear Sky GHI" (açık gökyüzü küresel yatay ışınım, W/m²) hesaplar.

    Zaman damgaları tz'siz (naive, yerel saat) olduğundan güneş konumunun
    doğru hesaplanabilmesi için `tz` ile lokalize edilir; yaz saati (DST)
    geçişlerindeki belirsiz/var olmayan saatler NaT'e çevrilip komşu
    değerle doldurulur (bu birkaç satırlık, zararsız bir kenar durumudur).
    """
    idx = pd.DatetimeIndex(pd.to_datetime(timestamps))
    idx_local = idx.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")

    location = pvlib.location.Location(latitude, longitude, tz=tz)
    clearsky = location.get_clearsky(idx_local, model="ineichen")

    ghi = pd.Series(clearsky["ghi"].to_numpy(), index=idx)
    return ghi.ffill().bfill()


def add_clear_sky_feature(
    df: pd.DataFrame, site_details_path: Path = SOLAR_SITE_DETAILS_PATH
) -> pd.DataFrame:
    """Her sahanın (CampusKey bazında) gerçek koordinatlarına göre pvlib ile
    teorik "Clear Sky GHI" değerini hesaplayıp `clear_sky_ghi` sütunu olarak
    ekler.

    Performans için hesaplama SATIR BAŞINA değil, her kampüsün BENZERSİZ
    zaman damgaları için bir kez yapılıp geri eşlenir (2.7M satır yerine
    ~5 kampüs x benzersiz zaman damgası kadar pvlib çağrısı).
    """
    logger.info("Clear Sky GHI (pvlib, Ineichen modeli) hesaplanıyor...")

    if site_details_path.exists():
        site_coords = (
            pd.read_csv(site_details_path)[["CampusKey", "lat", "Lon"]]
            .dropna()
            .drop_duplicates("CampusKey")
            .set_index("CampusKey")
        )
    else:
        logger.warning(
            "%s bulunamadı; tüm sahalar için varsayılan konum (Melbourne, "
            "lat=%.4f, lon=%.4f) kullanılacak.",
            site_details_path.name,
            DEFAULT_LATITUDE,
            DEFAULT_LONGITUDE,
        )
        site_coords = pd.DataFrame(columns=["lat", "Lon"])

    df["clear_sky_ghi"] = np.nan

    for campus in df["CampusKey"].unique():
        if campus in site_coords.index:
            lat = float(site_coords.loc[campus, "lat"])
            lon = float(site_coords.loc[campus, "Lon"])
        else:
            # Koordinatı eksik/dosyada bulunamayan kampüs -> varsayılan konum.
            lat, lon = DEFAULT_LATITUDE, DEFAULT_LONGITUDE

        mask = df["CampusKey"] == campus
        unique_ts = pd.Series(df.loc[mask, "Timestamp"].unique()).sort_values()
        ghi = compute_clear_sky_ghi(unique_ts, lat, lon)
        ghi_by_ts = pd.Series(ghi.to_numpy(), index=unique_ts.to_numpy())
        df.loc[mask, "clear_sky_ghi"] = df.loc[mask, "Timestamp"].map(ghi_by_ts)

    df["clear_sky_ghi"] = df["clear_sky_ghi"].fillna(0.0)
    logger.info(
        "Clear Sky GHI eklendi (maks=%.1f W/m², ortalama=%.1f W/m²).",
        df["clear_sky_ghi"].max(),
        df["clear_sky_ghi"].mean(),
    )
    return df


# ----------------------------------------------------------------------------
# 2) Hava Durumu Trendleri (Weather Rolling Features)
# ----------------------------------------------------------------------------
def add_weather_trend_features(
    df: pd.DataFrame, group_cols: list[str] | None = None
) -> pd.DataFrame:
    """SADECE hava durumu değişkenleri (WEATHER_COLS) üzerinden hareketli
    ortalama (3h/6h) ve saatlik trend (cari - 1 saat önceki değer)
    özellikleri üretir. Geçmiş ÜRETİM verisi (Power/lag_*) KESİNLİKLE
    kullanılmaz.

    `group_cols` verilirse (ör. eğitimde ["CampusKey", "SiteKey"]) her saha
    kendi zaman serisinde ayrı ayrı hesaplanır; `None` ise (predict_tomorrow.py
    kullanımı — tek bir genel lokasyonun sürekli 48 saatlik serisi) tüm
    df tek bir seri olarak işlenir.
    """
    logger.info("Hava durumu rolling-mean ve trend özellikleri oluşturuluyor...")

    grouped = df.groupby(group_cols, sort=False) if group_cols else None

    for col in WEATHER_COLS:
        series_gb = grouped[col] if grouped is not None else df[col]

        for suffix, window in WEATHER_ROLLING_WINDOWS.items():
            rolled = series_gb.rolling(window, min_periods=1).mean()
            if grouped is not None:
                rolled = rolled.reset_index(level=group_cols, drop=True)
            df[f"{col}_{suffix}"] = rolled

        # Serinin ilk WEATHER_TREND_STEPS satırında (her grup için) henüz
        # 1 saat önceki değer yok -> "değişim yok" (0.0) kabul edilir.
        trend = series_gb.diff(WEATHER_TREND_STEPS)
        df[f"{col}_trend_1h"] = trend.fillna(0.0)

    return df


# ----------------------------------------------------------------------------
# Özellik Seçimi
# ----------------------------------------------------------------------------
def get_day_ahead_feature_columns(df: pd.DataFrame) -> list[str]:
    """Zaman döngüsü + hava durumu + Clear Sky GHI + hava durumu
    rolling-mean/trend özelliklerini döndürür.

    NOT: 'rolling_' önekiyle başlayan hava durumu rolling-mean sütunları
    (ör. 'AirTemperature_rolling_mean_3h') EXCLUDED_PREFIXES filtresinden
    KASITLI OLARAK etkilenmez — filtre yalnızca TAM OLARAK 'rolling_' ile
    BAŞLAYAN sütun adlarını hedefler (nowcasting modelindeki 'rolling_mean_1h'
    gibi Power-bazlı sütunlar); hava durumu sütunları '<DeğişkenAdı>_rolling_...'
    şeklinde, yani 'rolling_' ile başlamıyor, bu yüzden sızıntı riski yok ve
    filtreden etkilenmeden güvenle kullanılabiliyor.

    'lag_' önekli sütunlar (Power lag'leri) bu modülde hiç üretilmez; yine
    de olası bir yanlışlıkla sızmalarına karşı savunma amaçlı burada da
    açıkça filtreleniyor. Saha kimliği (CampusKey/SiteKey) da BİLİNÇLİ
    OLARAK dışarıda bırakılıyor: gün öncesi tahmininde elimizde yalnızca
    genel bir hava durumu tahmini (ör. Melbourne için) olacak, belirli bir
    sahaya özgü bir kimlik bilgisi olmayacak.
    """
    weather_rolling_cols = [
        f"{col}_{suffix}" for col in WEATHER_COLS for suffix in WEATHER_ROLLING_WINDOWS
    ]
    weather_trend_cols = [f"{col}_trend_1h" for col in WEATHER_COLS]

    candidate_cols = (
        TIME_FEATURE_COLS
        + WEATHER_COLS
        + ["clear_sky_ghi"]
        + weather_rolling_cols
        + weather_trend_cols
    )
    feature_cols = [c for c in candidate_cols if not c.startswith(EXCLUDED_PREFIXES)]

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Beklenen özellik sütunları veri setinde yok: {missing}")

    return feature_cols


# ----------------------------------------------------------------------------
# Model Eğitimi (Regularize Edilmiş)
# ----------------------------------------------------------------------------
def train_day_ahead_model(X_train: pd.DataFrame, y_train: pd.Series) -> XGBRegressor:
    """Nowcasting modelinin (xgboost_predictor.train_model) hiperparametreleriyle
    BİLİNÇLİ OLARAK AYNI DEĞİL — o fonksiyon kasıtlı olarak değiştirilmedi
    (nowcasting modelinin R²=0.96'lık performansını riske atmamak için).

    Bu modelin özellik sayısı (33), nowcasting modelinden çok daha fazladır;
    aynı sabit hiperparametrelerle (max_depth=6, regularizasyon yok) hafif
    ezberlemeye yol açtığı ampirik olarak gözlemlendi (train R²=0.335 vs
    test R²=0.248). Bunu azaltmak için: model karmaşıklığı düşürülür
    (max_depth 6 -> 4) ve L1/L2 regularizasyonu eklenir (reg_alpha,
    reg_lambda) — ağaçların gürültülü/redundan özelliklere (ör. birbiriyle
    yüksek korelasyonlu 3h/6h rolling-mean çiftleri) aşırı uymasını
    zorlaştırır.
    """
    logger.info(
        "XGBRegressor (day-ahead, regularize edilmiş) eğitiliyor (%d satır, %d özellik)...",
        *X_train.shape,
    )
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=3.0,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


# ----------------------------------------------------------------------------
# Ana Akış
# ----------------------------------------------------------------------------
def run(input_path: Path = INPUT_PATH, model_path: Path = MODEL_PATH) -> XGBRegressor:
    df = load_data(input_path)
    df = add_time_features(df)
    df = add_clear_sky_feature(df)
    df = add_weather_trend_features(df, group_cols=GROUP_COLS)
    # DİKKAT: add_lag_and_rolling_features() (Power lag/rolling'leri) burada
    # bilinçli olarak çağrılmıyor (bkz. modül docstring'i).

    train_df, test_df = chronological_split(df)

    feature_cols = get_day_ahead_feature_columns(df)
    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

    model = train_day_ahead_model(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)

    print("\n" + "=" * 60)
    print("Day-Ahead Model — Test Seti Sonuçları")
    print("=" * 60)
    print(f"RMSE : {metrics['RMSE']:.4f}")
    print(f"MAE  : {metrics['MAE']:.4f}")
    print(f"R2   : {metrics['R2']:.4f}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(model_path)
    logger.info("Day-ahead model kaydedildi: %s", model_path)

    # predict_tomorrow.py'nin aynı özellik listesini/sırasını (ve hedef
    # sütun adını) birebir yeniden kurabilmesi için ayrıca kaydediliyor.
    with open(FEATURES_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"feature_columns": feature_cols, "target": TARGET_COL},
            f,
            indent=2,
            ensure_ascii=False,
        )
    logger.info("Özellik listesi kaydedildi: %s", FEATURES_PATH)

    return model


if __name__ == "__main__":
    run()
