"""
data_pipeline.py
=================

15 dakikalık periyotlarla güneş enerjisi üretim tahmini yapan XGBoost/SHAP
MVP'si için veri ön işleme hattı (data pipeline).

Bu modül şunları yapar:
    1) Solar üretim ve hava durumu verilerini okur, birleştirir.
    2) Zaman damgalarını tam 15 dakikalık aralıklara hizalar (eksikleri ekler).
    3) Eksik değerleri zamana bağlı enterpolasyon ile doldurur.
    4) Gece saatlerindeki negatif/NaN üretim değerlerini fiziksel gerçeğe
       uygun şekilde 0'a eşitler.
    5) Bellek dostu (memory-efficient) dtype'lar kullanır.
    6) Sonucu konsola özetler ve data/processed_data.csv olarak kaydeder.

Kullanım:
    python src/data_pipeline.py
"""

from __future__ import annotations

import gc
import logging
import warnings
from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------------
# Loglama
# ----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("data_pipeline")

# ----------------------------------------------------------------------------
# Sabitler / Konfigürasyon
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

SOLAR_PATH = DATA_DIR / "Solar_Energy_Generation.csv"
WEATHER_PATH = DATA_DIR / "Weather_Data_reordered_all.csv"
OUTPUT_PATH = DATA_DIR / "processed_data.csv"

FREQ = "15min"
GROUP_COLS = ["CampusKey", "SiteKey"]
POWER_COL = "SolarGeneration"
WEATHER_COLS = [
    "ApparentTemperature",
    "AirTemperature",
    "DewPointTemperature",
    "RelativeHumidity",
    "WindSpeed",
    "WindDirection",
]

# Veri setinde konum (enlem/boylam) bilgisi bulunmadığından güneş doğuş/batış
# saatleri hesaplanamıyor. Bunun yerine, üretim verisinin saat bazlı
# dağılımından ("21:00-05:59 arasında ortalama üretim ~0 ve kayıt sayısı
# ihmal edilebilir düzeyde") türetilen basit bir gece penceresi kullanılıyor.
# MVP kapsamı için yeterli; ileride enlem/boylam eklenirse astronomik
# gündoğumu/günbatımı hesabıyla (ör. `pvlib`) değiştirilebilir.
NIGHT_HOURS = set(range(21, 24)) | set(range(0, 6))


# ----------------------------------------------------------------------------
# Yardımcı: Bellek optimizasyonu
# ----------------------------------------------------------------------------
def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    """Sayısal sütunları mümkün olan en küçük dtype'a indirger (adım 5)."""
    int_cols = df.select_dtypes(include=["int64", "int32"]).columns
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], downcast="integer")

    float_cols = df.select_dtypes(include=["float64"]).columns
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], downcast="float")

    return df


# ----------------------------------------------------------------------------
# 1) Okuma ve Birleştirme
# ----------------------------------------------------------------------------
def load_and_merge(
    solar_path: Path = SOLAR_PATH, weather_path: Path = WEATHER_PATH
) -> pd.DataFrame:
    """Solar üretim ve hava durumu CSV'lerini okur, datetime'a çevirir ve
    zaman damgası üzerinden birleştirir.

    Hava durumu verisi kampüs (CampusKey) bazında ölçüldüğü, üretim verisi
    ise kampüs + saha (SiteKey) bazında olduğu için birleştirme anahtarı
    ["CampusKey", "Timestamp"] olarak seçildi: her saha, bağlı olduğu
    kampüsün hava durumu verisini paylaşır.
    """
    logger.info("Solar üretim verisi okunuyor: %s", solar_path)
    solar = pd.read_csv(
        solar_path,
        dtype={"CampusKey": "int16", "SiteKey": "int16"},
        parse_dates=["Timestamp"],
    )
    solar[POWER_COL] = pd.to_numeric(solar[POWER_COL], downcast="float")

    logger.info("Hava durumu verisi okunuyor: %s", weather_path)
    weather = pd.read_csv(
        weather_path,
        dtype={"CampusKey": "int16"},
        parse_dates=["Timestamp"],
    )
    weather[WEATHER_COLS] = weather[WEATHER_COLS].apply(pd.to_numeric, downcast="float")

    logger.info(
        "Veri setleri ['CampusKey', 'Timestamp'] üzerinden birleştiriliyor "
        "(solar: %d satır, hava durumu: %d satır)...",
        len(solar),
        len(weather),
    )
    merged = solar.merge(
        weather,
        on=["CampusKey", "Timestamp"],
        how="left",
        validate="many_to_one",
    )
    merged = merged.sort_values(GROUP_COLS + ["Timestamp"]).reset_index(drop=True)

    # Artık ihtiyaç duyulmayan ara nesneleri serbest bırak (bellek dostu).
    del solar, weather
    gc.collect()

    return merged


# ----------------------------------------------------------------------------
# 2) Frekans Hizalama
# ----------------------------------------------------------------------------
def align_frequency(df: pd.DataFrame, freq: str = FREQ) -> pd.DataFrame:
    """Her (CampusKey, SiteKey) sahası için zaman damgalarını kendi
    min-max aralığında tam `freq` (15 dakika) periyotlarla hizalar; eksik
    zaman damgalarını NaN değerlerle indekse ekler.

    Hizalama saha bazında yapılır çünkü her saha farklı bir başlangıç/bitiş
    tarihine sahip olabilir; global bir tarih aralığı kullanmak gereksiz
    yere bellek tüketip anlamsız satırlar üretir.
    """
    logger.info("Zaman damgaları saha bazında %s aralıklarla hizalanıyor...", freq)

    aligned_parts = []
    for (campus, site), g in df.groupby(GROUP_COLS, sort=False):
        g = g.set_index("Timestamp").sort_index()
        full_index = pd.date_range(g.index.min(), g.index.max(), freq=freq)
        g = g.reindex(full_index)
        g.index.name = "Timestamp"
        # Reindex ile eklenen yeni satırlarda da grup anahtarları dolu olsun.
        g["CampusKey"] = campus
        g["SiteKey"] = site
        aligned_parts.append(g.reset_index())

    result = pd.concat(aligned_parts, axis=0, ignore_index=True)
    result = result.sort_values(GROUP_COLS + ["Timestamp"]).reset_index(drop=True)

    del aligned_parts
    gc.collect()

    n_added = len(result) - len(df)
    logger.info("Hizalama tamamlandı: %d eksik zaman damgası eklendi.", max(n_added, 0))

    return result


# ----------------------------------------------------------------------------
# 3) Eksik Veri Yönetimi (zamana bağlı enterpolasyon)
# ----------------------------------------------------------------------------
def interpolate_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Güç üretimi ve dış değişkenlerdeki (hava durumu) eksik değerleri,
    her saha için ayrı ayrı zamana bağlı (`method="time"`) enterpolasyon
    ile doldurur. Serinin başında/sonunda kalan boşluklar en yakın geçerli
    değerle doldurulur (`limit_direction="both"`).
    """
    logger.info("Eksik değerler zamana bağlı enterpolasyon ile dolduruluyor...")

    interp_cols = [POWER_COL] + WEATHER_COLS

    def _interpolate_group(g: pd.DataFrame) -> pd.DataFrame:
        # include_groups=False KULLANILMIYOR: CampusKey/SiteKey grup
        # sütunlarının çıktıda korunması gerekiyor (aggregation'a değil,
        # sadece pass-through'a tabi tutuluyorlar).
        g = g.set_index("Timestamp")
        g[interp_cols] = g[interp_cols].interpolate(
            method="time", limit_direction="both"
        )
        return g.reset_index()

    with warnings.catch_warnings():
        # CampusKey/SiteKey grup sütunlarını bilinçli olarak koruyoruz
        # (pass-through, aggregation değil); pandas'ın gelecekteki
        # davranış değişikliği uyarısı bu MVP için zararsız, susturuluyor.
        warnings.filterwarnings(
            "ignore",
            message=".*DataFrameGroupBy.apply operated on the grouping columns.*",
            category=DeprecationWarning,
        )
        df = (
            df.groupby(GROUP_COLS, group_keys=False)
            .apply(_interpolate_group)
            .reset_index(drop=True)
        )

    remaining_na = df[interp_cols].isna().sum().sum()
    if remaining_na:
        logger.warning(
            "Enterpolasyondan sonra hâlâ %d eksik değer var (tamamen boş "
            "sahalar olabilir).",
            remaining_na,
        )

    return df


# ----------------------------------------------------------------------------
# 4) Gece Üretimi Kontrolü
# ----------------------------------------------------------------------------
def fix_night_generation(df: pd.DataFrame) -> pd.DataFrame:
    """Gece saatlerine (NIGHT_HOURS) denk gelen üretim (Power) değerlerini
    fiziksel gerçeğe uygun şekilde 0'a eşitler.

    Not: Bu adım, adım 3'teki enterpolasyondan SONRA çalışır ve gece
    saatleri için üretim değerini enterpolasyon sonucundan bağımsız olarak
    0'a zorlar. Aksi halde, bütün bir gece boyunca ölçüm bulunmayan sahalarda
    zamana bağlı enterpolasyon, gündüz değerleri arasında sahte (fiziksel
    olarak imkânsız) pozitif bir üretim eğrisi üretebilir. Ayrıca gündüz
    saatlerinde de üretim asla negatif olamayacağından güvenlik amacıyla
    0'a kırpılır.
    """
    logger.info("Gece saatleri için üretim değerleri fiziksel olarak düzeltiliyor...")

    is_night = df["Timestamp"].dt.hour.isin(NIGHT_HOURS)
    n_night_fixed = int((is_night & (df[POWER_COL].fillna(0) != 0)).sum())
    df.loc[is_night, POWER_COL] = 0.0

    # Gündüz de olsa üretim negatif olamaz (sensör/enterpolasyon gürültüsü).
    n_negative = int((df[POWER_COL] < 0).sum())
    df.loc[df[POWER_COL] < 0, POWER_COL] = 0.0

    logger.info(
        "Gece saatlerinde sıfırlanan satır sayısı: %d, negatiften sıfıra "
        "çekilen satır sayısı: %d.",
        n_night_fixed,
        n_negative,
    )

    return df


# ----------------------------------------------------------------------------
# Ana Boru Hattı (Pipeline)
# ----------------------------------------------------------------------------
def run_pipeline(
    solar_path: Path = SOLAR_PATH,
    weather_path: Path = WEATHER_PATH,
    output_path: Path = OUTPUT_PATH,
) -> pd.DataFrame:
    """Uçtan uca veri ön işleme hattını çalıştırır ve temizlenmiş veri
    çerçevesini döndürür."""

    df = load_and_merge(solar_path, weather_path)
    df = align_frequency(df)
    df = interpolate_missing(df)
    df = fix_night_generation(df)
    df = _downcast(df)

    # 6) Çıktı: özet konsola, veri diske.
    print("\n" + "=" * 80)
    print("Temizlenmiş verinin ilk 5 satırı:")
    print("=" * 80)
    print(df.head())

    print("\n" + "=" * 80)
    print("df.info() özeti:")
    print("=" * 80)
    df.info()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Temizlenmiş veri kaydedildi: %s (%d satır, %d sütun)", output_path, *df.shape)

    return df


if __name__ == "__main__":
    run_pipeline()
