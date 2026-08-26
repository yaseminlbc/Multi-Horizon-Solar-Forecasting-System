"""
xgboost_predictor.py
=====================

Aşama 2: Özellik Mühendisliği ve Model Eğitimi.
Aşama 2.1: Akademik standartta değerlendirme (baseline modeller +
genişletilmiş metrikler + gündüz filtresi).

`data/processed_data.csv` (Aşama 1 çıktısı) üzerinden:
    1) Döngüsel (sin/cos) zaman özellikleri üretir.
    2) Gecikme (lag) ve hareketli ortalama (rolling) özellikleri üretir.
    3) Veriyi kronolojik olarak (hedef sızıntısı olmadan) %80/%20 Train/Test
       olarak böler.
    4) Üç model eğitir/kurar (hedef: 'Power'):
         - XGBRegressor (asıl model)
         - Persistence (kalıcılık) baseline'ı — eğitim gerektirmez
         - Linear Regression baseline'ı — XGBoost ile aynı özellikler
    5) Her model için RMSE, MAE, R2, nRMSE ve nMAE metriklerini hem "Tüm
       Test Seti" hem de "Gündüz Saatleri" (Power > 0) alt kümesi için ayrı
       ayrı hesaplayıp konsola okunaklı bir tablo olarak yazdırır; XGBoost
       modelini sonraki SHAP analizi için `data/xgb_model.json` olarak
       kaydeder.

Kullanım:
    python src/xgboost_predictor.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# ----------------------------------------------------------------------------
# Loglama
# ----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("xgboost_predictor")

# ----------------------------------------------------------------------------
# Sabitler / Konfigürasyon
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

INPUT_PATH = DATA_DIR / "processed_data.csv"
MODEL_PATH = DATA_DIR / "xgb_model.json"
FEATURES_PATH = DATA_DIR / "model_features.json"

GROUP_COLS = ["CampusKey", "SiteKey"]
TARGET_COL = "Power"  # processed_data.csv'deki 'SolarGeneration' -> 'Power'

TRAIN_RATIO = 0.8

# 15 dakikalık periyot varsayımıyla adım (step) tanımları.
LAG_STEPS = {
    "lag_15min": 1,   # 15 dakika (1 step)
    "lag_1h": 4,       # 1 saat (4 step)
    "lag_24h": 96,     # 24 saat (96 step)
}
ROLLING_WINDOWS = {
    "rolling_mean_1h": 4,    # son 1 saat (4 step)
    "rolling_mean_3h": 12,   # son 3 saat (12 step)
}

WEATHER_COLS = [
    "ApparentTemperature",
    "AirTemperature",
    "DewPointTemperature",
    "RelativeHumidity",
    "WindSpeed",
    "WindDirection",
]


# ----------------------------------------------------------------------------
# Yükleme
# ----------------------------------------------------------------------------
def load_data(path: Path = INPUT_PATH) -> pd.DataFrame:
    logger.info("İşlenmiş veri okunuyor: %s", path)
    df = pd.read_csv(path, parse_dates=["Timestamp"])
    df = df.rename(columns={"SolarGeneration": TARGET_COL})
    df = df.sort_values(GROUP_COLS + ["Timestamp"]).reset_index(drop=True)
    return df


# ----------------------------------------------------------------------------
# 1) Döngüsel Zaman Özellikleri
# ----------------------------------------------------------------------------
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Datetime'dan hour/day/month/dayofweek çıkarır ve her birini
    sin/cos dönüşümüyle döngüsel (cyclical) hale getirir. Örn. saat 23 ile
    saat 0, sayısal olarak birbirinden uzak görünse de döngüsel açıdan
    komşudur; sin/cos kodlaması bu sürekliliği modele taşır. Ham tamsayı
    sütunlar (hour/day/month/dayofweek), sin/cos çiftleri üretildikten
    sonra model girdisinden çıkarılır."""
    logger.info("Döngüsel zaman özellikleri (sin/cos) oluşturuluyor...")

    hour = df["Timestamp"].dt.hour + df["Timestamp"].dt.minute / 60.0  # 0-23.75
    day = df["Timestamp"].dt.day  # 1-31
    days_in_month = df["Timestamp"].dt.days_in_month
    month = df["Timestamp"].dt.month  # 1-12
    dayofweek = df["Timestamp"].dt.dayofweek  # 0-6

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # Ayın gün sayısı değişken olduğundan (28-31), her satırın kendi ayının
    # gün sayısına göre normalize ediliyor.
    df["day_sin"] = np.sin(2 * np.pi * (day - 1) / days_in_month)
    df["day_cos"] = np.cos(2 * np.pi * (day - 1) / days_in_month)

    df["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)

    df["dayofweek_sin"] = np.sin(2 * np.pi * dayofweek / 7)
    df["dayofweek_cos"] = np.cos(2 * np.pi * dayofweek / 7)

    return df


# ----------------------------------------------------------------------------
# 2) Gecikme (Lag) ve Hareketli Ortalama (Rolling) Özellikleri
# ----------------------------------------------------------------------------
def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Her saha (CampusKey, SiteKey) için ayrı ayrı hesaplanan lag ve
    rolling-mean özellikleri ekler; farklı sahaların zaman serilerinin
    birbirine karışmaması (leakage) için groupby kullanılır.

    Rolling ortalamalar, cari (t) satırındaki hedefi içermemesi için
    1 adım geriye kaydırılmış (shift(1)) seri üzerinden hesaplanır; aksi
    halde pencere cari satırın kendi hedef değerini kapsayıp hedef
    sızıntısına (target leakage) yol açardı.
    """
    logger.info("Lag ve rolling-mean özellikleri oluşturuluyor (saha bazında)...")

    grouped = df.groupby(GROUP_COLS, sort=False)[TARGET_COL]

    for name, step in LAG_STEPS.items():
        df[name] = grouped.shift(step)

    shifted = grouped.shift(1)  # t-1 ve öncesi; cari satırı asla içermez
    for name, window in ROLLING_WINDOWS.items():
        df[name] = shifted.groupby([df["CampusKey"], df["SiteKey"]]).rolling(
            window
        ).mean().reset_index(level=GROUP_COLS, drop=True)

    before = len(df)
    df = df.dropna().reset_index(drop=True)
    logger.info(
        "Lag/rolling özelliklerinden kaynaklanan NaN satırlar düşürüldü: "
        "%d -> %d satır (%d satır silindi).",
        before,
        len(df),
        before - len(df),
    )

    return df


# ----------------------------------------------------------------------------
# 3) Kronolojik Train/Test Bölme
# ----------------------------------------------------------------------------
def chronological_split(
    df: pd.DataFrame, train_ratio: float = TRAIN_RATIO
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Veriyi zaman sırasını bozmadan böler: tüm sahalardaki, kesim
    tarihinden ÖNCEKİ satırlar Train'e, kesim tarihinden İTİBAREN satırlar
    Test'e gider. Rastgele (shuffle) bölme kullanılmaz; aksi halde model,
    gelecekteki verilerle eğitilip geçmişi tahmin ediyor gibi haksız bir
    avantaj elde eder (hedef sızıntısı)."""
    df = df.sort_values("Timestamp").reset_index(drop=True)
    split_idx = int(len(df) * train_ratio)
    cutoff = df.loc[split_idx, "Timestamp"]

    train_df = df[df["Timestamp"] < cutoff].reset_index(drop=True)
    test_df = df[df["Timestamp"] >= cutoff].reset_index(drop=True)

    logger.info(
        "Kronolojik bölme: kesim tarihi=%s | Train=%d satır (%s - %s) | "
        "Test=%d satır (%s - %s)",
        cutoff,
        len(train_df),
        train_df["Timestamp"].min(),
        train_df["Timestamp"].max(),
        len(test_df),
        test_df["Timestamp"].min(),
        test_df["Timestamp"].max(),
    )

    return train_df, test_df


# ----------------------------------------------------------------------------
# 4) Model Eğitimi
# ----------------------------------------------------------------------------
def get_feature_columns(df: pd.DataFrame) -> list[str]:
    time_features = [
        "hour_sin", "hour_cos",
        "day_sin", "day_cos",
        "month_sin", "month_cos",
        "dayofweek_sin", "dayofweek_cos",
    ]
    lag_features = list(LAG_STEPS.keys())
    rolling_features = list(ROLLING_WINDOWS.keys())
    # Saha kimliği (CampusKey/SiteKey) modele dahil edilir; sahalar arası
    # kapasite/karakteristik farklarını ayırt etmesine yardımcı olur.
    return GROUP_COLS + WEATHER_COLS + time_features + lag_features + rolling_features


def train_model(
    X_train: pd.DataFrame, y_train: pd.Series
) -> XGBRegressor:
    logger.info("XGBRegressor eğitiliyor (%d satır, %d özellik)...", *X_train.shape)
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


# ----------------------------------------------------------------------------
# 4b) Baseline Modeller
# ----------------------------------------------------------------------------
PERSISTENCE_FEATURE = "lag_15min"


def predict_persistence(X: pd.DataFrame) -> np.ndarray:
    """Persistence (kalıcılık) baseline'ı: t+15 anı için, t anındaki Power
    değerini ('lag_15min' özelliği) olduğu gibi tahmin olarak kullanır.
    Eğitim gerektirmeyen, zaman serisi tahmininde en yaygın kullanılan
    referans modeldir — bir modelin bu kadar basit bir kurala göre gerçek
    bir üstünlük sağlayıp sağlamadığını gösterir."""
    return X[PERSISTENCE_FEATURE].to_numpy()


def train_linear_model(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
    """XGBoost ile birebir aynı özellik setini kullanan standart doğrusal
    regresyon baseline'ı; ağaç tabanlı modelin doğrusal olmayan ilişkileri
    ne ölçüde kazandırdığını göstermek için kullanılır."""
    logger.info(
        "Linear Regression (baseline) eğitiliyor (%d satır, %d özellik)...",
        *X_train.shape,
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


# ----------------------------------------------------------------------------
# 5) Değerlendirme ve Kayıt
# ----------------------------------------------------------------------------
def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """RMSE, MAE, R2 ile birlikte normalize edilmiş nRMSE/nMAE (%)
    metriklerini hesaplar. Normalizasyon, literatürde yaygın kullanılan
    tanıma göre değerlendirilen alt kümedeki gerçek değerlerin ortalamasına
    bölünerek yapılır; bu sayede "Tüm Test Seti" (çoğu gece sıfır) ile
    "Gündüz Saatleri" gibi farklı ölçekteki alt kümelerin hata büyüklükleri
    de karşılaştırılabilir hale gelir."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    mean_actual = y_true_arr.mean()
    nrmse = float(rmse / mean_actual * 100) if mean_actual > 0 else np.nan
    nmae = float(mae / mean_actual * 100) if mean_actual > 0 else np.nan

    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "nRMSE (%)": nrmse,
        "nMAE (%)": nmae,
    }


def evaluate_all_models(
    models: dict, X: pd.DataFrame, y: pd.Series
) -> pd.DataFrame:
    """Verilen model sözlüğündeki her model için tahmin üretir (Persistence
    özel durumdur, eğitilmiş bir model nesnesi değildir) ve genişletilmiş
    metrikleri bir tabloya (DataFrame) toplar."""
    rows = []
    for name, model in models.items():
        y_pred = (
            predict_persistence(X) if name == "Persistence" else model.predict(X)
        )
        rows.append({"Model": name, **compute_metrics(y, y_pred)})

    return pd.DataFrame(rows).set_index("Model")


def _print_metrics_table(title: str, results: pd.DataFrame) -> None:
    formatters = {
        "RMSE": "{:.4f}".format,
        "MAE": "{:.4f}".format,
        "R2": "{:.4f}".format,
        "nRMSE (%)": "{:.2f}".format,
        "nMAE (%)": "{:.2f}".format,
    }
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)
    print(results.to_string(formatters=formatters))


def evaluate_models(
    models: dict, X_test: pd.DataFrame, y_test: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tüm modelleri hem tüm test seti hem de sadece gündüz (aktif üretim,
    Power > 0) saatleri için ayrı ayrı değerlendirip iki tablo halinde
    konsola yazdırır."""
    full_results = evaluate_all_models(models, X_test, y_test)
    _print_metrics_table(
        f"TÜM TEST SETİ  ({len(y_test)} satır)", full_results
    )

    daylight_mask = y_test > 0
    X_daylight, y_daylight = X_test[daylight_mask], y_test[daylight_mask]
    daylight_results = evaluate_all_models(models, X_daylight, y_daylight)
    _print_metrics_table(
        f"GÜNDÜZ SAATLERİ (Power > 0)  ({len(y_daylight)} / {len(y_test)} satır)",
        daylight_results,
    )

    return full_results, daylight_results


# ----------------------------------------------------------------------------
# Ana Akış
# ----------------------------------------------------------------------------
def run(input_path: Path = INPUT_PATH, model_path: Path = MODEL_PATH) -> XGBRegressor:
    df = load_data(input_path)
    df = add_time_features(df)
    df = add_lag_and_rolling_features(df)

    train_df, test_df = chronological_split(df)

    feature_cols = get_feature_columns(df)
    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

    xgb_model = train_model(X_train, y_train)
    linear_model = train_linear_model(X_train, y_train)

    models = {
        "XGBoost": xgb_model,
        "Linear Regression": linear_model,
        "Persistence": None,  # eğitim gerektirmez, bkz. predict_persistence
    }
    evaluate_models(models, X_test, y_test)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    xgb_model.save_model(model_path)
    logger.info("Model kaydedildi: %s", model_path)

    # Sonraki SHAP analizinde (Aşama 3) aynı özellik matrisini yeniden
    # kurabilmek için özellik listesi ayrıca kaydedilir.
    with open(FEATURES_PATH, "w", encoding="utf-8") as f:
        json.dump({"feature_columns": feature_cols, "target": TARGET_COL}, f, indent=2, ensure_ascii=False)
    logger.info("Özellik listesi kaydedildi: %s", FEATURES_PATH)

    return xgb_model


if __name__ == "__main__":
    run()
