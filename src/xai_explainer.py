"""
xai_explainer.py
==================

Aşama 3: SHAP ile Açıklanabilirlik (XAI) Analizi.

Aşama 2'de eğitilip `data/xgb_model.json` olarak kaydedilen XGBoost
modelini ve aynı özellik mühendisliği/kronolojik bölme mantığıyla
yeniden üretilen test setini kullanarak:
    3) SHAP değerlerini hesaplar (`shap.TreeExplainer`, test setinden
       1000 rastgele örnek üzerinde).
    4) Global açıklanabilirlik için SHAP Summary (dot) Plot üretir.
    5) Öğle saatlerinde yüksek üretim tahmin edilen tekil bir an için
       SHAP Waterfall Plot üretir (yerel açıklanabilirlik).

Kullanım:
    python src/xai_explainer.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Grafik penceresi açmadan, doğrudan dosyaya kaydet.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor

# Aşama 2'deki özellik mühendisliği/kronolojik bölme fonksiyonlarını
# tekrar yazmak yerine doğrudan içe aktarıyoruz; böylece test seti,
# önceki aşamadaki AYNI mantıkla (saha bazlı lag/rolling + tarih kesimi)
# yeniden üretilmiş olur.
from xgboost_predictor import (
    INPUT_PATH,
    MODEL_PATH,
    TARGET_COL,
    add_lag_and_rolling_features,
    add_time_features,
    chronological_split,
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
logger = logging.getLogger("xai_explainer")

# ----------------------------------------------------------------------------
# Sabitler / Konfigürasyon
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

FEATURES_PATH = DATA_DIR / "model_features.json"
SUMMARY_PLOT_PATH = RESULTS_DIR / "shap_summary.png"
WATERFALL_PLOT_PATH = RESULTS_DIR / "shap_waterfall.png"

N_SHAP_SAMPLES = 1000
RANDOM_STATE = 42
MIDDAY_HOURS = (11, 12, 13, 14)  # "öğle saatleri" için basit bir pencere


# ----------------------------------------------------------------------------
# 1) Kurulum
# ----------------------------------------------------------------------------
def ensure_results_dir(path: Path = RESULTS_DIR) -> None:
    path.mkdir(parents=True, exist_ok=True)
    logger.info("Sonuç klasörü hazır: %s", path)


# ----------------------------------------------------------------------------
# 2) Veri ve Model Yükleme
# ----------------------------------------------------------------------------
def load_feature_config(path: Path = FEATURES_PATH) -> tuple[list[str], str]:
    import json

    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg["feature_columns"], cfg["target"]


def load_model(path: Path = MODEL_PATH) -> XGBRegressor:
    logger.info("Eğitilmiş model yükleniyor: %s", path)
    model = XGBRegressor()
    model.load_model(str(path))
    return model


def build_test_set(
    input_path: Path = INPUT_PATH, feature_cols: list[str] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Aşama 2'deki AYNI adımları (zaman özellikleri -> lag/rolling ->
    kronolojik bölme) uygulayıp yalnızca test setini döndürür."""
    df = load_data(input_path)
    df = add_time_features(df)
    df = add_lag_and_rolling_features(df)
    _, test_df = chronological_split(df)

    if feature_cols is None:
        feature_cols, _ = load_feature_config()

    X_test = test_df[feature_cols]
    y_test = test_df[TARGET_COL]
    return test_df, X_test, y_test


# ----------------------------------------------------------------------------
# 3) SHAP Hesaplaması
# ----------------------------------------------------------------------------
def compute_shap_values(
    model: XGBRegressor, X_test: pd.DataFrame, n_samples: int = N_SHAP_SAMPLES
) -> tuple[pd.DataFrame, shap.Explanation]:
    """Test setinden rastgele `n_samples` satır seçip SHAP değerlerini
    hesaplar (hesaplama süresini optimize etmek için tüm test seti yerine
    bir örneklem kullanılır)."""
    n_samples = min(n_samples, len(X_test))
    X_sample = X_test.sample(n=n_samples, random_state=RANDOM_STATE)

    logger.info("SHAP TreeExplainer ile %d örnek üzerinde değerler hesaplanıyor...", n_samples)
    explainer = shap.TreeExplainer(model)
    explanation = explainer(X_sample)

    return X_sample, explanation


# ----------------------------------------------------------------------------
# 4) Global Açıklanabilirlik: Summary Plot
# ----------------------------------------------------------------------------
def plot_summary(
    explanation: shap.Explanation, X_sample: pd.DataFrame, out_path: Path = SUMMARY_PLOT_PATH
) -> None:
    logger.info("SHAP Summary Plot (global açıklanabilirlik) oluşturuluyor...")
    plt.figure()
    shap.summary_plot(
        explanation.values,
        X_sample,
        plot_type="dot",
        show=False,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Kaydedildi: %s", out_path)


# ----------------------------------------------------------------------------
# 5) Yerel Açıklanabilirlik: Waterfall Plot
# ----------------------------------------------------------------------------
def select_high_midday_instance(
    model: XGBRegressor,
    X_sample: pd.DataFrame,
    test_df: pd.DataFrame,
    midday_hours: tuple[int, ...] = MIDDAY_HOURS,
) -> int:
    """SHAP örnekleminden ('X_sample'), öğle saatlerine denk gelen ve
    modelin en yüksek üretim tahmin ettiği satırın POZİSYONEL indeksini
    (explanation dizisiyle hizalı) döndürür."""
    hours = test_df.loc[X_sample.index, "Timestamp"].dt.hour
    midday_mask = hours.isin(midday_hours)

    preds = pd.Series(model.predict(X_sample), index=X_sample.index)

    if midday_mask.any():
        candidates = preds[midday_mask.values]
    else:
        # Beklenmedik durumda (1000 örneklemde öğle saati bulunamazsa)
        # tüm örneklem üzerinden en yüksek tahmine düş.
        logger.warning(
            "Örneklemde öğle saatlerine (%s) denk gelen satır bulunamadı; "
            "tüm örneklemin en yüksek tahminine düşülüyor.",
            midday_hours,
        )
        candidates = preds

    best_index = candidates.idxmax()
    position = X_sample.index.get_loc(best_index)

    ts = test_df.loc[best_index, "Timestamp"]
    logger.info(
        "Yerel açıklama için seçilen an: %s | Tahmini üretim=%.2f",
        ts,
        preds.loc[best_index],
    )
    return position


def plot_waterfall(
    explanation: shap.Explanation, position: int, out_path: Path = WATERFALL_PLOT_PATH
) -> None:
    logger.info("SHAP Waterfall Plot (yerel açıklanabilirlik) oluşturuluyor...")
    plt.figure()
    shap.plots.waterfall(explanation[position], show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Kaydedildi: %s", out_path)


# ----------------------------------------------------------------------------
# Ana Akış
# ----------------------------------------------------------------------------
def run() -> None:
    ensure_results_dir()

    feature_cols, _target = load_feature_config()
    model = load_model()
    test_df, X_test, _y_test = build_test_set(feature_cols=feature_cols)

    X_sample, explanation = compute_shap_values(model, X_test)

    plot_summary(explanation, X_sample)

    position = select_high_midday_instance(model, X_sample, test_df)
    plot_waterfall(explanation, position)

    print("SHAP analizleri tamamlandı ve grafikler results/ klasörüne kaydedildi.")


if __name__ == "__main__":
    run()
