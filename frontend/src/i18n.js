import i18n from "i18next";
import { initReactI18next } from "react-i18next";

const resources = {
  tr: {
    translation: {
      title: "Güneş Enerjisi Tahmin & XAI Panosu",
      status_online: "Durum: Çevrimiçi",
      forecast_title: "Gelecek 48 Saat Saatlik Üretim Beklentisi",
      xai_title: "Özellik Önem Sırası ve Karar Çıktıları",
      advisory_title: "Yönetici Özeti",
    },
  },
  en: {
    translation: {
      title: "Solar Energy Forecast & XAI Dashboard",
      status_online: "Status: Online",
      forecast_title: "48-Hour Power Forecast",
      xai_title: "Feature Importance & Decision Outputs",
      advisory_title: "Executive Summary",
    },
  },
};

i18n.use(initReactI18next).init({
  resources,
  lng: "tr",
  fallbackLng: "en",
  interpolation: {
    escapeValue: false,
  },
});

export default i18n;
