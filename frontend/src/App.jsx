import React, { useState, useEffect, useCallback, useMemo } from 'react'
import axios from 'axios'
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from 'recharts'
import {
  Activity,
  Cpu,
  FileText,
  Settings,
  RefreshCw,
  Download,
  Sun,
  Zap,
  BarChart2,
  ShieldCheck,
  Bell,
  Key,
  Copy,
  Check,
  CloudLightning,
  Cloud,
  Wind,
  Thermometer,
} from 'lucide-react'
import { useTranslation } from 'react-i18next'

const API_BASE_URL = 'http://localhost:8000'

// Sidebar gezinti öğeleri — `key` değeri doğrudan `activePage` state'iyle eşleşir.
const NAV_ITEMS = [
  { key: 'dashboard', label: 'Canlı İzleme', Icon: Activity },
  { key: 'xai', label: 'Yapay Zeka Analizi', Icon: Cpu },
  { key: 'reports', label: 'Geçmiş Raporlar', Icon: FileText },
  { key: 'settings', label: 'Ayarlar', Icon: Settings },
]

// NOT (mock veri): "7 Günlük Ortalama" ve "Sistem Güvenilirliği" için henüz
// özel bir backend endpoint'i yok — `/api/forecast` yalnızca gelecek 48
// saati kapsıyor, geçmiş üretim istatistiği veya altyapı çalışma süresi
// (uptime) bilgisi sunmuyor. Gerçek bir üretim ortamında bunlar ayrı bir
// `/api/history` / `/api/system-health` endpoint'inden gelmeli; MVP
// aşamasında temsili değerler kullanılıyor.
const WEEKLY_AVERAGE_KWH_MOCK = 5.8
const SYSTEM_RELIABILITY_MOCK = 99.2

// "Geçmiş Raporlar" sekmesindeki Apple Ekran Süresi tarzı hap (pill) seçenekleri.
const REPORT_RANGES = [
  { key: '1week', label: { tr: '1 Hafta', en: '1 Week' } },
  { key: '1month', label: { tr: '1 Ay', en: '1 Month' } },
  { key: '1year', label: { tr: '1 Yıl', en: '1 Year' } },
]

// "Ayarlar" sekmesindeki kategori alt-menüsü.
const SETTINGS_CATEGORIES = [
  { key: 'model', label: { tr: 'Model Yönetimi', en: 'Model Management' }, Icon: Cpu },
  { key: 'notifications', label: { tr: 'Bildirim & Uyarılar', en: 'Notifications & Alerts' }, Icon: Bell },
  { key: 'system', label: { tr: 'Sistem & API', en: 'System & API' }, Icon: Key },
]

/** Basit, yeniden kullanılabilir bir aç/kapat (toggle) anahtarı. */
function ToggleSwitch({ checked, onChange }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className={`relative inline-flex h-6 w-11 shrink-0 items-center rounded-full transition-colors duration-200 ${
        checked ? 'bg-organicPrimary' : 'bg-organicText/20'
      }`}
    >
      <span
        className={`inline-block h-4 w-4 transform rounded-full bg-white shadow transition-transform duration-200 ${
          checked ? 'translate-x-6' : 'translate-x-1'
        }`}
      />
    </button>
  )
}

function App() {
  const { t, i18n } = useTranslation()
  const lang = i18n.language === 'en' ? 'en' : 'tr'

  const [activePage, setActivePage] = useState('dashboard')
  const [forecast, setForecast] = useState([])
  const [isRefreshing, setIsRefreshing] = useState(false)

  const [reportsTimeRange, setReportsTimeRange] = useState('1week')
  const [reportsData, setReportsData] = useState([])
  const [isReportsLoading, setIsReportsLoading] = useState(false)

  // --- Ayarlar sekmesi ---
  const [settingsCategory, setSettingsCategory] = useState('model')
  const [isRetraining, setIsRetraining] = useState(false)
  const [nightZeroingEnabled, setNightZeroingEnabled] = useState(true)
  const [deviationThreshold, setDeviationThreshold] = useState(10)
  const [cloudAlertEnabled, setCloudAlertEnabled] = useState(true)
  const [apiKey, setApiKey] = useState('sk_live_••••••••••••7c2f')
  const [apiUrlCopied, setApiUrlCopied] = useState(false)

  const fetchData = useCallback(async () => {
    setIsRefreshing(true)
    try {
      const res = await axios.get(`${API_BASE_URL}/api/forecast`)
      setForecast(res.data)
    } catch (err) {
      console.error('Tahmin verisi alınamadı:', err)
    } finally {
      setIsRefreshing(false)
    }
  }, [])

  useEffect(() => {
    fetchData()
  }, [fetchData])

  // "Geçmiş Raporlar" sekmesi aktifken ve `reportsTimeRange` değiştiğinde
  // gerçek veriyi /api/reports'tan çeker (mock veri yok).
  useEffect(() => {
    if (activePage !== 'reports') return

    let cancelled = false
    setIsReportsLoading(true)

    axios
      .get(`${API_BASE_URL}/api/reports`, { params: { range: reportsTimeRange } })
      .then((res) => {
        if (!cancelled) setReportsData(res.data.data)
      })
      .catch((err) => {
        console.error('Rapor verisi alınamadı:', err)
        if (!cancelled) setReportsData([])
      })
      .finally(() => {
        if (!cancelled) setIsReportsLoading(false)
      })

    return () => {
      cancelled = true
    }
  }, [activePage, reportsTimeRange])

  // NOT (mock aksiyon): Gerçek bir '/api/retrain' endpoint'i yok — bu buton,
  // beklenen kullanıcı deneyimini göstermek için kısa bir yükleme animasyonu
  // simüle ediyor. Gerçek bir eğitim tetikleme uç noktası eklenirse buraya
  // bağlanabilir.
  const handleRetrain = () => {
    if (isRetraining) return
    setIsRetraining(true)
    setTimeout(() => setIsRetraining(false), 1800)
  }

  // NOT (mock veri): Gösterim amaçlı, gerçek bir kimlik doğrulama sistemine
  // bağlı değil.
  const handleRegenerateApiKey = () => {
    const suffix = Math.random().toString(16).slice(2, 6)
    setApiKey(`sk_live_••••••••••••${suffix}`)
  }

  const handleCopyApiUrl = () => {
    navigator.clipboard?.writeText(API_BASE_URL).catch(() => {})
    setApiUrlCopied(true)
    setTimeout(() => setApiUrlCopied(false), 1500)
  }

  const handleExport = () => {
    if (!forecast.length) return
    const rows = forecast.map((r) => `${r.timestamp},${r.power}`).join('\n')
    const csv = `timestamp,power\n${rows}`
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = 'tomorrow_forecast.csv'
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
    URL.revokeObjectURL(url)
  }

  const formatTick = (value) => {
    const date = new Date(value)
    if (Number.isNaN(date.getTime())) return value
    return date.toLocaleTimeString(lang === 'tr' ? 'tr-TR' : 'en-GB', {
      hour: '2-digit',
      minute: '2-digit',
    })
  }

  const renderTooltip = ({ active, payload, label }) => {
    if (!active || !payload || !payload.length) return null

    // `payload[0].payload`, o noktanın orijinal veri satırıdır (Power'ın
    // yanında Open-Meteo'dan gelen gerçek hava durumu alanlarını da içerir).
    const point = payload[0].payload || {}
    const weatherBits = []
    if (point.temperature != null) weatherBits.push(`${point.temperature.toFixed(1)}°C`)
    if (point.humidity != null) {
      weatherBits.push(`%${Math.round(point.humidity)} ${lang === 'tr' ? 'Nem' : 'Humidity'}`)
    }
    if (point.windSpeed != null) {
      weatherBits.push(`${point.windSpeed.toFixed(1)} ${lang === 'tr' ? 'km/s' : 'km/h'}`)
    }

    return (
      <div className="rounded-lg border border-organicCard bg-white/95 px-4 py-3 shadow-lg backdrop-blur-sm">
        <p className="text-xs font-medium text-organicText/60">{formatTick(label)}</p>
        <p className="mt-1 text-lg font-semibold text-organicText">
          {payload[0].value.toFixed(2)}{' '}
          <span className="text-xs font-normal text-organicText/50">kW</span>
        </p>
        {weatherBits.length > 0 && (
          <p className="mt-1 text-xs text-organicText/50">{weatherBits.join(' · ')}</p>
        )}
      </div>
    )
  }

  // "period" alanı backend'den ya "YYYY-MM-DD" (1week/1month, günlük) ya da
  // "YYYY-MM" (1year, aylık gruplanmış) formatında gelir.
  const formatReportTick = (value) => {
    if (!value) return value
    const isMonthly = /^\d{4}-\d{2}$/.test(value)
    const date = new Date(isMonthly ? `${value}-01` : value)
    if (Number.isNaN(date.getTime())) return value
    return date.toLocaleDateString(
      lang === 'tr' ? 'tr-TR' : 'en-GB',
      isMonthly ? { month: 'short', year: '2-digit' } : { day: '2-digit', month: 'short' }
    )
  }

  const renderReportsTooltip = ({ active, payload, label }) => {
    if (!active || !payload || !payload.length) return null
    return (
      <div className="rounded-lg border border-organicCard bg-white/95 px-4 py-3 shadow-lg backdrop-blur-sm">
        <p className="text-xs font-medium text-organicText/60">{formatReportTick(label)}</p>
        <p className="mt-1 text-lg font-semibold text-organicText">
          {payload[0].value.toFixed(1)}{' '}
          <span className="text-xs font-normal text-organicText/50">kWh</span>
        </p>
      </div>
    )
  }

  // Ticari/iş odaklı metrikler, elimizdeki gerçek tahmin verisinden
  // (forecast) türetiliyor — "Anlık Üretim" ve "Günlük Beklenti" gerçek
  // hesaplamalardır (bkz. WEEKLY_AVERAGE_KWH_MOCK notu için yukarısı).
  const { currentPower, dailyExpectedKWh } = useMemo(() => {
    if (!forecast.length) return { currentPower: 0, dailyExpectedKWh: 0 }

    const now = new Date()
    const nearest = forecast.reduce((best, row) => {
      const diff = Math.abs(new Date(row.timestamp) - now)
      const bestDiff = Math.abs(new Date(best.timestamp) - now)
      return diff < bestDiff ? row : best
    }, forecast[0])

    const todayStr = now.toDateString()
    let todayRows = forecast.filter((r) => new Date(r.timestamp).toDateString() === todayStr)
    if (todayRows.length === 0) {
      const firstDay = new Date(forecast[0].timestamp).toDateString()
      todayRows = forecast.filter((r) => new Date(r.timestamp).toDateString() === firstDay)
    }
    // Her satır 15 dakikalık bir periyot temsil ediyor: kWh = Power(kW) x 0.25s
    const dailyKWh = todayRows.reduce((sum, r) => sum + r.power, 0) * 0.25

    return { currentPower: nearest.power, dailyExpectedKWh: dailyKWh }
  }, [forecast])

  // Hava Durumu Özeti widget'ı için: tahmin verisinin ilk elemanı (Open-Meteo'dan
  // gelen gerçek sıcaklık/nem/rüzgar değerlerini taşır — bkz. /api/forecast).
  const currentWeather = forecast.length > 0 ? forecast[0] : null

  const businessCards = forecast.length
    ? [
        { key: 'instant', label: lang === 'tr' ? 'Anlık Üretim' : 'Current Output', value: `${currentPower.toFixed(2)} kW`, Icon: Zap },
        { key: 'daily', label: lang === 'tr' ? 'Günlük Beklenti' : "Today's Expected Yield", value: `${dailyExpectedKWh.toFixed(1)} kWh`, Icon: Sun },
        { key: 'weekly', label: lang === 'tr' ? '7 Günlük Ortalama' : '7-Day Average', value: `${WEEKLY_AVERAGE_KWH_MOCK.toFixed(1)} kWh`, Icon: BarChart2 },
        { key: 'reliability', label: lang === 'tr' ? 'Sistem Güvenilirliği' : 'System Reliability', value: `${SYSTEM_RELIABILITY_MOCK.toFixed(1)}%`, Icon: ShieldCheck },
      ]
    : []

  return (
    <div className="flex min-h-screen bg-organicBg font-sans text-organicText">
      {/* Sidebar */}
      <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col justify-between border-r border-organicCard bg-white/40 py-6 backdrop-blur-sm md:flex">
        <div>
          <div className="flex items-center gap-2.5 px-6">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-organicPrimary text-white">
              <Sun className="h-5 w-5" />
            </div>
            <span className="font-bold tracking-tight text-organicText">SolarXAI</span>
          </div>

          <nav className="mt-10 flex flex-col gap-1 px-4">
            {NAV_ITEMS.map(({ key, label, Icon }) => {
              const isActive = activePage === key
              return (
                <button
                  key={key}
                  onClick={() => setActivePage(key)}
                  className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-left text-sm transition-colors ${
                    isActive
                      ? 'bg-organicCard font-bold text-organicPrimary'
                      : 'font-medium text-organicText/55 hover:bg-organicCard/60 hover:text-organicText'
                  }`}
                >
                  <Icon className="h-4 w-4 shrink-0" />
                  {label}
                </button>
              )
            })}
          </nav>
        </div>

        <div className="px-6">
          <div className="flex items-center gap-2 border-t border-organicCard pt-4 text-xs font-medium text-organicText/60">
            <span className="h-2 w-2 rounded-full bg-green-600 animate-pulse" />
            {t('status_online')}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-x-hidden p-6 md:p-10">
        {/* Header (sayfa değişimlerinde sabit kalır) */}
        <header className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-organicText">{t('title')}</h1>
            <p className="mt-1 text-sm text-organicText/55">
              {lang === 'tr'
                ? 'Gerçek zamanlı üretim izleme ve açıklanabilirlik panosu'
                : 'Real-time production monitoring & explainability dashboard'}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex overflow-hidden rounded-lg border border-organicCard">
              <button
                onClick={() => i18n.changeLanguage('tr')}
                className={`px-3 py-1.5 text-sm font-medium transition-colors ${
                  lang === 'tr' ? 'bg-organicPrimary text-white' : 'bg-white/60 text-organicText/70'
                }`}
              >
                TR
              </button>
              <button
                onClick={() => i18n.changeLanguage('en')}
                className={`px-3 py-1.5 text-sm font-medium transition-colors ${
                  lang === 'en' ? 'bg-organicPrimary text-white' : 'bg-white/60 text-organicText/70'
                }`}
              >
                EN
              </button>
            </div>

            <button
              onClick={fetchData}
              disabled={isRefreshing}
              className="flex items-center gap-2 rounded-lg border border-organicCard bg-white/60 px-4 py-2 text-sm font-medium text-organicText shadow-sm transition-all hover:shadow-md disabled:opacity-50"
            >
              <RefreshCw className={`h-4 w-4 ${isRefreshing ? 'animate-spin' : ''}`} />
              {lang === 'tr' ? 'Veriyi Yenile' : 'Refresh Data'}
            </button>

            <button
              onClick={handleExport}
              className="flex items-center gap-2 rounded-lg bg-organicPrimary px-4 py-2 text-sm font-medium text-white shadow-sm transition-all hover:shadow-md hover:opacity-95"
            >
              <Download className="h-4 w-4" />
              {lang === 'tr' ? 'Dışa Aktar' : 'Export'}
            </button>
          </div>
        </header>

        {/* Sayfa İçeriği (Conditional Rendering) — `key` her sayfa geçişinde
            kısa bir fade-in ile yeniden oynatılır, akıcı bir geçiş hissi verir. */}

        {activePage === 'dashboard' && (
          <div key="dashboard" className="mt-8 animate-[fadeIn_0.15s_ease-out]">
            <div className={`transition-opacity duration-300 ${isRefreshing ? 'opacity-60' : 'opacity-100'}`}>
              {/* Hava Durumu Özeti — ilk tahmin noktasının (şu ana en yakın
                  saat) gerçek Open-Meteo verisi. İnce, tek satırlık, minimalist. */}
              {currentWeather && (
                <div className="mb-6 flex flex-wrap items-center gap-x-8 gap-y-2 rounded-xl bg-organicCard px-6 py-3 shadow-sm">
                  <span className="text-xs font-semibold uppercase tracking-wide text-organicText/45">
                    {lang === 'tr' ? 'Hava Durumu' : 'Weather'}
                  </span>
                  <div className="hidden h-4 w-px bg-organicText/15 sm:block" />

                  <div className="flex items-center gap-1.5">
                    <Thermometer className="h-4 w-4 text-organicPrimary" />
                    <span className="text-sm font-semibold text-organicText">
                      {currentWeather.temperature != null ? `${currentWeather.temperature.toFixed(1)}°C` : '—'}
                    </span>
                    <span className="text-xs text-organicText/50">
                      {lang === 'tr' ? 'Sıcaklık' : 'Temperature'}
                    </span>
                  </div>

                  <div className="flex items-center gap-1.5">
                    {currentWeather.humidity != null && currentWeather.humidity >= 70 ? (
                      <Cloud className="h-4 w-4 text-organicPrimary" />
                    ) : (
                      <Sun className="h-4 w-4 text-organicPrimary" />
                    )}
                    <span className="text-sm font-semibold text-organicText">
                      {currentWeather.humidity != null ? `%${Math.round(currentWeather.humidity)}` : '—'}
                    </span>
                    <span className="text-xs text-organicText/50">
                      {lang === 'tr' ? 'Nem' : 'Humidity'}
                    </span>
                  </div>

                  <div className="flex items-center gap-1.5">
                    <Wind className="h-4 w-4 text-organicPrimary" />
                    <span className="text-sm font-semibold text-organicText">
                      {currentWeather.windSpeed != null ? `${currentWeather.windSpeed.toFixed(1)} ${lang === 'tr' ? 'km/s' : 'km/h'}` : '—'}
                    </span>
                    <span className="text-xs text-organicText/50">
                      {lang === 'tr' ? 'Rüzgar' : 'Wind'}
                    </span>
                  </div>
                </div>
              )}

              {businessCards.length > 0 && (
                <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-4">
                  {businessCards.map(({ key, label, value, Icon }) => (
                    <div
                      key={key}
                      className="rounded-xl border border-organicCard bg-white/60 p-6 shadow-sm backdrop-blur-sm transition-all duration-200 hover:-translate-y-1 hover:shadow-md"
                    >
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-medium text-organicText/55">{label}</span>
                        <div className="rounded-lg bg-organicPrimary/10 p-2">
                          <Icon className="h-4 w-4 text-organicPrimary" />
                        </div>
                      </div>
                      <p className="mt-3 text-3xl font-bold tracking-tight text-organicText">{value}</p>
                    </div>
                  ))}
                </div>
              )}

              <div className="mt-6 rounded-xl border border-organicCard bg-white/60 p-6 shadow-sm backdrop-blur-sm">
                <div className="flex items-center justify-between">
                  <h2 className="text-base font-semibold text-organicText">{t('forecast_title')}</h2>
                  <span className="text-xs font-medium text-organicText/45">
                    {forecast.length} {lang === 'tr' ? 'veri noktası' : 'data points'}
                  </span>
                </div>

                <div className="mt-4">
                  <ResponsiveContainer width="100%" height={320}>
                    <AreaChart data={forecast}>
                      <defs>
                        <linearGradient id="powerGradient" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor="#C05621" stopOpacity={0.35} />
                          <stop offset="100%" stopColor="#C05621" stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="#3D383115" vertical={false} />
                      <XAxis
                        dataKey="timestamp"
                        tickFormatter={formatTick}
                        tick={{ fontSize: 12, fill: '#3D383199' }}
                        axisLine={{ stroke: '#3D383120' }}
                        tickLine={false}
                        minTickGap={32}
                      />
                      <YAxis
                        tick={{ fontSize: 12, fill: '#3D383199' }}
                        axisLine={false}
                        tickLine={false}
                        width={36}
                      />
                      <Tooltip
                        content={renderTooltip}
                        cursor={{ stroke: '#C05621', strokeWidth: 1, strokeDasharray: '4 4' }}
                      />
                      <Area
                        type="monotone"
                        dataKey="power"
                        stroke="#C05621"
                        strokeWidth={2}
                        fill="url(#powerGradient)"
                        activeDot={{ r: 5, fill: '#C05621', stroke: '#F5F2EB', strokeWidth: 2 }}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>
        )}

        {activePage === 'xai' && (
          <div key="xai" className="mt-8 animate-[fadeIn_0.15s_ease-out]">
            <h2 className="text-xl font-bold tracking-tight text-organicText">
              {lang === 'tr' ? 'Yapay Zeka ve Model Açıklanabilirliği (XAI)' : 'AI & Model Explainability (XAI)'}
            </h2>
            <p className="mt-1 text-sm text-organicText/55">
              {lang === 'tr'
                ? 'Modelin tahminlerini hangi verilere dayanarak ürettiğini inceleyin.'
                : 'Explore what data the model bases its predictions on.'}
            </p>

            <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-2">
              <div className="rounded-xl border border-organicCard bg-white/60 p-4 shadow-sm backdrop-blur-sm">
                <h3 className="mb-3 text-sm font-semibold text-organicText/70">
                  {lang === 'tr' ? 'Genel Özellik Önem Sırası' : 'Global Feature Importance'}
                </h3>
                <img
                  src={`${API_BASE_URL}/static/shap_summary.png`}
                  alt="SHAP Summary Plot"
                  className="h-auto w-full rounded-lg"
                />
              </div>
              <div className="rounded-xl border border-organicCard bg-white/60 p-4 shadow-sm backdrop-blur-sm">
                <h3 className="mb-3 text-sm font-semibold text-organicText/70">
                  {lang === 'tr' ? 'Örnek Karar Profili' : 'Sample Decision Profile'}
                </h3>
                <img
                  src={`${API_BASE_URL}/static/shap_waterfall.png`}
                  alt="SHAP Waterfall Plot"
                  className="h-auto w-full rounded-lg"
                />
              </div>
            </div>

            <div className="mt-6 rounded-r-xl border-l-4 border-organicAccent bg-white/60 p-5 shadow-sm backdrop-blur-sm">
              <h2 className="font-semibold text-organicText">
                {lang === 'tr' ? 'Model Karar Mekanizması' : 'Model Decision Mechanism'}
              </h2>
              <p className="mt-2 text-sm leading-relaxed text-organicText/70">
                {lang === 'tr'
                  ? 'Model tahmin yaparken en çok "az önceki üretim seviyesine" bakıyor: sistem az önce yüksek üretiyorsa, önümüzdeki 15 dakika için de yüksek üretim bekleniyor. Günün saati ve hava durumu (özellikle bulutluluk ve sıcaklık) ise tahmini ince ayar yapıyor. Sağdaki şelale grafiği, öğle saatlerinde yapılan yüksek bir tahminin hangi etkenlerden beslendiğini adım adım gösteriyor.'
                  : 'The model relies most heavily on "how much power was just produced" — if output was high a moment ago, it expects the next 15 minutes to stay high too. Time of day and weather (especially cloud cover and temperature) then fine-tune the forecast. The waterfall chart on the right breaks down, step by step, what drove one specific high-output prediction at midday.'}
              </p>
            </div>
          </div>
        )}

        {activePage === 'reports' && (
          <div key="reports" className="mt-8 animate-[fadeIn_0.15s_ease-out]">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="text-xl font-bold tracking-tight text-organicText">
                  {lang === 'tr' ? 'Geçmiş Raporlar' : 'Historical Reports'}
                </h2>
                <p className="mt-1 text-sm text-organicText/55">
                  {lang === 'tr'
                    ? 'Tüm sahaların günlük toplam üretim geçmişi (processed_data.csv)'
                    : 'Aggregate daily production history across all sites (processed_data.csv)'}
                </p>
              </div>

              {/* Apple Ekran Süresi tarzı hap (pill) segment kontrolü */}
              <div className="inline-flex rounded-full border border-organicCard bg-white/60 p-1 backdrop-blur-sm">
                {REPORT_RANGES.map((r) => (
                  <button
                    key={r.key}
                    onClick={() => setReportsTimeRange(r.key)}
                    className={`rounded-full px-4 py-1.5 text-sm font-medium transition-colors ${
                      reportsTimeRange === r.key
                        ? 'bg-organicPrimary text-white shadow-sm'
                        : 'text-organicText/55 hover:text-organicText'
                    }`}
                  >
                    {r.label[lang]}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-6 rounded-xl border border-organicCard bg-white/60 p-6 shadow-sm backdrop-blur-sm">
              <div className="flex items-center justify-between">
                <h3 className="text-base font-semibold text-organicText">
                  {lang === 'tr' ? 'Günlük Toplam Üretim' : 'Total Daily Production'}
                </h3>
                <span className="text-xs font-medium text-organicText/45">
                  {reportsData.length} {lang === 'tr' ? 'veri noktası' : 'data points'}
                </span>
              </div>

              <div className={`mt-4 transition-opacity duration-300 ${isReportsLoading ? 'opacity-50' : 'opacity-100'}`}>
                {reportsData.length > 0 ? (
                  <ResponsiveContainer width="100%" height={360}>
                    <BarChart data={reportsData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#3D383115" vertical={false} />
                      <XAxis
                        dataKey="period"
                        tickFormatter={formatReportTick}
                        tick={{ fontSize: 12, fill: '#3D383199' }}
                        axisLine={{ stroke: '#3D383120' }}
                        tickLine={false}
                        minTickGap={24}
                      />
                      <YAxis
                        tick={{ fontSize: 12, fill: '#3D383199' }}
                        axisLine={false}
                        tickLine={false}
                        width={44}
                      />
                      <Tooltip content={renderReportsTooltip} cursor={{ fill: '#C0562114' }} />
                      <Bar dataKey="energy_kwh" fill="#C05621" radius={[6, 6, 0, 0]} maxBarSize={48} />
                    </BarChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="flex h-[360px] items-center justify-center text-sm text-organicText/50">
                    {isReportsLoading
                      ? (lang === 'tr' ? 'Yükleniyor…' : 'Loading…')
                      : (lang === 'tr' ? 'Bu aralık için veri bulunamadı.' : 'No data found for this range.')}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {activePage === 'settings' && (
          <div key="settings" className="mt-8 animate-[fadeIn_0.15s_ease-out]">
            <h2 className="text-xl font-bold tracking-tight text-organicText">
              {lang === 'tr' ? 'Ayarlar' : 'Settings'}
            </h2>
            <p className="mt-1 text-sm text-organicText/55">
              {lang === 'tr'
                ? 'Model, bildirim ve sistem tercihlerini yönetin.'
                : 'Manage model, notification, and system preferences.'}
            </p>

            <div className="mt-6 flex flex-col gap-6 lg:flex-row">
              {/* Kategori Menüsü */}
              <nav className="flex gap-2 overflow-x-auto pb-1 lg:w-56 lg:flex-none lg:flex-col lg:gap-1 lg:overflow-visible lg:pb-0">
                {SETTINGS_CATEGORIES.map(({ key, label, Icon }) => {
                  const isActive = settingsCategory === key
                  return (
                    <button
                      key={key}
                      onClick={() => setSettingsCategory(key)}
                      className={`flex shrink-0 items-center gap-2.5 rounded-lg px-3.5 py-2.5 text-left text-sm transition-colors ${
                        isActive
                          ? 'bg-organicCard font-bold text-organicPrimary'
                          : 'font-medium text-organicText/55 hover:bg-organicCard/60 hover:text-organicText'
                      }`}
                    >
                      <Icon className="h-4 w-4 shrink-0" />
                      {label[lang]}
                    </button>
                  )
                })}
              </nav>

              {/* Kategori İçeriği */}
              <div className="flex-1 space-y-4">
                {settingsCategory === 'model' && (
                  <>
                    <div className="rounded-xl bg-organicCard p-6 shadow-sm">
                      <div className="flex flex-wrap items-center justify-between gap-4">
                        <div className="flex items-center gap-3">
                          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-organicPrimary/10">
                            <Cpu className="h-5 w-5 text-organicPrimary" />
                          </div>
                          <div>
                            <h3 className="font-semibold text-organicText">
                              {lang === 'tr' ? 'Modeli Yeniden Eğit (Retrain)' : 'Retrain Model'}
                            </h3>
                            <p className="text-xs text-organicText/55">
                              {lang === 'tr' ? 'Son eğitim: 2 gün önce' : 'Last trained: 2 days ago'}
                            </p>
                          </div>
                        </div>
                        <button
                          onClick={handleRetrain}
                          disabled={isRetraining}
                          className="flex items-center gap-2 rounded-lg bg-organicPrimary px-4 py-2 text-sm font-medium text-white shadow-sm transition-all hover:shadow-md disabled:opacity-60"
                        >
                          <RefreshCw className={`h-4 w-4 ${isRetraining ? 'animate-spin' : ''}`} />
                          {isRetraining
                            ? (lang === 'tr' ? 'Eğitiliyor…' : 'Training…')
                            : (lang === 'tr' ? 'Yeniden Eğit' : 'Retrain')}
                        </button>
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-4 rounded-xl bg-organicCard p-6 shadow-sm">
                      <div>
                        <h3 className="font-semibold text-organicText">
                          {lang === 'tr' ? 'Gece Üretimini Sıfırla (19:00–05:00)' : 'Zero Out Nighttime Output (7PM–5AM)'}
                        </h3>
                        <p className="mt-1 text-xs text-organicText/55">
                          {lang === 'tr'
                            ? 'Bu saat aralığındaki tahminler fiziksel gerçeğe uygun olarak otomatik 0 kabul edilir.'
                            : 'Forecasts in this window are automatically treated as physically-correct zero output.'}
                        </p>
                      </div>
                      <ToggleSwitch checked={nightZeroingEnabled} onChange={setNightZeroingEnabled} />
                    </div>
                  </>
                )}

                {settingsCategory === 'notifications' && (
                  <>
                    <div className="rounded-xl bg-organicCard p-6 shadow-sm">
                      <div className="flex items-center gap-3">
                        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-organicPrimary/10">
                          <Bell className="h-5 w-5 text-organicPrimary" />
                        </div>
                        <div>
                          <h3 className="font-semibold text-organicText">
                            {lang === 'tr' ? 'Dengesizlik Cezası Uyarısı' : 'Imbalance Penalty Alert'}
                          </h3>
                          <p className="mt-1 text-xs text-organicText/55">
                            {lang === 'tr'
                              ? `Tahmin sapması %${deviationThreshold} eşiğini aşarsa e-posta gönder.`
                              : `Send an email if the forecast deviation exceeds ${deviationThreshold}%.`}
                          </p>
                        </div>
                      </div>
                      <div className="mt-4 flex items-center gap-2">
                        <span className="text-sm text-organicText/70">
                          {lang === 'tr' ? 'Eşik' : 'Threshold'}
                        </span>
                        <div className="flex items-center overflow-hidden rounded-lg border border-organicText/15 bg-white/70">
                          <input
                            type="number"
                            min={1}
                            max={100}
                            value={deviationThreshold}
                            onChange={(e) => setDeviationThreshold(Number(e.target.value))}
                            className="w-16 bg-transparent px-3 py-1.5 text-sm text-organicText outline-none"
                          />
                          <span className="border-l border-organicText/15 px-3 py-1.5 text-sm text-organicText/60">%</span>
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-4 rounded-xl bg-organicCard p-6 shadow-sm">
                      <div className="flex items-center gap-3">
                        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-organicPrimary/10">
                          <CloudLightning className="h-5 w-5 text-organicPrimary" />
                        </div>
                        <div>
                          <h3 className="font-semibold text-organicText">
                            {lang === 'tr' ? 'Ani Bulutlanma Alarmı' : 'Sudden Cloud Cover Alert'}
                          </h3>
                          <p className="mt-1 text-xs text-organicText/55">
                            {lang === 'tr'
                              ? 'Beklenmedik bulutlanma tespit edilirse anlık bildirim gönder.'
                              : 'Send a push notification when unexpected cloud cover is detected.'}
                          </p>
                        </div>
                      </div>
                      <ToggleSwitch checked={cloudAlertEnabled} onChange={setCloudAlertEnabled} />
                    </div>
                  </>
                )}

                {settingsCategory === 'system' && (
                  <>
                    <div className="rounded-xl bg-organicCard p-6 shadow-sm">
                      <div className="flex items-center gap-3">
                        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-organicPrimary/10">
                          <Settings className="h-5 w-5 text-organicPrimary" />
                        </div>
                        <h3 className="font-semibold text-organicText">
                          {lang === 'tr' ? 'API Adresi' : 'API Endpoint'}
                        </h3>
                      </div>
                      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-organicText/15 bg-white/70 px-4 py-2.5">
                        <code className="text-sm text-organicText/80">{API_BASE_URL}</code>
                        <button
                          onClick={handleCopyApiUrl}
                          className="flex items-center gap-1.5 text-xs font-medium text-organicPrimary"
                        >
                          {apiUrlCopied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                          {apiUrlCopied
                            ? (lang === 'tr' ? 'Kopyalandı' : 'Copied')
                            : (lang === 'tr' ? 'Kopyala' : 'Copy')}
                        </button>
                      </div>
                    </div>

                    <div className="rounded-xl bg-organicCard p-6 shadow-sm">
                      <div className="flex items-center gap-3">
                        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-organicPrimary/10">
                          <Key className="h-5 w-5 text-organicPrimary" />
                        </div>
                        <h3 className="font-semibold text-organicText">
                          {lang === 'tr' ? 'API Anahtarı' : 'API Key'}
                        </h3>
                      </div>
                      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-organicText/15 bg-white/70 px-4 py-2.5">
                        <code className="text-sm text-organicText/80">{apiKey}</code>
                        <button
                          onClick={handleRegenerateApiKey}
                          className="flex items-center gap-1.5 text-xs font-medium text-organicPrimary"
                        >
                          <RefreshCw className="h-3.5 w-3.5" />
                          {lang === 'tr' ? 'Yeniden Oluştur' : 'Regenerate'}
                        </button>
                      </div>
                    </div>

                    <div className="rounded-xl bg-organicCard p-6 shadow-sm">
                      <div className="flex items-center gap-3">
                        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-organicPrimary/10">
                          <Cpu className="h-5 w-5 text-organicPrimary" />
                        </div>
                        <div>
                          <h3 className="font-semibold text-organicText">
                            {lang === 'tr' ? 'Aktif Model' : 'Active Model'}
                          </h3>
                          <p className="mt-1 text-xs text-organicText/55">
                            xgb_model.json · v1.0 · XGBRegressor
                          </p>
                        </div>
                      </div>
                    </div>
                  </>
                )}
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  )
}

export default App
