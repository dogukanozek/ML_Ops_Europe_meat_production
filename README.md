# European Meat Production — Uçtan Uca MLOps Prototipi

Bu proje, gerçek bir üretim ortamında ihtiyaç duyulan tüm **MLOps** katmanlarını modüler ve tekrar üretilebilir biçimde göstermek amacıyla geliştirilmiş uçtan uca bir **MLOps prototipidir**.

Örnek problem olarak Avrupa ülkelerine ait aylık et üretimi ve hayvan kesim istatistiklerinden (8 ham özellik → 16 mühendislik özelliği) ilgili verinin **hangi Avrupa ülkesine (`country_iso2`, 37 sınıf)** ait olduğunu tahmin eden bir **XGBoost** çok sınıflı sınıflandırma modeli kullanılmıştır.

---

## İçindekiler

- [Mimari ve Bileşenler](#mimari-ve-bileşenler)
- [Proje Dizin Yapısı](#proje-dizin-yapısı)
- [Hızlı Başlangıç (Docker Compose)](#hızlı-başlangıç-docker-compose)
- [Servis Adresleri ve Portlar](#servis-adresleri-ve-portlar)
- [Yerel Geliştirme Kurulumu](#yerel-geliştirme-kurulumu)
- [Model Eğitimi ve MLflow Tracking](#model-eğitimi-ve-mlflow-tracking)
- [API Kullanımı](#api-kullanımı)
- [Monitoring ve Gözlemlenebilirlik](#monitoring-ve-gözlemlenebilirlik)
  - [1. Operasyonel & Canlı ML Metrikleri (Prometheus + Grafana)](#1-operasyonel--canlı-ml-metrikleri-prometheus--grafana)
  - [2. Data & Prediction Drift (Evidently AI + MLflow)](#2-data--prediction-drift-evidently-ai--mlflow)
- [Testler ve CI/CD](#testler-ve-cicd)
- [Veri Versiyonlama (DVC)](#veri-versiyonlama-dvc)
- [Prototipten Production'a (Yol Haritası)](#prototipten-productiona-yol-haritası)

---

## Mimari ve Bileşenler

```text
                           ┌─────────────────────────────────────────┐
                           │        Training & Experimentation       │
  [DVC Raw/Processed] ───▶ │  trainer (XGBoost Grid Search)          │
                           │        │                                │
                           │        ▼                                │
                           │  MLflow Tracking (7006) ◀──▶ MinIO S3   │
                           └─────────────────────────────────────────┘
                                               ▲
                                               │ (Drift Raporları & Metrikler)
                                               │
  [İstemci] ──▶ [FastAPI Inference API (8000)] ┼──▶ [SQLite Prediction Store]
                  │     │                      │            │
                  │     │ /metrics (5 sn)      │            ▼
                  │     ▼                      └─── [Evidently AI Drift Engine]
                  │  [Prometheus (9090)]               (HTML Rapor + Gauge)
                  │     ▲
                  │     │ PromQL Sorguları
                  │     │
                  └──▶ [Grafana (3000)] (Hazır ML API & Drift Dashboard)
```

| Katman | Teknoloji | Projedeki Rolü |
| :--- | :--- | :--- |
| **Veri Versiyonlama** | DVC | Ham ve işlenmiş veri setlerinin (`.dvc`) sürüm takibi |
| **Model & Feature Engineering** | XGBoost, scikit-learn, pandas | 8 ham girdiden 16 özellik üretimi ve 37 sınıflı kronolojik (`split_year=2023`) eğitim |
| **Experiment Tracking & Artifacts** | MLflow + MinIO (S3) | Grid Search denemeleri, hiperparametreler, model ve drift rapor artifact'ları |
| **Model Serving** | FastAPI + Pydantic v2 | Katı şema doğrulamalı (`extra=forbid`, `ge=0`) tekli ve toplu tahmin servisi |
| **Operasyonel Monitoring** | Prometheus + Grafana | HTTP gecikme, hata oranı, ülke tahmin dağılımı, güven skoru ve drift panelleri |
| **ML Drift Monitoring** | Evidently AI | Referans eğitim verisi vs. canlı trafik karşılaştırması (Data Drift & Prediction Drift) |
| **Konteynerizasyon & CI/CD** | Docker (Multi-stage), Compose, GitLab CI | İzole servis orkestrasyonu, otomatik lint/test ve model gömülü API imaj derleme |

---

## Proje Dizin Yapısı

```text
europe_meat_production/
├── app/                              # FastAPI servis katmanı
│   ├── api/
│   │   ├── main.py                   # Uygulama fabrikası, lifespan, middleware, hata yakalayıcılar
│   │   └── routes.py                 # /health, /model-info, /predict, /predict/batch
│   ├── core/config.py                # Pydantic Settings ile ortam değişkeni yönetimi
│   ├── models/schemas.py             # Katı Pydantic v2 giriş/çıkış şemaları
│   └── utils/
│       ├── model_loader.py           # Model, LabelEncoder ve metadata yükleyici
│       └── preprocessor.py           # 8 ham girdiden 16 özellik üreten dönüştürücü
├── ml/                               # Makine öğrenmesi katmanı
│   ├── data/                         # DVC ile takip edilen raw & processed veri setleri
│   ├── features/preprocessing.py     # Veri temizleme ve özellik mühendisliği
│   ├── models/                       # Eğitilmiş model (.joblib), encoder ve trial metadata
│   ├── training/train.py             # ModelTrainer (kronolojik split, eğitim, MLflow loglama)
│   └── pipelines/training_pipeline.py# Otomatik Grid Search ve en iyi model seçimi
├── monitoring/                       # Modüler gözlemlenebilirlik paketi
│   ├── metrics.py                    # Özel Prometheus metrik tanımları (`emp_*`)
│   ├── instrumentation.py            # FastAPI /metrics bağlantısı ve helper fonksiyonlar
│   ├── evidently/                    # Evidently AI drift paketi
│   │   ├── store.py                  # Asenkron SQLite tahmin kayıt deposu
│   │   ├── reference.py              # Kronolojik eğitim referans verisi yükleyici
│   │   ├── detector.py               # Evidently DataDriftPreset motoru & HTML rapor üretici
│   │   ├── mlflow_logger.py          # Drift metrik ve HTML raporunu MLflow'a loglama
│   │   └── router.py                 # /monitoring/drift/* FastAPI uç noktaları
│   ├── prometheus/prometheus.yml     # Prometheus scrape konfigürasyonu
│   └── grafana/                      # Otomatik datasource ve hazır ML dashboard provisioning
├── infra/docker/Dockerfile           # Multi-target Dockerfile (`api`, `mlflow`, `trainer`)
├── docker-compose.yml                # Tüm MLOps yığınının orkestrasyonu
├── tests/                            # Unit, integration, API, metrics ve drift testleri
├── .gitlab-ci.yml                    # GitLab CI/CD pipeline (lint → test → build)
└── requirements.txt                  # Python bağımlılıkları
```

---

## Hızlı Başlangıç (Docker Compose)

Tüm MLOps yığınını (MinIO, MLflow, FastAPI, Prometheus, Grafana) tek komutla ayağa kaldırabilirsin:

```bash
docker compose up --build -d
```

Servislerin durumunu kontrol etmek için:

```bash
docker compose ps
```

Durdurmak için:

```bash
docker compose down
```

*(Kalıcı volume'ları da silmek istersen `docker compose down -v` kullanabilirsin.)*

---

## Servis Adresleri ve Portlar

| Servis | Adres | Açıklama / Varsayılan Giriş |
| :--- | :--- | :--- |
| **FastAPI Swagger UI** | `http://localhost:8000/docs` | İnteraktif API dokümantasyonu ve test arayüzü |
| **FastAPI Metrics** | `http://localhost:8000/metrics` | Prometheus formatında canlı metrikler |
| **Evidently HTML Raporu** | `http://localhost:8000/monitoring/drift/report` | Son üretilen interaktif Data & Prediction Drift raporu |
| **MLflow UI** | `http://localhost:7006` | Eğitim denemeleri ve `Drift_Monitoring` rapor geçmişi |
| **MinIO Console** | `http://localhost:9001` | S3 uyumlu artifact deposu (`minioadmin` / `minioadmin`) |
| **Prometheus UI** | `http://localhost:9090` | Ham PromQL sorguları ve scrape hedef durumu |
| **Grafana UI** | `http://localhost:3000` | Hazır dashboard (`admin` / `admin` → *Dashboards → ML Monitoring*) |

---

## Yerel Geliştirme Kurulumu

Docker kullanmadan yerel sanal ortamda çalışmak için:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

FastAPI uygulamasını başlatmak için:

```bash
uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## Model Eğitimi ve MLflow Tracking

Eğitim pipeline'ı (`ml/pipelines/training_pipeline.py`), kronolojik ayrım (`year < 2023` eğitim, `>= 2023` test) kullanarak XGBoost hiperparametre araması yapar, her denemeyi MLflow'a iç içe (nested) run olarak kaydeder ve en iyi modeli `ml/models/` dizinine yazar.

**Docker üzerinden (önerilen — MLflow + MinIO'ya bağlı):**
```bash
docker compose --profile training run --rm trainer
```

**Yerel ortamdan çalıştırma:**
```bash
.venv/bin/python -m ml.pipelines.training_pipeline
```

---

## API Kullanımı

### 1. Sağlık ve Model Bilgisi
```bash
curl http://localhost:8000/health
curl http://localhost:8000/model-info
```

### 2. Tekli Tahmin (`POST /predict`)
Tüm sayısal değerler negatif olmayan (`>= 0`), `month` alanı `1–12` arasında olmalıdır. Tanımsız ekstra alanlar (`extra="forbid"`) HTTP `422` ile reddedilir.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "pig_meat_thousand_tonnes": 412.5,
    "bovine_meat_thousand_tonnes": 95.3,
    "poultry_meat_thousand_tonnes": 132.8,
    "sheep_meat_thousand_tonnes": 2.7,
    "pigs_slaughtered_thousand_heads": 4410.0,
    "cattle_slaughtered_thousand_heads": 285.0,
    "poultry_slaughtered_thousand_heads": 68000.0,
    "month": 10
  }'
```

### 3. Toplu Tahmin (`POST /predict/batch`)
```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {
        "pig_meat_thousand_tonnes": 412.5,
        "bovine_meat_thousand_tonnes": 95.3,
        "poultry_meat_thousand_tonnes": 132.8,
        "sheep_meat_thousand_tonnes": 2.7,
        "pigs_slaughtered_thousand_heads": 4410.0,
        "cattle_slaughtered_thousand_heads": 285.0,
        "poultry_slaughtered_thousand_heads": 68000.0,
        "month": 10
      }
    ]
  }'
```

---

## Monitoring ve Gözlemlenebilirlik

Monitoring mimarisi iki tamamlayıcı katmandan oluşur ve tüm kodlar `monitoring/` altında izole edilmiştir.

### 1. Operasyonel & Canlı ML Metrikleri (Prometheus + Grafana)

FastAPI her istekte metrikleri bellekte günceller ve `/metrics` adresinden sunar. Prometheus her **5 saniyede bir** bu uç noktayı scrape ederek zaman serisi veritabanına (TSDB) yazar; Grafana ise Prometheus'u PromQL ile sorgulayarak hazır dashboard'u çizer.

**Özel ML Metrikleri (`monitoring/metrics.py`):**
- `emp_model_loaded` *(Gauge)*: Modelin bellekte hazır olup olmadığı (`1` / `0`).
- `emp_predictions_total{country, endpoint}` *(Counter)*: Ülke ve endpoint (`single`/`batch`) bazlı tahmin sayacı.
- `emp_prediction_confidence` *(Histogram)*: Top-1 güven skoru dağılımı.
- `emp_inference_duration_seconds{endpoint}` *(Histogram)*: Preprocessing + XGBoost tahmin süresi.
- `emp_batch_size` *(Histogram)*: `/predict/batch` isteklerindeki kayıt sayısı.
- `emp_validation_errors_total` *(Counter)*: HTTP `422` doğrulama hatası sayısı.

### 2. Data & Prediction Drift (Evidently AI + MLflow)

Her `/predict` ve `/predict/batch` çağrısı, yanıt süresini etkilemeden FastAPI `BackgroundTasks` üzerinden SQLite deposuna kaydedilir (`16 feature + predicted_country + confidence + timestamp`).

**Kullanım Adımları:**
1. En az 5 tahmin isteği gönderildikten sonra drift durumunu kontrol et:
   ```bash
   curl http://localhost:8000/monitoring/drift/status
   ```
2. Evidently AI drift analizini tetikle:
   ```bash
   curl -X POST "http://localhost:8000/monitoring/drift/run?window_size=200&drift_share_threshold=0.5&log_to_mlflow=true"
   ```
3. Bu çağrı aynı anda 3 işlem yapar:
   - **Evidently HTML Raporu** üretir → `http://localhost:8000/monitoring/drift/report`
   - **Prometheus Drift Gauge'larını** günceller (`emp_data_drift_detected`, `emp_drifted_columns_count`, `emp_drifted_columns_share`, `emp_prediction_drift_score`) → Grafana'daki **Evidently Drift** panellerine yansır.
   - **MLflow'a loglar** → `http://localhost:7006` altında `Drift_Monitoring` experiment'ında metrikler, `drift_summary.json` ve HTML rapor artifact olarak saklanır.

---

## Testler ve CI/CD

### Testleri Çalıştırma
```bash
.venv/bin/pytest -v
```

Eğitilmiş model dosyalarının bulunmadığı ortamlarda (ör. CI) otomatik hafif mock model ile test çalıştırmak için:
```bash
USE_MOCK_MODEL=1 .venv/bin/pytest -v
```

**Test Kapsamı (`tests/`):**
- `tests/unit/` — Pydantic şema doğrulama ve 16 özellik mühendisliği birim testleri.
- `tests/integration/` — Model yükleme ve uçtan uca tahmin pipeline testi.
- `tests/api/` — `/health`, `/model-info`, `/predict`, `/predict/batch`, `/metrics` ve Evidently drift + MLflow loglama testleri.

### CI/CD (`.gitlab-ci.yml`)
GitLab CI pipeline'ı 3 aşamadan oluşur:
1. **`lint`:** `python -m compileall -q app tests ml` ile sözdizimi kontrolü.
2. **`test`:** Bağımlılık kurulumu ve `pytest tests/ -v` çalıştırılması.
3. **`build`:** `main` veya `feature/api` branch'lerinde model artifact'larını GitLab Package Registry'den çekip standalone `api` Docker imajını derleyerek registry'ye push eder.

---

## Veri Versiyonlama (DVC)

Ham (`ml/data/raw/european_meat_production_quickstart.csv.dvc`) ve işlenmiş (`ml/data/processed/processed_meat_production.csv.dvc`) veri setleri **DVC** ile takip edilmektedir. Remote storage yapılandırıldığında verileri çekmek için:

```bash
dvc pull
```

---

## Lisans

Bu proje **MIT Lisansı** ile lisanslanmıştır. Ayrıntılar için [LICENSE](LICENSE) dosyasına bakabilirsiniz.

*(Not: Lisans proje kaynak kodlarını kapsar; kullanılan veri seti kendi veri sağlayıcısının lisans koşullarına tabidir.)*
