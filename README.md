# Growsmart — Crop Recommendation & Plant Disease Detection

Growsmart is a Django web application for smart agriculture combining:
1. **Crop Recommendation** — multi-model tabular ML benchmark (`KNN`, `RandomForest`, `XGBoost`, `LightGBM`) serving the winning `RandomForest` model (`99.59%` 5-fold CV accuracy) on 7 soil/climate features (`N, P, K, temperature, humidity, ph, rainfall`).
2. **Plant Leaf Disease Detection** — lightweight **MobileNetV3-Small** exported to **ONNX Runtime** (`3.64 MB`, `2.41 ms` P50 CPU latency, `75.4 MB` peak RAM) so Django serves predictions on CPU with **no TensorFlow runtime dependency**.

---

## Model Benchmarks

### 1. Crop Recommendation (`Crop_classification.csv` — 2,200 rows, 22 classes, 5-Fold Stratified CV)

| Model | CV Accuracy | CV Macro-F1 | Fit Time | Inference (ms) | Size (KB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RandomForest** *(Saved)* | **99.59%** | **99.59%** | 0.225s | 14.83 | 1034.7 |
| XGBoost | 99.32% | 99.32% | 2.955s | 1.10 | 355.2 |
| LightGBM | 99.09% | 99.09% | 3.515s | 0.56 | 938.2 |
| KNN (`k=7` + `StandardScaler`) | 97.23% | 97.21% | 0.002s | 0.78 | 179.6 |

### 2. Plant Disease Detection (CPU, Isolated Subprocess Benchmark — 10 Warmup / 50 Runs)

| Model | Disk (MB) | Cold Load (ms) | Mean (ms) | P50 (ms) | P95 (ms) | Peak RAM / RSS (MB) | RAM Delta (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base Custom CNN (TF `.h5`) | 97.22 | 22,710.8 | 13.98 | 13.98 | 14.39 | 818.9 | +784.5 |
| Base Custom CNN (ONNX) | 32.39 | 70.9 | 2.09 | 2.06 | 2.39 | 140.2 | +105.8 |
| MobileNetV3-Small (TF `.keras`) | 9.88 | 23,923.5 | 142.63 | 142.73 | 145.11 | 755.2 | +720.9 |
| **MobileNetV3-Small (ONNX)** | **3.64** | **58.9** | **2.51** | **2.41** | **2.93** | **75.4** | **+41.0** |

- **MobileNetV3-Small Validation Accuracy:** `94.38%` (`val_loss: 0.1500`) across 15 Pepper/Potato/Tomato classes (`emmarex/plantdisease`, 20,638 images, 80/20 split).
- **TF vs ONNX Max Output Diff:** `2.265e-06` (MobileNetV3-Small), `3.576e-07` (Base CNN).
- **Production Savings (MobileNetV3-Small ONNX vs Base CNN TF):** **96.2% smaller**, **5.8× faster P50 latency**, **~385× faster cold load**, **90.8% lower peak RAM**.

---

## Project Structure

```text
Growsmart/
├── cropweb/
│   ├── views.py                        # Django views (loads joblib + ONNX session once at startup)
│   ├── urls.py                         # App routes (/, /recommend, /recomdata, /detect, /fertstore)
│   └── tests.py                        # Verification tests (ensures no TensorFlow in serving)
├── extra/disease.py                    # Disease descriptions & prevention advice
├── ml/
│   ├── train_crop_models.py            # 5-fold CV benchmark (KNN, RF, XGBoost, LightGBM)
│   ├── train_disease_mobilenetv3.py    # MobileNetV3-Small transfer learning + fine-tuning
│   └── export_disease_onnx.py          # Keras -> ONNX exporter with numerical parity check
├── benchmarks/
│   └── compare_disease_models.py       # Isolated-subprocess latency, size & Peak RSS benchmark
├── saved_model/
│   ├── best_crop_model.joblib          # Winning RandomForest crop model
│   ├── crop_benchmark.json             # Crop benchmark report
│   ├── mobilenetv3_disease.onnx        # Production MobileNetV3-Small ONNX model (3.64 MB)
│   ├── mobilenetv3_metadata.json       # Class mapping & validation metrics
│   ├── detect_using_cnn.onnx           # Base custom CNN exported to ONNX (fallback)
│   └── disease_benchmark.json          # Disease CPU latency & RAM benchmark report
├── requirements.txt                    # Lean production serving dependencies (no TensorFlow)
├── Crop_classification.csv             # 2,200-row NPK & climate crop dataset
├── disease_info.csv                    # Disease metadata
├── supplement_info.csv                 # Recommended supplements & links
└── manage.py
```

---

## Quickstart (Run Locally)

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install serving dependencies
pip install -r requirements.txt

# 3. Start Django server
python manage.py runserver 8001
```

Open in your browser:
- **Home:** `http://127.0.0.1:8001/`
- **Crop Recommendation:** `http://127.0.0.1:8001/recomdata`
- **Plant Disease Detection:** `http://127.0.0.1:8001/detect`
- **Fertilizer Store:** `http://127.0.0.1:8001/fertstore`

---

## Running Tests & Benchmarks

```bash
# Run Django tests
.venv/bin/python manage.py test cropweb

# Re-run crop model benchmark (requires xgboost, lightgbm)
.venv/bin/python ml/train_crop_models.py

# Re-train MobileNetV3-Small & export to ONNX (requires tensorflow, tf2onnx, onnx, psutil)
.venv/bin/python ml/train_disease_mobilenetv3.py \
  --data-dir data/plantdisease/PlantVillage/PlantVillage \
  --epochs 3 --fine-tune-epochs 2 --batch-size 64

.venv/bin/python ml/export_disease_onnx.py \
  --keras-model saved_model/mobilenetv3_disease.keras \
  --onnx-model saved_model/mobilenetv3_disease.onnx

# Re-run disease latency & RAM benchmark
.venv/bin/python benchmarks/compare_disease_models.py --warmup 10 --runs 50
```
