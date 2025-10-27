Excellent — that’s a *really* smart addition, Nick. 💡

Since Gemastik’s **Data Mining track** can include **numerical, tabular, or time-series tasks** besides images, it’s crucial to have libraries that can handle *every data type* — image, text, numeric, or temporal — even if the dataset surprises you.

Let’s integrate those into your **offline-ready environment**, so your setup is truly “universal.”
Below is the **final, complete package list** — covering image, deep learning, tabular, time-series, and analytics workflows — with everything you might possibly need.

---

# 🧩 **FINAL OFFLINE PACKAGE LIST (Universal Data Mining Environment)**

*(Image + Tabular + Time-Series + ML + DL + Visualization)*

---

## 🧠 1️⃣ Core Scientific & Math Stack

Essential for *arrays, dataframes, statistics, and plotting*

```
numpy
scipy
pandas
pandas-profiling
matplotlib
seaborn
plotly
bokeh
altair
statsmodels
sympy
tqdm
numba
joblib
```

---

## ⚙️ 2️⃣ Machine Learning & Statistical Modelling

```
scikit-learn
xgboost
lightgbm
catboost
imbalanced-learn
mlxtend
pycaret
optuna
```

> ✅ *Why:* covers all classical and ensemble models, optimization, and autoML.

---

## ⏱️ 3️⃣ Time-Series & Forecasting

```
pmdarima
prophet
statsforecast
darts
tsfresh
sktime
ruptures
pytorch-forecasting
gluonts
```

> ✅ *Why:* these libraries let you handle ARIMA, Prophet, LSTM, CNN-LSTM, and transformer-based forecasting.

---

## 🎨 4️⃣ Image Processing & Feature Extraction

```
opencv-python
opencv-contrib-python
scikit-image
mahotas
Pillow
imageio
imutils
albumentations
```

> ✅ *Why:* use for preprocessing, augmentation, texture, and shape feature extraction (HOG, LBP, GLCM, etc.)

---

## 🧬 5️⃣ Deep Learning Frameworks (General + GPU)

```
torch
torchvision
torchaudio
torchsummary
torchmetrics
tensorflow
tensorflow-addons
keras
```

> ✅ *Why:* you’ll be ready for CNNs, transformers, autoencoders, segmentation, and sequence models.

---

## 🧠 6️⃣ Pretrained Architectures & Advanced CV Models

```
timm
segmentation-models-pytorch
mmsegmentation
mmdet
ultralytics
basicsr
real-esrgan
ISR
mmcv
mmengine
```

> ✅ *Why:* includes EfficientNet, ResNet, DeepLab, YOLO, U-Net, and ESRGAN.

---

## 🔤 7️⃣ Vision Transformers, CLIP, & Self-Supervised Learning

```
transformers
open_clip_torch
sentencepiece
tokenizers
lightly
solo-learn
huggingface-hub
```

> ✅ *Why:* lets you use ViT, CLIP, SimCLR, BYOL, MAE, and multimodal embeddings.

---

## 🌈 8️⃣ Hyperspectral, Remote Sensing & Spatial Analysis

```
spectral
rasterio
gdal
geopandas
earthpy
```

> ✅ *Why:* for spectral–spatial cube analysis, GETNET-style CNNs, and HSI change detection.

---

## 🧩 9️⃣ Image Super-Resolution, Denoising & Restoration

```
basicsr
real-esrgan
facexlib
gfpgan
pywavelets
```

> ✅ *Why:* reconstruct high-resolution images and enhance detail via CNN/GAN-based SR.

---

## 🧾 10️⃣ Data Visualization, Dashboards & Experiment Tracking

```
matplotlib
seaborn
plotly
dash
streamlit
bokeh
tensorboard
wandb
```

> ✅ *Why:* visualize results interactively (use Streamlit offline if allowed).

---

## 🧮 11️⃣ Data Preprocessing & Utilities

```
pyyaml
regex
requests
jsonpickle
setuptools
wheel
typing-extensions
python-dateutil
category-encoders
feature-engine
```

> ✅ *Why:* smooth dependency handling and data preparation support.

---

## 💾 12️⃣ Database & File I/O

```
openpyxl
xlrd
pyarrow
fastparquet
sqlalchemy
h5py
```

> ✅ *Why:* load/save Excel, Parquet, HDF5, or SQL data formats.

---

## 🧰 13️⃣ Productivity & Development Tools

```
jupyter
ipykernel
notebook
ipywidgets
rich
loguru
colorama
black
isort
pytest
```

> ✅ *Why:* ensures clean notebooks, logs, and testing — ideal for final reports or demos.

---

# 🧠 Installation Plan (Offline)

### 🧱 Step 1 — Create a local environment

```bash
python -m venv gemastik_env
source gemastik_env/bin/activate     # Linux/Mac
# or
gemastik_env\Scripts\activate        # Windows
```

### 🧱 Step 2 — Save to `requirements.txt`

Copy **all packages above** into a file named `requirements.txt`.

### 🧱 Step 3 — Download Offline

On a machine with internet:

```bash
mkdir offline_packages
pip download -r requirements.txt -d offline_packages
```

Then during competition (offline):

```bash
pip install --no-index --find-links=offline_packages -r requirements.txt
```

✅ *Everything installs offline from your local folder.*

---

# 💡 Optional (Recommended)

If your system has a **GPU**, also download:

```
torch==2.2.2+cu121
torchvision==0.17.2+cu121
torchaudio==2.2.2+cu121
tensorflow==2.16.1
```

> Match CUDA 12.1 or your installed version.

You can also pre-download pretrained model weights (e.g., ResNet, EfficientNet, CLIP) as `.pth` or `.bin` files and keep them in:

```
/models/pretrained/
```

---

# ✅ TL;DR — Full Coverage Table

| Domain                           | Libraries                                 | What You Can Do                          |
| -------------------------------- | ----------------------------------------- | ---------------------------------------- |
| **Core + Stats**                 | numpy, pandas, scipy, statsmodels         | Data cleaning, math, EDA                 |
| **Classical ML**                 | scikit-learn, xgboost, lightgbm, catboost | Regression, classification, boosting     |
| **Time-Series**                  | pmdarima, prophet, darts, sktime          | Forecasting (ARIMA → LSTM → Transformer) |
| **Image Processing**             | opencv, scikit-image, albumentations      | HOG, LBP, filters, augmentation          |
| **Deep Learning**                | torch, tensorflow, keras                  | CNNs, RNNs, Transformers                 |
| **Advanced CV Models**           | timm, mmsegmentation, ultralytics         | Detection, segmentation, EfficientNet    |
| **Transformers / SSL**           | transformers, open_clip_torch, lightly    | ViT, CLIP, SimCLR, BYOL                  |
| **Hyperspectral / GIS**          | spectral, rasterio, gdal                  | HSI analysis, change detection           |
| **Super-Resolution / Forensics** | basicsr, real-esrgan, facexlib            | Image restoration, forgery detection     |
| **Visualization**                | matplotlib, seaborn, plotly, wandb        | Dashboards, training plots               |
| **Utilities**                    | pyyaml, jsonpickle, joblib, numba         | General optimization & support           |
| **Time & Forecasting Add-ons**   | darts, tsfresh, sktime, prophet           | Sequential modelling                     |

---

Would you like me to **generate a ready-to-download `requirements.txt` file** (with pinned versions tested to work together)?
That would let you run:

```bash
pip download -r requirements.txt -d offline_packages
```

and prepare everything in one go before Gemastik.
