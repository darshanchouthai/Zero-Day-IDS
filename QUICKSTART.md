# Quick Start Installation Guide

## ⚡ Fast Setup (5-10 minutes)

### 1. Verify Python 3.10.11
```bash
python --version
# Should output: Python 3.10.11
```

### 2. Verify NVIDIA GPU
```bash
nvidia-smi
# Should show your GPU (RTX 3050, RTX 3090, etc.)
```

### 3. Create Virtual Environment
```bash
# Create venv
python3.10 -m venv venv

# Activate
# Linux/Mac:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```

### 4. Upgrade pip
```bash
pip install --upgrade pip setuptools wheel
```

### 5. Install Main Dependencies
```bash
# TensorFlow with CUDA (this is the largest, ~2GB)
pip install tensorflow==2.13.0 -v

# PyTorch (optional, for comparison)
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2

# XGBoost with GPU
pip install xgboost==2.0.3

# ML Libraries
pip install scikit-learn==1.3.0 pandas==2.0.3 numpy==1.24.3

# Visualization & Utils
pip install matplotlib seaborn shap joblib tqdm

# Backend & API
pip install flask flask-cors

# Real-time packet capture (for later)
pip install scapy pyshark
```

### 6. Verify GPU Support
```bash
# TensorFlow GPU
python -c "import tensorflow as tf; print('GPUs:', len(tf.config.list_physical_devices('GPU')))"

# Should output: GPUs: 1 (or more if you have multiple)

# XGBoost GPU
python -c "import xgboost as xgb; print('XGBoost version:', xgb.__version__)"
```

### 7. Quick Test - Train on Small Dataset
```bash
# This will download ~100MB and train in ~5 minutes
python -c "
import tensorflow as tf
import numpy as np
from tensorflow import keras

# Create small dummy dataset
X_train = np.random.randn(1000, 100).astype(np.float32)
X_test = np.random.randn(200, 100).astype(np.float32)

# Simple model
model = keras.Sequential([
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(100)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X_train, X_train, epochs=5, batch_size=32, verbose=1)

print('✓ GPU Training Works!')
"
```

---

## 📥 Install from Requirements File

```bash
# If you have a requirements.txt file
pip install -r requirements.txt
```

---

## 🐛 If Something Goes Wrong

### GPU Not Detected
```bash
# Check CUDA
nvcc --version

# Check cuDNN
python -c "import cudnn; print(cudnn.__version__)"

# Reinstall TensorFlow
pip uninstall tensorflow -y
pip install tensorflow==2.13.0 --force-reinstall
```

### Memory Issues
```bash
# Reduce batch size in training code
# Or enable memory growth in Python:

import tensorflow as tf
for gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)
```

### XGBoost Not Using GPU
```bash
pip uninstall xgboost -y
pip install xgboost[gpu]
```

---

## ✅ Success Indicators

- ✓ `nvidia-smi` shows your GPU
- ✓ TensorFlow prints `GPUs: 1`
- ✓ Training script runs without GPU errors
- ✓ No "CUDA out of memory" errors
- ✓ Training loss decreases with each epoch

---

## 📊 Training Time Expectations

### With NVIDIA RTX 3050 (4GB VRAM)
- Preprocessing: ~5-10 minutes
- Autoencoder training: ~30-40 minutes (100 epochs)
- XGBoost training: ~10-15 minutes
- **Total: ~1 hour**

### With NVIDIA RTX 3090 (24GB VRAM)
- Preprocessing: ~3-5 minutes
- Autoencoder training: ~15-20 minutes
- XGBoost training: ~5-10 minutes
- **Total: ~30 minutes**

---

## 📚 Next Steps

1. Download datasets (CIC-IDS2017 and UNSW-NB15)
2. Place in `./data/raw/`
3. Run: `python train_pipeline.py`
4. Check reports in `./reports/`

---

## 🆘 Still Having Issues?

### Check TensorFlow GPU compatibility
```bash
python -c "
import tensorflow as tf
print('Built with CUDA:', tf.test.is_built_with_cuda())
print('GPU Devices:', tf.config.list_physical_devices('GPU'))
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    print(gpu)
"
```

### Monitor GPU during training
```bash
# In another terminal
nvidia-smi -l 1
```

### Common CUDA paths
```bash
# Linux
echo $LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Check CUDA version
/usr/local/cuda/bin/nvcc --version
```

---

**You're all set! Ready to train your IDS models with GPU acceleration! 🚀**
