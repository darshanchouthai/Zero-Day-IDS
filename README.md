# Zero-Day Intrusion Detection System (IDS)
## Hybrid Deep Learning + XGBoost with CUDA GPU Support

---

## 📋 Project Overview

A production-grade Intrusion Detection System combining:
- **Deep Autoencoder** for anomaly/zero-day detection
- **XGBoost Classifier** for attack type classification
- **GPU Acceleration** (CUDA) for fast training
- **Real-time Detection** pipeline
- **React Dashboard** for visualization

---

## 🔧 Prerequisites

### System Requirements
- **GPU**: NVIDIA RTX 3050 or better (CUDA compatible)
- **CUDA**: 12.x installed
- **cuDNN**: 8.9.x installed
- **Python**: 3.10.11
- **RAM**: 16GB minimum (32GB recommended)
- **Disk**: 50GB for datasets + models

### Check Your GPU
```bash
nvidia-smi
nvcc --version
```

---

## 📦 Installation

### Step 1: Clone/Setup Project
```bash
mkdir zero-day-ids
cd zero-day-ids

# Create project structure
mkdir -p data/raw data/processed/{cicids,unswnb15}
mkdir -p models reports logs
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Using Python 3.10.11
python3.10 -m venv venv

# Activate
# On Linux/Mac:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### Step 3: Install Requirements
```bash
# Upgrade pip
pip install --upgrade pip setuptools wheel

# Install CUDA-compatible packages
pip install tensorflow==2.13.0
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2

# Install from requirements.txt
pip install -r requirements.txt

# Verify GPU support
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
python -c "import xgboost as xgb; print(xgb.__version__)"
```

### Troubleshooting GPU Installation

**If CUDA not detected:**
```bash
# Check TensorFlow GPU support
python -c "import tensorflow as tf; print(tf.test.is_built_with_cuda())"

# Install cuDNN separately
pip install nvidia-cudnn-cu12

# Set CUDA path (Linux/Mac)
export CUDA_VISIBLE_DEVICES=0
```

**XGBoost GPU not working:**
```bash
# Install with GPU support
pip install xgboost[gpu]

# Or reinstall with GPU flag
pip install --no-cache-dir xgboost==2.0.3
```

---

## 🧩 Backend & Frontend

### Backend API
The backend is implemented with Flask in `backend/app.py` and exposes a REST API for model inference.

```bash
cd backend
python -m pip install -r requirements.txt
python app.py
```

Available endpoints:
- `GET /api/status` — service and model state
- `GET /api/metadata` — feature schema and attack classes
- `POST /api/predict` — single-sample inference
- `POST /api/predict/batch` — batch inference
- `GET /api/health` — service health

### Frontend Dashboard
The frontend is a modern React/Vite app in `frontend/`.

```bash
cd frontend
npm install
npm run dev
```

The UI connects to `http://localhost:5000/api` and supports live model inference, status display, and result visualization.

---

## 📊 Dataset Preparation

### Download Datasets

1. **CIC-IDS2017**
   - Download from: https://www.unb.ca/cic/datasets/ids-2017.html
   - Extract and place in: `./data/raw/CIC-IDS2017.csv`

2. **UNSW-NB15**
   - Download from: https://www.unsw.adfa.edu.au/unsw-canberra-cyber/cybersecurity-datasets/unsw-nb15-dataset/
   - Extract and place in: `./data/raw/UNSW-NB15.csv`

### Dataset Structure
```
data/
├── raw/
│   ├── CIC-IDS2017.csv
│   └── UNSW-NB15.csv
└── processed/
    └── cicids/
        ├── X_train.npy
        ├── X_test.npy
        ├── y_train_binary.npy
        ├── y_test_binary.npy
        ├── y_train_attack.npy
        ├── y_test_attack.npy
        ├── scaler.pkl
        └── label_encoder.pkl
```

---

## 🚀 Running the Training Pipeline

### Option 1: Run Complete Pipeline (Recommended)
```bash
python train_pipeline.py
```

This will:
1. ✓ Preprocess datasets
2. ✓ Train Autoencoder (on GPU)
3. ✓ Train XGBoost (on GPU)
4. ✓ Generate reports and visualizations

### Option 2: Run Individual Steps

**Step 1: Preprocessing Only**
```bash
python -c "
from preprocessing import DataPreprocessor

preprocessor = DataPreprocessor()
data = preprocessor.preprocess('./data/raw/CIC-IDS2017.csv', dataset_type='cicids2017')
preprocessor.save_preprocessed_data(data)
"
```

**Step 2: Autoencoder Training**
```bash
python train_autoencoder.py
```

**Step 3: XGBoost Training**
```bash
python train_xgboost.py
```

---

## 📈 Training Configuration

### Autoencoder
- **Architecture**: Deep (256→128→64→32→bottleneck)
- **Epochs**: 100 (with early stopping)
- **Batch size**: 32
- **Learning rate**: 0.001
- **Optimizer**: Adam
- **Loss**: Mean Squared Error (MSE)

### XGBoost
- **N estimators**: 300
- **Max depth**: 7
- **Learning rate**: 0.1
- **GPU acceleration**: tree_method='gpu_hist'
- **Early stopping**: 30 rounds
- **Evaluation metric**: Multi-class logloss

---

## 📊 Expected Results

### Autoencoder Performance
```
Training Loss: ~0.002
Validation Loss: ~0.003
Reconstruction Error Threshold: [0.001-0.005]
```

### XGBoost Performance (CIC-IDS2017)
```
Test Accuracy: ~98-99%
Precision: ~95-97%
Recall: ~96-98%
F1-Score: ~96-98%
```

---

## 📁 Project Structure

```
zero-day-ids/
├── preprocessing.py           # Data preprocessing pipeline
├── train_autoencoder.py       # Autoencoder training
├── train_xgboost.py          # XGBoost training
├── train_pipeline.py         # Orchestration script
├── requirements.txt          # Python dependencies
├── README.md                 # This file
│
├── data/
│   ├── raw/                 # Original CSV files
│   └── processed/           # Preprocessed numpy arrays
│
├── models/                  # Trained model files
│   ├── autoencoder_final.h5
│   ├── autoencoder_final_threshold.pkl
│   └── xgboost_classifier.pkl
│
├── reports/                 # Visualizations and plots
│   ├── training_history.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── reconstruction_error_distribution.png
│
└── logs/                    # Training logs
```

---

## 🔍 Using Trained Models for Inference

### Load and Predict
```python
import numpy as np
import tensorflow as tf
import joblib

# Load models
autoencoder = tf.keras.models.load_model('./models/autoencoder_final.h5')
threshold = joblib.load('./models/autoencoder_final_threshold.pkl')
xgboost_model = joblib.load('./models/xgboost_classifier.pkl')
scaler = joblib.load('./data/processed/cicids/scaler.pkl')

# New traffic data
X_new = np.random.randn(1, 76)  # 76 features from CIC-IDS2017
X_scaled = scaler.transform(X_new)

# Anomaly detection
reconstruction_error = np.mean((autoencoder.predict(X_scaled) - X_scaled)**2)
is_anomaly = reconstruction_error > threshold

# Attack classification
if is_anomaly:
    attack_type = xgboost_model.predict(X_scaled)[0]
    print(f"Attack detected! Type: {attack_type}")
else:
    print("Normal traffic")
```

---

## 🐳 Docker Deployment

### Build Docker Image
```bash
docker build -t zero-day-ids:latest .

# With GPU support
docker run --gpus all -it zero-day-ids:latest
```

---

## 📚 Key Files Explained

### `preprocessing.py`
- Loads CIC-IDS2017 and UNSW-NB15 datasets
- Removes NaN/infinity values
- Encodes labels
- Normalizes features using StandardScaler
- Saves processed numpy arrays

### `train_autoencoder.py`
- Builds deep autoencoder with GPU support
- Trains ONLY on normal traffic
- Computes reconstruction error threshold
- Saves model and threshold

### `train_xgboost.py`
- Builds XGBoost with GPU acceleration (gpu_hist)
- Multi-class attack classification
- Generates confusion matrix and feature importance
- Saves trained classifier

### `train_pipeline.py`
- Orchestrates complete pipeline
- Handles error checking
- Generates summary report

---

## 🎯 Performance Optimization Tips

### For Faster Training
1. **Reduce dataset size** for testing
   ```python
   # In preprocessing.py, sample data
   df = df.sample(frac=0.3, random_state=42)
   ```

2. **Increase batch size** (if GPU memory allows)
   ```python
   history = autoencoder.train(
       X_train=X_train_normal,
       X_val=X_test_normal,
       batch_size=64,  # Increased from 32
       epochs=100
   )
   ```

3. **Reduce epochs** for quick testing
   ```python
   history = autoencoder.train(
       epochs=50,  # Reduced from 100
   )
   ```

### For Better GPU Utilization
```bash
# Monitor GPU usage
nvidia-smi -l 1  # Updates every 1 second

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export TF_FORCE_GPU_ALLOW_GROWTH=true
```

---

## 📝 Logging and Debugging

### Enable TensorFlow Logging
```python
import tensorflow as tf
tf.debugging.set_log_device_placement(True)
```

### Check CUDA Memory
```bash
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits -l 1
```

### Monitor Training
```bash
# Watch GPU in separate terminal
watch -n 1 nvidia-smi
```

---

## 🔗 Useful Resources

- **TensorFlow GPU Guide**: https://www.tensorflow.org/install/gpu
- **XGBoost GPU Support**: https://xgboost.readthedocs.io/en/latest/gpu/index.html
- **CUDA Installation**: https://developer.nvidia.com/cuda-downloads
- **Datasets**: 
  - CIC-IDS2017: https://www.unb.ca/cic/datasets/ids-2017.html
  - UNSW-NB15: https://www.unsw.adfa.edu.au/

---

## ❓ Troubleshooting

### TensorFlow not detecting GPU
```bash
pip uninstall tensorflow tensorflow-gpu cuda-nvcc
pip install tensorflow==2.13.0 --force-reinstall
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### XGBoost GPU error: "tree_method gpu_hist not available"
```bash
# Reinstall with GPU support
pip uninstall xgboost
pip install xgboost[gpu]
```

### Out of memory (OOM) error
```python
# Reduce batch size
batch_size = 16  # Instead of 32

# Enable memory growth
import tensorflow as tf
for gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)
```

### CUDA not found
```bash
# Check CUDA path
which nvcc
echo $CUDA_HOME

# Add to PATH if needed (Linux)
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

---

## 📧 Contact & Support

For issues or questions:
1. Check TensorFlow GPU documentation
2. Review XGBoost GPU guide
3. Check CUDA compatibility with your GPU

---

## 📄 License

This project is for educational purposes.

---

## ✅ Checklist Before Running

- [ ] Python 3.10.11 installed
- [ ] NVIDIA GPU detected (nvidia-smi works)
- [ ] CUDA 12.x installed
- [ ] Virtual environment created and activated
- [ ] All requirements installed (pip install -r requirements.txt)
- [ ] GPU support verified (see Installation section)
- [ ] Datasets downloaded to ./data/raw/
- [ ] Directories created (./models, ./reports, etc.)
- [ ] TensorFlow GPU test passed
- [ ] XGBoost GPU test passed

---

**Happy IDS Training! 🚀**
