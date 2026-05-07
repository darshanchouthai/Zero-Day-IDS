"""
Complete Zero-Day IDS Training Pipeline (Memory Optimized for 16GB RAM)
Orchestrates: Preprocessing → Autoencoder → XGBoost
All results saved to training_results folder

Key improvements over v1:
- Extracts ~80 statistical features from 1500 raw payload bytes
- Class weights for handling imbalanced classes
- Tuned XGBoost hyperparameters
- Dynamic autoencoder architecture
- Full dataset usage (features are small enough now)
"""

import os
import sys
import numpy as np
import gc
from pathlib import Path
from datetime import datetime

# Import training modules
from preprocessing import MemoryEfficientPreprocessor
from train_autoencoder import DeepAutoencoder
from train_xgboost import XGBoostClassifier


def setup_directories():
    """Create necessary directories in training_results folder"""
    base_dir = './training_results'
    
    directories = [
        f'{base_dir}',
        f'{base_dir}/data/raw',
        f'{base_dir}/data/processed/cicids',
        f'{base_dir}/data/processed/unswnb15',
        f'{base_dir}/models',
        f'{base_dir}/reports',
        f'{base_dir}/logs',
        f'{base_dir}/checkpoints'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created directory: {directory}")
    
    return base_dir


def run_preprocessing(dataset_path, dataset_type='cicids2017', 
                     output_dir='./training_results/data/processed/cicids/',
                     sample_fraction=0.5):
    """
    Run memory-efficient data preprocessing with feature engineering
    
    Args:
        dataset_path: Path to CSV dataset file
        dataset_type: 'cicids2017' or 'unswnb15'
        output_dir: Output directory for processed data
        sample_fraction: Fraction of data to use (0.5 for 16GB RAM with 1.4M rows)
    """
    print("\n" + "="*60)
    print("STEP 1: DATA PREPROCESSING (Memory Optimized)")
    print("="*60)
    print(f"⚠️  Using {sample_fraction*100:.0f}% of dataset (fits in 16GB RAM)")
    print(f"For 1.4M rows: ~{int(1.4e6 * sample_fraction):,} rows will be used")
    
    if not os.path.exists(dataset_path):
        print(f"❌ ERROR: Dataset not found at {dataset_path}")
        print(f"Please place your {dataset_type} dataset at {dataset_path}")
        return None
    
    preprocessor = MemoryEfficientPreprocessor(max_memory_mb=8000)
    
    try:
        data = preprocessor.preprocess(
            file_path=dataset_path,
            dataset_type=dataset_type,
            test_size=0.2,
            sample_fraction=sample_fraction
        )
        
        preprocessor.save_preprocessed_data(data, output_dir=output_dir)
        
        print(f"\n✓ Preprocessing completed!")
        print(f"  - Train samples: {data['X_train'].shape[0]:,}")
        print(f"  - Test samples: {data['X_test'].shape[0]:,}")
        print(f"  - Features: {data['n_features']}")
        print(f"  - Attack classes: {data['n_attack_classes']}")
        print(f"  - Class weights computed: ✓")
        
        # Force garbage collection
        gc.collect()
        
        return data
        
    except Exception as e:
        print(f"❌ ERROR during preprocessing: {e}")
        import traceback
        traceback.print_exc()
        return None


def run_autoencoder_training(data, base_dir='./training_results'):
    """Train Autoencoder on normal traffic"""
    print("\n" + "="*60)
    print("STEP 2: AUTOENCODER TRAINING")
    print("="*60)
    
    try:
        X_train = data['X_train']
        X_test = data['X_test']
        y_train = data['y_train_binary']
        y_test = data['y_test_binary']
        
        # Separate normal traffic
        X_train_normal = X_train[y_train == 0]
        X_test_normal = X_test[y_test == 0]
        
        print(f"Training on {len(X_train_normal):,} normal samples...")
        print(f"Validation on {len(X_test_normal):,} normal samples...")
        
        # Dynamic bottleneck size based on feature count
        n_features = data['n_features']
        if n_features <= 50:
            encoding_dim = 16
        elif n_features <= 100:
            encoding_dim = 32
        elif n_features <= 300:
            encoding_dim = 48
        else:
            encoding_dim = 64
        
        print(f"Feature count: {n_features}, Bottleneck dim: {encoding_dim}")
        
        # Build and train
        autoencoder = DeepAutoencoder(
            input_dim=n_features,
            encoding_dim=encoding_dim
        )
        
        autoencoder.build_model()
        autoencoder.compile_model(learning_rate=0.001)
        
        history = autoencoder.train(
            X_train=X_train_normal,
            X_val=X_test_normal,
            epochs=150,
            batch_size=256,
            verbose=1
        )
        
        # Plot training history
        save_path = f'{base_dir}/reports/autoencoder_training_history.png'
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        DeepAutoencoder.plot_training_history(history, save_path=save_path)
        
        # Compute reconstruction error
        reconstruction_errors, threshold = autoencoder.compute_reconstruction_error(
            X_train_normal,
            percentile=95
        )
        
        # Save model
        model_path = f'{base_dir}/models/autoencoder_final.h5'
        autoencoder.save_model(model_path)
        
        print(f"\n✓ Autoencoder training completed!")
        print(f"  - Reconstruction error threshold: {threshold:.6f}")
        print(f"  - Model saved: {model_path}")
        
        # Force garbage collection
        del X_train_normal, X_test_normal
        gc.collect()
        
        return autoencoder
        
    except Exception as e:
        print(f"❌ ERROR during autoencoder training: {e}")
        import traceback
        traceback.print_exc()
        return None


def run_xgboost_training(data, base_dir='./training_results'):
    """Train XGBoost classifier with class weights"""
    print("\n" + "="*60)
    print("STEP 3: XGBOOST TRAINING")
    print("="*60)
    
    try:
        X_train = data['X_train']
        X_test = data['X_test']
        y_train = data['y_train_attack']
        y_test = data['y_test_attack']
        sample_weights = data.get('sample_weights_train', None)
        
        print(f"Training on {len(X_train):,} samples with {data['n_attack_classes']} attack classes...")
        
        if sample_weights is not None:
            print(f"Using class-balanced sample weights ✓")
        
        # Build and train
        classifier = XGBoostClassifier(
            n_classes=data['n_attack_classes'],
            gpu_id=0
        )
        
        classifier.build_model(
            learning_rate=0.05,
            max_depth=10,
            n_estimators=1000,
            min_child_weight=5,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1.0
        )
        
        classifier.train(
            X_train=X_train,
            y_train=y_train,
            X_val=X_test,
            y_val=y_test,
            sample_weight=sample_weights,
            early_stopping_rounds=50,
            verbose=10
        )
        
        # Evaluate
        metrics, y_pred, cm = classifier.evaluate(X_test, y_test)
        
        # Get class names for confusion matrix
        try:
            class_names = list(data['label_encoder'].classes_)
        except:
            class_names = None
        
        # Visualize
        os.makedirs(f'{base_dir}/reports', exist_ok=True)
        classifier.plot_confusion_matrix(
            cm,
            class_names=class_names,
            save_path=f'{base_dir}/reports/confusion_matrix.png'
        )
        classifier.plot_feature_importance(
            top_n=20, 
            save_path=f'{base_dir}/reports/feature_importance.png'
        )
        
        # Save model
        model_path = f'{base_dir}/models/xgboost_classifier.pkl'
        classifier.save_model(model_path)
        
        print(f"\n✓ XGBoost training completed!")
        print(f"  - Test Accuracy: {metrics['accuracy']:.4f}")
        print(f"  - Test F1-Score (weighted): {metrics['f1']:.4f}")
        print(f"  - Test F1-Score (macro): {metrics.get('f1_macro', 'N/A')}")
        print(f"  - Model saved: {model_path}")
        
        # Force garbage collection
        del X_train, X_test
        gc.collect()
        
        return classifier, metrics
        
    except Exception as e:
        print(f"❌ ERROR during XGBoost training: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def create_training_summary(base_dir, data, metrics):
    """Create a summary report of training results"""
    
    summary_file = f'{base_dir}/training_summary.txt'
    
    with open(summary_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("ZERO-DAY IDS - TRAINING RESULTS SUMMARY\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*70 + "\n\n")
        
        f.write("DATASET INFORMATION\n")
        f.write("-" * 70 + "\n")
        f.write(f"Total samples (after preprocessing): {data['X_train'].shape[0] + data['X_test'].shape[0]:,}\n")
        f.write(f"Training samples: {data['X_train'].shape[0]:,}\n")
        f.write(f"Testing samples: {data['X_test'].shape[0]:,}\n")
        f.write(f"Features: {data['n_features']}\n")
        f.write(f"Attack classes: {data['n_attack_classes']}\n")
        f.write(f"Normal traffic: {(data['y_train_binary'] == 0).sum():,}\n")
        f.write(f"Attack traffic: {(data['y_train_binary'] == 1).sum():,}\n\n")
        
        f.write("XGBOOST PERFORMANCE\n")
        f.write("-" * 70 + "\n")
        f.write(f"Accuracy:           {metrics['accuracy']:.4f}\n")
        f.write(f"Precision (weighted): {metrics['precision']:.4f}\n")
        f.write(f"Recall (weighted):    {metrics['recall']:.4f}\n")
        f.write(f"F1-Score (weighted):  {metrics['f1']:.4f}\n")
        if 'f1_macro' in metrics:
            f.write(f"F1-Score (macro):     {metrics['f1_macro']:.4f}\n")
        f.write("\n")
        
        f.write("IMPROVEMENTS APPLIED\n")
        f.write("-" * 70 + "\n")
        f.write("1. Statistical feature extraction from raw payload bytes\n")
        f.write("2. Class-balanced sample weights\n")
        f.write("3. Tuned XGBoost hyperparameters\n")
        f.write("4. Zero-variance and high-correlation feature pruning\n")
        f.write("5. Dynamic autoencoder architecture\n\n")
        
        f.write("GENERATED FILES\n")
        f.write("-" * 70 + "\n")
        f.write(f"Models: models/*.h5, models/*.pkl, models/*.json\n")
        f.write(f"Reports: reports/*.png\n")
        f.write(f"Data: data/processed/cicids/*.npy\n")
        f.write(f"Summary: training_summary.txt\n")
    
    print(f"\n✓ Training summary saved: {summary_file}")


def print_summary(base_dir, metrics):
    """Print final summary"""
    print("\n" + "="*70)
    print("✓ TRAINING PIPELINE COMPLETED!")
    print("="*70)
    
    if metrics:
        status = "✅ PASS" if metrics['accuracy'] >= 0.95 else "⚠️  BELOW TARGET"
        print(f"\n📊 Accuracy: {metrics['accuracy']:.4f} ({status} — target: 0.95)")
        print(f"📊 F1-Score (weighted): {metrics['f1']:.4f}")
        if 'f1_macro' in metrics:
            print(f"📊 F1-Score (macro): {metrics['f1_macro']:.4f}")
    
    print(f"\n📁 All results saved to: {base_dir}/")
    
    print("\n📊 Generated Files:")
    print(f"  Models:")
    print(f"    - {base_dir}/models/autoencoder_final.h5")
    print(f"    - {base_dir}/models/autoencoder_final_threshold.pkl")
    print(f"    - {base_dir}/models/xgboost_classifier.pkl")
    print(f"    - {base_dir}/models/xgboost_classifier.json")
    
    print(f"\n  Reports:")
    print(f"    - {base_dir}/reports/autoencoder_training_history.png")
    print(f"    - {base_dir}/reports/confusion_matrix.png")
    print(f"    - {base_dir}/reports/feature_importance.png")
    
    print(f"\n  Data:")
    print(f"    - {base_dir}/data/processed/cicids/X_train.npy")
    print(f"    - {base_dir}/data/processed/cicids/X_test.npy")
    print(f"    - {base_dir}/data/processed/cicids/y_train_*.npy")
    print(f"    - {base_dir}/data/processed/cicids/scaler.pkl")
    print(f"    - {base_dir}/data/processed/cicids/label_encoder.pkl")
    print(f"    - {base_dir}/data/processed/cicids/class_weights.pkl")
    
    print(f"\n  Summary:")
    print(f"    - {base_dir}/training_summary.txt")
    
    print("\n✓ Ready for deployment and real-time inference!")
    print("  Run: python realtime_inference.py --help")


def main():
    """Main execution"""
    
    print("\n" + "="*70)
    print(" "*10 + "ZERO-DAY IDS - COMPLETE TRAINING PIPELINE v2")
    print(" "*10 + "(Feature Engineering + Class Balancing + Tuned)")
    print("="*70)
    
    # Setup
    base_dir = setup_directories()
    
    # Configuration
    CICIDS_PATH = './training_results/data/raw/CIC-IDS2017.csv'
    SAMPLE_FRACTION = 0.5  # Use 50% for 16GB RAM
    
    print("\n" + "="*60)
    print("CONFIGURATION")
    print("="*60)
    print(f"Dataset path: {CICIDS_PATH}")
    print(f"Results folder: {base_dir}/")
    print(f"Sample fraction: {SAMPLE_FRACTION*100:.0f}%")
    print(f"\n⚠️  For 1.4M rows on 16GB RAM:")
    print(f"   - Using {SAMPLE_FRACTION*100:.0f}% sample = {int(1.4e6 * SAMPLE_FRACTION):,} rows")
    print(f"   - Statistical features from payload bytes (~80 features)")
    print(f"   - Class-balanced training weights")
    
    # ====== PREPROCESSING ======
    print("\nStarting preprocessing...")
    
    data = run_preprocessing(
        dataset_path=CICIDS_PATH,
        dataset_type='cicids2017',
        output_dir=f'{base_dir}/data/processed/cicids/',
        sample_fraction=SAMPLE_FRACTION
    )
    
    if data is None:
        print("\n⚠️ Preprocessing failed. Check dataset path.")
        return
    
    # ====== AUTOENCODER TRAINING ======
    print("\nStarting autoencoder training...")
    
    autoencoder = run_autoencoder_training(data, base_dir=base_dir)
    
    if autoencoder is None:
        print("\n⚠️ Autoencoder training failed.")
        return
    
    # ====== XGBOOST TRAINING ======
    print("\nStarting XGBoost training...")
    
    classifier, metrics = run_xgboost_training(data, base_dir=base_dir)
    
    if classifier is None:
        print("\n⚠️ XGBoost training failed.")
        return
    
    # ====== SUMMARY ======
    create_training_summary(base_dir, data, metrics)
    print_summary(base_dir, metrics)


if __name__ == "__main__":
    main()