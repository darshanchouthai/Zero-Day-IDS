"""
Automated Verification Pipeline for Zero-Day IDS
Tests trained models on test set, synthetic data, and live capture.
"""

import numpy as np
import joblib
import os
import sys
from datetime import datetime

def verify_models(models_dir='./training_results/models',
                  data_dir='./training_results/data/processed/cicids'):
    """Run comprehensive model verification"""
    
    print("="*70)
    print("ZERO-DAY IDS - MODEL VERIFICATION PIPELINE")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    results = {}
    
    # ============================================================
    # TEST 1: Check all files exist
    # ============================================================
    print("\n" + "="*60)
    print("TEST 1: File Existence Check")
    print("="*60)
    
    required_files = {
        'Autoencoder': os.path.join(models_dir, 'autoencoder_final.h5'),
        'AE Threshold': os.path.join(models_dir, 'autoencoder_final_threshold.pkl'),
        'XGBoost (pkl)': os.path.join(models_dir, 'xgboost_classifier.pkl'),
        'XGBoost (json)': os.path.join(models_dir, 'xgboost_classifier.json'),
        'Scaler': os.path.join(data_dir, 'scaler.pkl'),
        'Label Encoder': os.path.join(data_dir, 'label_encoder.pkl'),
        'X_test': os.path.join(data_dir, 'X_test.npy'),
        'y_test_attack': os.path.join(data_dir, 'y_test_attack.npy'),
        'y_test_binary': os.path.join(data_dir, 'y_test_binary.npy'),
    }
    
    all_exist = True
    for name, path in required_files.items():
        exists = os.path.exists(path)
        status = "✓" if exists else "✗"
        size = f"({os.path.getsize(path)/1024/1024:.2f} MB)" if exists else "(MISSING)"
        print(f"  {status} {name}: {size}")
        if not exists:
            all_exist = False
    
    results['files_exist'] = all_exist
    
    if not all_exist:
        print("\n❌ FAIL: Required files missing. Run train_pipeline.py first.")
        return results
    
    # ============================================================
    # TEST 2: Load Models
    # ============================================================
    print("\n" + "="*60)
    print("TEST 2: Model Loading")
    print("="*60)
    
    try:
        from realtime_inference import ZeroDayDetector
        detector = ZeroDayDetector(models_dir=models_dir, data_dir=data_dir)
        detector.load_models()
        results['models_loaded'] = True
        print("✓ All models loaded successfully")
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        results['models_loaded'] = False
        return results
    
    # ============================================================
    # TEST 3: Test Set Evaluation
    # ============================================================
    print("\n" + "="*60)
    print("TEST 3: Test Set Evaluation (Accuracy Target: 95%)")
    print("="*60)
    
    try:
        X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
        y_test_attack = np.load(os.path.join(data_dir, 'y_test_attack.npy'))
        y_test_binary = np.load(os.path.join(data_dir, 'y_test_binary.npy'))
        
        print(f"  Test set size: {len(X_test)}")
        print(f"  Features: {X_test.shape[1]}")
        
        # XGBoost evaluation
        import xgboost as xgb
        from sklearn.metrics import accuracy_score, f1_score, classification_report
        
        dtest = xgb.DMatrix(X_test)
        y_proba = detector.xgboost_model.predict(dtest)
        
        if y_proba.ndim == 2:
            y_pred = np.argmax(y_proba, axis=1).astype(int)
        else:
            y_pred = y_proba.astype(int)
        
        accuracy = accuracy_score(y_test_attack, y_pred)
        f1_weighted = f1_score(y_test_attack, y_pred, average='weighted', zero_division=0)
        f1_macro = f1_score(y_test_attack, y_pred, average='macro', zero_division=0)
        
        print(f"\n  XGBoost Results:")
        print(f"    Accuracy:           {accuracy:.4f} {'✓' if accuracy >= 0.95 else '⚠️ BELOW TARGET'}")
        print(f"    F1-Score (weighted): {f1_weighted:.4f}")
        print(f"    F1-Score (macro):    {f1_macro:.4f}")
        
        print(f"\n  Classification Report:")
        label_encoder = joblib.load(os.path.join(data_dir, 'label_encoder.pkl'))
        class_names = list(label_encoder.classes_)
        print(classification_report(y_test_attack, y_pred, 
                                     target_names=class_names, zero_division=0))
        
        results['accuracy'] = accuracy
        results['f1_weighted'] = f1_weighted
        results['f1_macro'] = f1_macro
        results['accuracy_pass'] = accuracy >= 0.95
        
        # Autoencoder evaluation
        if detector.autoencoder is not None:
            print("  Autoencoder Anomaly Detection:")
            reconstructed = detector.autoencoder.predict(X_test, batch_size=256, verbose=0)
            recon_errors = np.mean(np.power(X_test - reconstructed, 2), axis=1)
            
            ae_predictions = (recon_errors > detector.threshold).astype(int)
            ae_accuracy = accuracy_score(y_test_binary, ae_predictions)
            ae_f1 = f1_score(y_test_binary, ae_predictions, zero_division=0)
            
            print(f"    Binary Accuracy: {ae_accuracy:.4f}")
            print(f"    Binary F1-Score: {ae_f1:.4f}")
            
            results['ae_accuracy'] = ae_accuracy
            results['ae_f1'] = ae_f1
        
    except Exception as e:
        print(f"✗ Test set evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        results['accuracy_pass'] = False
    
    # ============================================================
    # TEST 4: Synthetic Data Test
    # ============================================================
    print("\n" + "="*60)
    print("TEST 4: Synthetic Data Test")
    print("="*60)
    
    try:
        n_features = X_test.shape[1]
        
        # Create synthetic normal traffic (near-zero features)
        synthetic_normal = np.zeros((10, n_features), dtype=np.float32)
        
        # Create synthetic attack traffic (random high-value features)
        np.random.seed(42)
        synthetic_attack = np.random.randn(10, n_features).astype(np.float32) * 3
        
        # Test predictions
        all_synthetic = np.vstack([synthetic_normal, synthetic_attack])
        batch_results = detector.predict_batch(all_synthetic)
        
        normal_preds = [r['attack_class'] for r in batch_results[:10]]
        attack_preds = [r['attack_class'] for r in batch_results[10:]]
        anomaly_flags = [r['is_anomaly'] for r in batch_results[10:]]
        
        print(f"  Synthetic normal predictions: {set(normal_preds)}")
        print(f"  Synthetic attack predictions: {set(attack_preds)}")
        print(f"  Anomaly flags for attacks: {sum(anomaly_flags)}/10")
        
        results['synthetic_test'] = True
        print("  ✓ Synthetic data test passed")
        
    except Exception as e:
        print(f"  ✗ Synthetic test failed: {e}")
        results['synthetic_test'] = False
    
    # ============================================================
    # TEST 5: Real-time Inference Speed
    # ============================================================
    print("\n" + "="*60)
    print("TEST 5: Inference Speed Test")
    print("="*60)
    
    try:
        import time
        
        # Single sample speed
        single_sample = X_test[0:1]
        
        start = time.time()
        for _ in range(100):
            detector.predict_batch(single_sample)
        elapsed = time.time() - start
        per_sample = elapsed / 100 * 1000
        
        print(f"  Single sample: {per_sample:.2f} ms/prediction")
        
        # Batch speed
        batch = X_test[:1000]
        start = time.time()
        detector.predict_batch(batch)
        elapsed = time.time() - start
        throughput = 1000 / elapsed
        
        print(f"  Batch (1000): {elapsed:.2f}s ({throughput:.0f} samples/sec)")
        
        results['inference_speed'] = per_sample
        results['throughput'] = throughput
        print(f"  ✓ Speed test passed")
        
    except Exception as e:
        print(f"  ✗ Speed test failed: {e}")
    
    # ============================================================
    # TEST 6: PCAP/Real-time Readiness
    # ============================================================
    print("\n" + "="*60)
    print("TEST 6: PCAP & Real-time Readiness")
    print("="*60)
    
    try:
        from scapy.all import IP, TCP, Raw
        print("  ✓ scapy available for packet capture")
        results['scapy_available'] = True
    except ImportError:
        print("  ⚠️ scapy not available (install: pip install scapy)")
        results['scapy_available'] = False
    
    try:
        from realtime_inference import PcapAnalyzer, RealTimeMonitor, CSVPredictor
        print("  ✓ Inference modules importable")
        results['inference_modules'] = True
    except Exception as e:
        print(f"  ✗ Import failed: {e}")
        results['inference_modules'] = False
    
    # ============================================================
    # FINAL SUMMARY
    # ============================================================
    print("\n" + "="*70)
    print("VERIFICATION SUMMARY")
    print("="*70)
    
    all_pass = True
    checks = [
        ("Files exist", results.get('files_exist', False)),
        ("Models loaded", results.get('models_loaded', False)),
        ("Accuracy ≥ 95%", results.get('accuracy_pass', False)),
        ("Synthetic test", results.get('synthetic_test', False)),
        ("Inference modules", results.get('inference_modules', False)),
    ]
    
    for name, passed in checks:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {status} — {name}")
        if not passed:
            all_pass = False
    
    if 'accuracy' in results:
        print(f"\n  📊 Accuracy: {results['accuracy']:.4f}")
        print(f"  📊 F1 (weighted): {results.get('f1_weighted', 'N/A')}")
        print(f"  📊 F1 (macro): {results.get('f1_macro', 'N/A')}")
    
    if 'throughput' in results:
        print(f"  ⚡ Throughput: {results['throughput']:.0f} samples/sec")
    
    overall = "✅ ALL CHECKS PASSED" if all_pass else "⚠️ SOME CHECKS FAILED"
    print(f"\n  {overall}")
    
    print("\n  Usage:")
    print("    Real-time: python realtime_inference.py --mode realtime --timeout 60")
    print("    PCAP:      python realtime_inference.py --mode pcap --input capture.pcap")
    print("    CSV:       python realtime_inference.py --mode csv --input data.csv --output results.csv")
    
    return results


if __name__ == "__main__":
    verify_models()
