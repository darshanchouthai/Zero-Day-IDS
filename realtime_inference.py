"""
Real-Time & Simulated Traffic Inference Engine
Zero-Day Intrusion Detection System

Supports:
1. Real-time network capture (scapy sniffing)
2. PCAP file analysis (simulated traffic)
3. CSV batch prediction
"""

import numpy as np
import joblib
import os
import sys
import time
import argparse
from datetime import datetime
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

try:
    from scapy.all import sniff, rdpcap, IP, TCP, UDP, Raw
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False
    print("WARNING: scapy not available. Install with: pip install scapy")

try:
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    from tensorflow import keras
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


class PacketFeatureExtractor:
    """Extract features from raw packets matching the training format"""
    
    def __init__(self, payload_size=1500):
        self.payload_size = payload_size
    
    def extract_from_packet(self, pkt):
        """Extract payload bytes + metadata from a single packet"""
        features = {}
        
        # Payload bytes (pad/truncate to payload_size)
        payload = bytes(pkt[Raw].load) if pkt.haslayer(Raw) else b''
        payload_arr = np.zeros(self.payload_size, dtype=np.float32)
        for i, b in enumerate(payload[:self.payload_size]):
            payload_arr[i] = float(b)
        
        # Metadata
        features['ttl'] = float(pkt[IP].ttl) if pkt.haslayer(IP) else 0.0
        features['total_len'] = float(pkt[IP].len) if pkt.haslayer(IP) else 0.0
        features['protocol'] = float(pkt[IP].proto) if pkt.haslayer(IP) else 0.0
        features['t_delta'] = 0.0  # Will be computed in flow context
        features['payload_bytes'] = payload_arr
        
        return features
    
    def extract_statistical_features(self, payload_arr, ttl, total_len, protocol, t_delta, keep_raw_n=300):
        """
        Extract the same HYBRID features as preprocessing.py
        Matches _extract_chunk_features: first N raw bytes + statistical features
        """
        features = {}
        row = payload_arr
        total_bytes = len(row)
        
        def _entropy(arr):
            if len(arr) == 0: return 0.0
            counts = np.bincount(arr.astype(int), minlength=256)
            probs = counts / len(arr)
            probs = probs[probs > 0]
            return -np.sum(probs * np.log2(probs))
        
        # A. RAW BYTES (first N bytes)
        n_raw = min(keep_raw_n, total_bytes)
        for i in range(n_raw):
            features[f'byte_{i}'] = float(row[i])
        
        # B. STATISTICAL FEATURES (from ALL bytes)
        features['payload_mean'] = float(np.mean(row))
        features['payload_std'] = float(np.std(row))
        features['payload_max'] = float(np.max(row))
        features['payload_median'] = float(np.median(row))
        features['payload_entropy'] = _entropy(row)
        features['null_byte_ratio'] = float(np.sum(row == 0)) / total_bytes
        features['printable_ratio'] = float(np.sum((row >= 32) & (row <= 126))) / total_bytes
        features['high_byte_ratio'] = float(np.sum(row >= 128)) / total_bytes
        features['unique_bytes'] = float(len(np.unique(row)))
        features['effective_payload_len'] = float(np.sum(row != 0))
        
        diffs = np.diff(row)
        features['byte_transitions'] = float(np.sum(diffs != 0)) / max(total_bytes - 1, 1)
        features['mean_byte_diff'] = float(np.mean(np.abs(diffs)))
        
        # Tail statistics
        if total_bytes > n_raw:
            tail = row[n_raw:]
            features['tail_mean'] = float(np.mean(tail))
            features['tail_std'] = float(np.std(tail))
            features['tail_nonzero_ratio'] = float(np.sum(tail != 0)) / len(tail)
            features['tail_entropy'] = _entropy(tail)
        
        # Metadata
        features['ttl'] = ttl
        features['total_len'] = total_len
        features['protocol'] = protocol
        features['t_delta'] = t_delta
        
        return features


class ZeroDayDetector:
    """Two-stage detector: Autoencoder anomaly detection + XGBoost classification"""
    
    def __init__(self, models_dir='./training_results/models',
                 data_dir='./training_results/data/processed/cicids'):
        self.models_dir = models_dir
        self.data_dir = data_dir
        self.autoencoder = None
        self.xgboost_model = None
        self.scaler = None
        self.label_encoder = None
        self.threshold = None
        self.feature_names = None
        self.extractor = PacketFeatureExtractor()
        self.loaded = False
        
    def load_models(self):
        """Load all trained models and preprocessing artifacts"""
        print("Loading models...")
        
        # Load scaler
        scaler_path = os.path.join(self.data_dir, 'scaler.pkl')
        self.scaler = joblib.load(scaler_path)
        print(f"  ✓ Scaler loaded")
        
        # Load label encoder
        encoder_path = os.path.join(self.data_dir, 'label_encoder.pkl')
        self.label_encoder = joblib.load(encoder_path)
        print(f"  ✓ Label encoder loaded ({len(self.label_encoder.classes_)} classes)")
        
        # Load feature names
        fn_path = os.path.join(self.data_dir, 'feature_names.pkl')
        if os.path.exists(fn_path):
            self.feature_names = joblib.load(fn_path)
            print(f"  ✓ Feature names loaded ({len(self.feature_names)} features)")
        
        # Load autoencoder
        if TF_AVAILABLE:
            ae_path = os.path.join(self.models_dir, 'autoencoder_final.h5')
            if os.path.exists(ae_path):
                self.autoencoder = keras.models.load_model(ae_path)
                print(f"  ✓ Autoencoder loaded")
            
            thresh_path = os.path.join(self.models_dir, 'autoencoder_final_threshold.pkl')
            if os.path.exists(thresh_path):
                self.threshold = joblib.load(thresh_path)
                print(f"  ✓ Threshold loaded: {self.threshold:.6f}")
        
        # Load XGBoost
        import xgboost as xgb
        xgb_path = os.path.join(self.models_dir, 'xgboost_classifier.json')
        pkl_path = os.path.join(self.models_dir, 'xgboost_classifier.pkl')
        
        if os.path.exists(xgb_path):
            self.xgboost_model = xgb.Booster()
            self.xgboost_model.load_model(xgb_path)
            print(f"  ✓ XGBoost loaded (JSON)")
        elif os.path.exists(pkl_path):
            self.xgboost_model = joblib.load(pkl_path)
            print(f"  ✓ XGBoost loaded (PKL)")
        
        self.loaded = True
        print("All models loaded successfully!\n")
    
    def predict_single(self, feature_dict):
        """Predict on a single sample given a feature dictionary"""
        if not self.loaded:
            self.load_models()
        
        # Build feature vector in correct order
        if self.feature_names:
            feature_vec = np.array([feature_dict.get(f, 0.0) for f in self.feature_names], dtype=np.float32)
        else:
            feature_vec = np.array(list(feature_dict.values()), dtype=np.float32)
        
        feature_vec = feature_vec.reshape(1, -1)
        
        # Scale
        feature_vec_scaled = self.scaler.transform(feature_vec)
        
        result = {
            'is_anomaly': False,
            'reconstruction_error': None,
            'attack_class': 'BENIGN',
            'attack_class_id': 0,
            'confidence': 1.0
        }
        
        # Stage 1: Autoencoder anomaly detection
        if self.autoencoder is not None and self.threshold is not None:
            reconstructed = self.autoencoder.predict(feature_vec_scaled, verbose=0)
            recon_error = np.mean(np.power(feature_vec_scaled - reconstructed, 2))
            result['reconstruction_error'] = float(recon_error)
            result['is_anomaly'] = recon_error > self.threshold
        
        # Stage 2: XGBoost classification
        if self.xgboost_model is not None:
            import xgboost as xgb
            dmatrix = xgb.DMatrix(feature_vec_scaled)
            proba = self.xgboost_model.predict(dmatrix)
            
            if proba.ndim == 2:
                class_id = int(np.argmax(proba, axis=1)[0])
                confidence = float(proba[0, class_id])
            else:
                class_id = int(proba[0])
                confidence = 1.0
            
            result['attack_class_id'] = class_id
            result['confidence'] = confidence
            
            try:
                result['attack_class'] = self.label_encoder.inverse_transform([class_id])[0]
            except:
                result['attack_class'] = f"Class_{class_id}"
        
        return result
    
    def predict_batch(self, X):
        """Predict on a batch of scaled feature vectors"""
        if not self.loaded:
            self.load_models()
        
        results = []
        
        # Stage 1: Autoencoder
        anomaly_flags = np.zeros(len(X), dtype=bool)
        recon_errors = np.zeros(len(X))
        
        if self.autoencoder is not None and self.threshold is not None:
            reconstructed = self.autoencoder.predict(X, batch_size=256, verbose=0)
            recon_errors = np.mean(np.power(X - reconstructed, 2), axis=1)
            anomaly_flags = recon_errors > self.threshold
        
        # Stage 2: XGBoost
        import xgboost as xgb
        dmatrix = xgb.DMatrix(X)
        proba = self.xgboost_model.predict(dmatrix)
        
        if proba.ndim == 2:
            class_ids = np.argmax(proba, axis=1).astype(int)
            confidences = np.max(proba, axis=1)
        else:
            class_ids = proba.astype(int)
            confidences = np.ones(len(X))
        
        for i in range(len(X)):
            try:
                class_name = self.label_encoder.inverse_transform([class_ids[i]])[0]
            except:
                class_name = f"Class_{class_ids[i]}"
            
            results.append({
                'is_anomaly': bool(anomaly_flags[i]),
                'reconstruction_error': float(recon_errors[i]),
                'attack_class': class_name,
                'attack_class_id': int(class_ids[i]),
                'confidence': float(confidences[i])
            })
        
        return results


class RealTimeMonitor:
    """Monitor live network traffic"""
    
    def __init__(self, detector, interface=None):
        self.detector = detector
        self.interface = interface
        self.extractor = PacketFeatureExtractor()
        self.packet_count = 0
        self.alert_count = 0
        self.last_time = None
        
    def process_packet(self, pkt):
        """Process a single captured packet"""
        if not pkt.haslayer(IP):
            return
        
        self.packet_count += 1
        
        # Compute time delta
        current_time = float(pkt.time) if hasattr(pkt, 'time') else time.time()
        t_delta = current_time - self.last_time if self.last_time else 0.0
        self.last_time = current_time
        
        # Extract payload
        raw_features = self.extractor.extract_from_packet(pkt)
        
        # Extract statistical features
        stat_features = self.extractor.extract_statistical_features(
            raw_features['payload_bytes'],
            raw_features['ttl'],
            raw_features['total_len'],
            raw_features['protocol'],
            t_delta
        )
        
        # Predict
        result = self.detector.predict_single(stat_features)
        
        # Display alerts
        src = pkt[IP].src if pkt.haslayer(IP) else '?'
        dst = pkt[IP].dst if pkt.haslayer(IP) else '?'
        
        if result['attack_class'] != 'BENIGN' or result['is_anomaly']:
            self.alert_count += 1
            severity = "🔴 HIGH" if result['confidence'] > 0.8 else "🟡 MEDIUM"
            print(f"\n{severity} ALERT #{self.alert_count}")
            print(f"  Time: {datetime.now().strftime('%H:%M:%S')}")
            print(f"  {src} → {dst}")
            print(f"  Attack: {result['attack_class']} (conf: {result['confidence']:.2f})")
            print(f"  Anomaly: {result['is_anomaly']} (recon_err: {result['reconstruction_error']:.4f})")
        elif self.packet_count % 100 == 0:
            print(f"  [{self.packet_count} packets processed, {self.alert_count} alerts]", end='\r')
    
    def start(self, count=0, timeout=None):
        """Start real-time monitoring"""
        if not SCAPY_AVAILABLE:
            print("ERROR: scapy is required for real-time capture.")
            print("Install: pip install scapy")
            return
        
        print("="*60)
        print("REAL-TIME NETWORK MONITORING")
        print("="*60)
        print(f"Interface: {self.interface or 'default'}")
        print(f"Packet limit: {'unlimited' if count == 0 else count}")
        print(f"Timeout: {timeout or 'none'}")
        print("Press Ctrl+C to stop\n")
        
        try:
            sniff(
                iface=self.interface,
                prn=self.process_packet,
                count=count,
                timeout=timeout,
                store=False
            )
        except KeyboardInterrupt:
            pass
        
        print(f"\n\nMonitoring stopped.")
        print(f"Packets processed: {self.packet_count}")
        print(f"Alerts raised: {self.alert_count}")


class PcapAnalyzer:
    """Analyze PCAP files (simulated traffic)"""
    
    def __init__(self, detector):
        self.detector = detector
        self.extractor = PacketFeatureExtractor()
    
    def analyze(self, pcap_path, max_packets=None):
        """Analyze a PCAP file"""
        if not SCAPY_AVAILABLE:
            print("ERROR: scapy is required for PCAP analysis.")
            return None
        
        print("="*60)
        print("PCAP FILE ANALYSIS")
        print("="*60)
        print(f"File: {pcap_path}")
        
        if not os.path.exists(pcap_path):
            print(f"ERROR: File not found: {pcap_path}")
            return None
        
        # Read PCAP
        print("Reading packets...")
        packets = rdpcap(pcap_path)
        total = len(packets)
        print(f"Total packets: {total}")
        
        if max_packets:
            packets = packets[:max_packets]
            print(f"Analyzing first {max_packets} packets")
        
        # Process packets
        results = []
        last_time = None
        
        for i, pkt in enumerate(packets):
            if not pkt.haslayer(IP):
                continue
            
            current_time = float(pkt.time) if hasattr(pkt, 'time') else 0.0
            t_delta = current_time - last_time if last_time else 0.0
            last_time = current_time
            
            raw_features = self.extractor.extract_from_packet(pkt)
            stat_features = self.extractor.extract_statistical_features(
                raw_features['payload_bytes'],
                raw_features['ttl'],
                raw_features['total_len'],
                raw_features['protocol'],
                t_delta
            )
            
            result = self.detector.predict_single(stat_features)
            result['src'] = pkt[IP].src
            result['dst'] = pkt[IP].dst
            result['packet_num'] = i + 1
            results.append(result)
            
            if (i + 1) % 100 == 0:
                print(f"  Processed {i+1}/{len(packets)} packets...", end='\r')
        
        print(f"\nProcessed {len(results)} IP packets")
        
        # Summary
        attacks = [r for r in results if r['attack_class'] != 'BENIGN']
        anomalies = [r for r in results if r['is_anomaly']]
        
        print(f"\n{'='*60}")
        print("ANALYSIS RESULTS")
        print(f"{'='*60}")
        print(f"Total IP packets: {len(results)}")
        print(f"Benign: {len(results) - len(attacks)}")
        print(f"Attacks detected: {len(attacks)}")
        print(f"Anomalies (autoencoder): {len(anomalies)}")
        
        if attacks:
            print(f"\nAttack breakdown:")
            from collections import Counter
            attack_counts = Counter(r['attack_class'] for r in attacks)
            for attack, count in attack_counts.most_common():
                print(f"  {attack}: {count}")
        
        return results


class CSVPredictor:
    """Predict on CSV files in the same format as training data"""
    
    def __init__(self, detector):
        self.detector = detector
    
    def predict(self, csv_path, output_path=None):
        """Run predictions on a CSV file"""
        import pandas as pd
        from preprocessing import MemoryEfficientPreprocessor
        
        print("="*60)
        print("CSV BATCH PREDICTION")
        print("="*60)
        print(f"Input: {csv_path}")
        
        # Load and preprocess
        preprocessor = MemoryEfficientPreprocessor()
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        
        # Check for payload byte format
        payload_cols = [c for c in df.columns if c.startswith('payload_byte_')]
        if len(payload_cols) > 0:
            df = preprocessor.extract_payload_features(df)
        
        # Get feature columns
        if self.detector.feature_names:
            available = [f for f in self.detector.feature_names if f in df.columns]
            missing = [f for f in self.detector.feature_names if f not in df.columns]
            for m in missing:
                df[m] = 0.0
            X = df[self.detector.feature_names].values.astype(np.float32)
        else:
            drop = ['label', 'label_encoded', 'attack_type']
            feat_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in drop]
            X = df[feat_cols].values.astype(np.float32)
        
        # Handle NaN/inf
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Scale
        X_scaled = self.detector.scaler.transform(X)
        
        # Predict
        print(f"Predicting on {len(X_scaled)} samples...")
        results = self.detector.predict_batch(X_scaled)
        
        # Summary
        from collections import Counter
        class_counts = Counter(r['attack_class'] for r in results)
        anomaly_count = sum(1 for r in results if r['is_anomaly'])
        
        print(f"\nResults:")
        print(f"  Total samples: {len(results)}")
        print(f"  Anomalies: {anomaly_count}")
        print(f"  Class distribution:")
        for cls, cnt in class_counts.most_common():
            print(f"    {cls}: {cnt}")
        
        # Save results
        if output_path:
            import pandas as pd
            result_df = pd.DataFrame(results)
            result_df.to_csv(output_path, index=False)
            print(f"\nResults saved to {output_path}")
        
        return results


def main():
    parser = argparse.ArgumentParser(description='Zero-Day IDS Inference Engine')
    parser.add_argument('--mode', choices=['realtime', 'pcap', 'csv'], required=True,
                       help='Inference mode: realtime, pcap, or csv')
    parser.add_argument('--input', type=str, help='Input file path (for pcap/csv modes)')
    parser.add_argument('--output', type=str, help='Output CSV path for results')
    parser.add_argument('--interface', type=str, default=None, help='Network interface (realtime mode)')
    parser.add_argument('--timeout', type=int, default=None, help='Capture timeout in seconds')
    parser.add_argument('--max-packets', type=int, default=None, help='Max packets to process')
    parser.add_argument('--models-dir', type=str, default='./training_results/models')
    parser.add_argument('--data-dir', type=str, default='./training_results/data/processed/cicids')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = ZeroDayDetector(models_dir=args.models_dir, data_dir=args.data_dir)
    detector.load_models()
    
    if args.mode == 'realtime':
        monitor = RealTimeMonitor(detector, interface=args.interface)
        monitor.start(count=args.max_packets or 0, timeout=args.timeout)
    
    elif args.mode == 'pcap':
        if not args.input:
            print("ERROR: --input required for pcap mode")
            return
        analyzer = PcapAnalyzer(detector)
        analyzer.analyze(args.input, max_packets=args.max_packets)
    
    elif args.mode == 'csv':
        if not args.input:
            print("ERROR: --input required for csv mode")
            return
        predictor = CSVPredictor(detector)
        predictor.predict(args.input, output_path=args.output)


if __name__ == "__main__":
    main()
