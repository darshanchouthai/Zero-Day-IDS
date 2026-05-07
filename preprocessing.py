"""
Memory-Efficient Data Preprocessing for Large Datasets (1.4M+ rows)
Optimized for 16GB RAM systems

KEY CHANGE: The CIC-IDS2017 CSV has 1500 raw payload bytes + metadata.
Instead of feeding all 1500 bytes (noise), we extract ~80 statistical features
from the payload, which are far more discriminative for classification.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import joblib
import warnings
import gc
import os
from collections import Counter
warnings.filterwarnings('ignore')


def compute_entropy(byte_array):
    """Compute Shannon entropy of a byte array"""
    if len(byte_array) == 0:
        return 0.0
    counts = np.bincount(byte_array.astype(int), minlength=256)
    probs = counts / len(byte_array)
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


class MemoryEfficientPreprocessor:
    def __init__(self, dataset_name='cicids2017', max_memory_mb=8000):
        """
        Initialize with memory limits
        
        Args:
            dataset_name: 'cicids2017' or 'unswnb15'
            max_memory_mb: Maximum memory to use (default 8GB for 16GB system)
        """
        self.dataset_name = dataset_name
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.max_memory_mb = max_memory_mb
        self.class_weights = None
        self.feature_names = None
        
    def _extract_chunk_features(self, payload_data, keep_raw_n=300):
        """
        HYBRID feature extraction from a chunk of payload data.
        
        Strategy:
        - Keep first 'keep_raw_n' raw payload bytes (protocol headers + attack signatures)
        - Add ~20 statistical features computed from ALL 1500 bytes
        - Total: ~320 features (300 raw + 20 stats)
        
        This preserves the discriminative byte patterns that distinguish attack types
        while adding summary statistics for the tail portion.
        """
        features = {}
        total_bytes = payload_data.shape[1]
        
        # ============================
        # A. RAW BYTES (first N bytes)
        # ============================
        n_raw = min(keep_raw_n, total_bytes)
        for i in range(n_raw):
            features[f'byte_{i}'] = payload_data[:, i]
        
        # ============================
        # B. STATISTICAL FEATURES (from ALL 1500 bytes)
        # ============================
        # Basic stats
        features['payload_mean'] = np.mean(payload_data, axis=1)
        features['payload_std'] = np.std(payload_data, axis=1)
        features['payload_max'] = np.max(payload_data, axis=1)
        features['payload_median'] = np.median(payload_data, axis=1)
        
        # Entropy (key for encrypted vs plaintext)
        features['payload_entropy'] = np.array([compute_entropy(r) for r in payload_data])
        
        # Byte distribution ratios
        features['null_byte_ratio'] = np.sum(payload_data == 0, axis=1) / total_bytes
        features['printable_ratio'] = np.sum((payload_data >= 32) & (payload_data <= 126), axis=1) / total_bytes
        features['high_byte_ratio'] = np.sum(payload_data >= 128, axis=1) / total_bytes
        features['unique_bytes'] = np.array([len(np.unique(r)) for r in payload_data], dtype=np.float32)
        
        # Effective payload length
        features['effective_payload_len'] = np.sum(payload_data != 0, axis=1).astype(np.float32)
        
        # Byte transition rate
        diffs = np.diff(payload_data, axis=1)
        features['byte_transitions'] = np.sum(diffs != 0, axis=1).astype(np.float32) / max(total_bytes - 1, 1)
        features['mean_byte_diff'] = np.mean(np.abs(diffs), axis=1)
        del diffs
        
        # Tail statistics (bytes beyond the raw portion — summarize what we didn't keep)
        if total_bytes > n_raw:
            tail = payload_data[:, n_raw:]
            features['tail_mean'] = np.mean(tail, axis=1)
            features['tail_std'] = np.std(tail, axis=1)
            features['tail_nonzero_ratio'] = np.sum(tail != 0, axis=1).astype(np.float32) / tail.shape[1]
            features['tail_entropy'] = np.array([compute_entropy(r) for r in tail])
            del tail
        
        return features

    def extract_payload_features(self, df, keep_raw_n=300):
        """
        HYBRID feature extraction: raw bytes + statistical features.
        Processes in chunks of 50K rows to avoid memory errors on 16GB systems.
        
        Args:
            df: DataFrame with payload_byte_* columns
            keep_raw_n: Number of raw payload bytes to keep (default 300)
        """
        print("Extracting HYBRID features (raw bytes + statistics)...")
        
        payload_cols = [c for c in df.columns if c.startswith('payload_byte_')]
        payload_cols = sorted(payload_cols, key=lambda x: int(x.split('_')[-1]))
        
        if len(payload_cols) == 0:
            print("  No payload_byte columns found, skipping")
            return df
        
        print(f"  Found {len(payload_cols)} payload byte columns")
        print(f"  Keeping first {keep_raw_n} raw bytes + statistical features")
        non_payload_cols = [c for c in df.columns if not c.startswith('payload_byte_')]
        
        # Process in chunks to avoid memory error
        CHUNK_SIZE = 50000
        n_rows = len(df)
        all_feature_dfs = []
        
        for start_idx in range(0, n_rows, CHUNK_SIZE):
            end_idx = min(start_idx + CHUNK_SIZE, n_rows)
            print(f"  Processing rows {start_idx:,}-{end_idx:,} of {n_rows:,}...")
            
            # Load only this chunk of payload data
            chunk_payload = df.iloc[start_idx:end_idx][payload_cols].values.astype(np.float32)
            
            # Extract hybrid features for this chunk
            chunk_features = self._extract_chunk_features(chunk_payload, keep_raw_n=keep_raw_n)
            
            # Build DataFrame for this chunk
            chunk_df = pd.DataFrame(chunk_features, index=df.index[start_idx:end_idx])
            all_feature_dfs.append(chunk_df)
            
            # Free chunk memory
            del chunk_payload, chunk_features, chunk_df
            gc.collect()
        
        # Concatenate all chunks
        feature_df = pd.concat(all_feature_dfs, axis=0)
        del all_feature_dfs
        gc.collect()
        
        print(f"  Extracted {len(feature_df.columns)} features ({keep_raw_n} raw + {len(feature_df.columns) - keep_raw_n} stats)")
        
        # Combine with non-payload columns
        result_df = pd.concat([feature_df, df[non_payload_cols].reset_index(drop=True)], axis=1)
        
        del feature_df
        gc.collect()
        
        return result_df
        
    def load_cicids2017_chunked(self, file_path, chunksize=50000, sample_fraction=1.0):
        """
        Load CIC-IDS2017 in chunks and sample if needed
        
        Args:
            file_path: Path to CSV file
            chunksize: Rows per chunk
            sample_fraction: Fraction of data to keep (0.3 = 30%, reduces memory)
        """
        print(f"Loading CIC-IDS2017 (chunked, sample_fraction={sample_fraction})...")
        
        chunks = []
        total_rows = 0
        
        for i, chunk in enumerate(pd.read_csv(file_path, chunksize=chunksize)):
            # Handle column names
            chunk.columns = chunk.columns.str.strip()
            
            # Sample if needed (to fit in memory)
            if sample_fraction < 1.0:
                chunk = chunk.sample(frac=sample_fraction, random_state=42)
            
            chunks.append(chunk)
            total_rows += len(chunk)
            
            if (i + 1) % 5 == 0:
                print(f"  Loaded {total_rows:,} rows...")
                # Force garbage collection
                gc.collect()
        
        df = pd.concat(chunks, ignore_index=True)
        
        print(f"\nDataset shape: {df.shape}")
        print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        return df
    
    def load_unswnb15_chunked(self, file_path, chunksize=50000, sample_fraction=1.0):
        """Load UNSW-NB15 in chunks"""
        print(f"Loading UNSW-NB15 (chunked, sample_fraction={sample_fraction})...")
        
        chunks = []
        total_rows = 0
        
        for i, chunk in enumerate(pd.read_csv(file_path, chunksize=chunksize)):
            chunk.columns = chunk.columns.str.strip()
            
            if sample_fraction < 1.0:
                chunk = chunk.sample(frac=sample_fraction, random_state=42)
            
            chunks.append(chunk)
            total_rows += len(chunk)
            
            if (i + 1) % 5 == 0:
                print(f"  Loaded {total_rows:,} rows...")
                gc.collect()
        
        df = pd.concat(chunks, ignore_index=True)
        
        print(f"\nDataset shape: {df.shape}")
        print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        return df
    
    def clean_data(self, df):
        """Remove NaN, infinity values efficiently"""
        print("Cleaning data...")
        
        initial_rows = len(df)
        df = df.dropna()
        print(f"Removed {initial_rows - len(df)} rows with NaN values")
        
        # Replace infinity
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
        rows_after_inf = len(df)
        df = df.dropna()
        print(f"Removed {rows_after_inf - len(df)} rows with infinity values")
        
        # Remove duplicates
        initial_rows = len(df)
        df = df.drop_duplicates()
        print(f"Removed {initial_rows - len(df)} duplicate rows")
        
        gc.collect()
        return df
    
    def encode_labels_cicids2017(self, df):
        """Encode CIC-IDS2017 labels efficiently"""
        print("Encoding labels for CIC-IDS2017...")
        
        label_col = None
        for col in df.columns:
            if 'label' in col.lower():
                label_col = col
                break
        
        if label_col is None:
            raise ValueError("Label column not found!")
        
        print(f"Label column: {label_col}")
        print(f"Unique labels:\n{df[label_col].value_counts()}")
        
        # Binary encoding
        df['label_encoded'] = (df[label_col] != 'BENIGN').astype(np.int8)
        
        # Multi-class encoding
        df['attack_type'] = self.label_encoder.fit_transform(df[label_col]).astype(np.int8)
        
        # Drop the original label column
        df = df.drop(columns=[label_col])
        
        return df
    
    def encode_labels_unswnb15(self, df):
        """Encode UNSW-NB15 labels efficiently"""
        print("Encoding labels for UNSW-NB15...")
        
        if 'Label' in df.columns:
            df['label_encoded'] = df['Label'].astype(np.int8)
        
        if 'Attack_cat' in df.columns:
            df['attack_type'] = self.label_encoder.fit_transform(df['Attack_cat']).astype(np.int8)
        
        return df
    
    def select_features(self, df, dataset_name):
        """Select numeric features with intelligent pruning"""
        print("Selecting features...")
        
        # Drop known non-feature columns
        drop_cols = ['Flow ID', 'Source IP', 'Destination IP', 'Timestamp',
                     'Source Port', 'Destination Port', 'Flow Bytes/s',
                     'Flow Packets/s', 'Attack_cat', 'id', 'Unnamed: 0',
                     'label']  # already encoded as label_encoded
        
        existing_drop_cols = [col for col in drop_cols if col in df.columns]
        
        if existing_drop_cols:
            df = df.drop(columns=existing_drop_cols)
            print(f"Dropped {len(existing_drop_cols)} non-feature columns: {existing_drop_cols}")
        
        # Select numeric columns only
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [col for col in numeric_cols if col not in ['label_encoded', 'attack_type']]
        
        print(f"  Numeric features before pruning: {len(feature_cols)}")
        
        # Remove zero-variance features only (fast and safe)
        variances = df[feature_cols].var()
        zero_var_cols = variances[variances < 1e-10].index.tolist()
        if zero_var_cols:
            feature_cols = [c for c in feature_cols if c not in zero_var_cols]
            print(f"  Removed {len(zero_var_cols)} zero-variance features")
        
        print(f"  Final feature count: {len(feature_cols)}")
        self.feature_names = feature_cols
        
        return df[feature_cols + ['label_encoded', 'attack_type']]
    
    def compute_class_weights(self, y):
        """Compute balanced class weights for handling imbalanced classes"""
        print("Computing class weights...")
        classes = np.unique(y)
        weights = compute_class_weight('balanced', classes=classes, y=y)
        class_weight_dict = dict(zip(classes, weights))
        
        print("  Class weights:")
        for cls, w in sorted(class_weight_dict.items()):
            count = np.sum(y == cls)
            print(f"    Class {cls}: weight={w:.4f} (n={count:,})")
        
        self.class_weights = class_weight_dict
        return class_weight_dict
    
    def normalize_features(self, X_train, X_test):
        """Normalize features"""
        print("Normalizing features...")
        
        X_train_normalized = self.scaler.fit_transform(X_train)
        X_test_normalized = self.scaler.transform(X_test)
        
        print(f"Train - Mean: {X_train_normalized.mean():.4f}, Std: {X_train_normalized.std():.4f}")
        print(f"Test - Mean: {X_test_normalized.mean():.4f}, Std: {X_test_normalized.std():.4f}")
        
        return X_train_normalized.astype(np.float32), X_test_normalized.astype(np.float32)
    
    def preprocess(self, file_path, dataset_type='cicids2017', test_size=0.2, 
                   sample_fraction=0.5):
        """
        Complete preprocessing with memory optimization
        
        Args:
            file_path: Path to CSV dataset
            dataset_type: 'cicids2017' or 'unswnb15'
            test_size: Train/test split ratio
            sample_fraction: Fraction of data to keep (0.5 = 50%)
                            - Use 0.5 for 1.4M rows on 16GB RAM
                            - Use 1.0 for smaller datasets
        """
        print("\n" + "="*60)
        print(f"Memory-Efficient Preprocessing")
        print(f"Sample fraction: {sample_fraction*100:.0f}%")
        print("="*60)
        
        # Load dataset
        if dataset_type.lower() == 'cicids2017':
            df = self.load_cicids2017_chunked(file_path, sample_fraction=sample_fraction)
            
            # Check if this is a payload-byte dataset
            payload_cols = [c for c in df.columns if c.startswith('payload_byte_')]
            if len(payload_cols) > 0:
                print(f"\n⚡ Detected payload-byte format ({len(payload_cols)} payload cols)")
                print("  Extracting statistical features from raw bytes...")
                df = self.extract_payload_features(df)
                gc.collect()
                print(f"  New shape after feature extraction: {df.shape}")
            
            df = self.clean_data(df)
            df = self.encode_labels_cicids2017(df)
        elif dataset_type.lower() == 'unswnb15':
            df = self.load_unswnb15_chunked(file_path, sample_fraction=sample_fraction)
            
            # Check if this is a payload-byte dataset
            payload_cols = [c for c in df.columns if c.startswith('payload_byte_')]
            if len(payload_cols) > 0:
                print(f"\n⚡ Detected payload-byte format ({len(payload_cols)} payload cols)")
                df = self.extract_payload_features(df)
            
            df = self.clean_data(df)
            df = self.encode_labels_unswnb15(df)
        else:
            raise ValueError("Dataset type must be 'cicids2017' or 'unswnb15'")
        
        # Select features
        df = self.select_features(df, dataset_type)
        
        # Handle any remaining NaN/inf from feature extraction
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(0)
        
        # Separate features and labels
        X = df.drop(columns=['label_encoded', 'attack_type']).values
        y_binary = df['label_encoded'].values
        y_attack = df['attack_type'].values
        
        del df  # Free memory
        gc.collect()
        
        print(f"\nDataset statistics:")
        print(f"Total samples: {len(X)}")
        print(f"Features: {X.shape[1]}")
        print(f"Normal traffic: {(y_binary == 0).sum()}")
        print(f"Attack traffic: {(y_binary == 1).sum()}")
        
        # Compute class weights BEFORE splitting
        class_weights = self.compute_class_weights(y_attack)
        
        # Split data (stratify by attack type for balanced classes in train/test)
        X_train, X_test, y_train_binary, y_test_binary, y_train_attack, y_test_attack = train_test_split(
            X, y_binary, y_attack, test_size=test_size, random_state=42, stratify=y_attack
        )
        
        print(f"\nTrain set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        
        # Normalize
        X_train_normalized, X_test_normalized = self.normalize_features(X_train, X_test)
        
        # Compute sample weights for training
        sample_weights_train = np.array([class_weights[y] for y in y_train_attack]).astype(np.float32)
        sample_weights_test = np.array([class_weights[y] for y in y_test_attack]).astype(np.float32)
        
        return {
            'X_train': X_train_normalized,
            'X_test': X_test_normalized,
            'y_train_binary': y_train_binary.astype(np.int8),
            'y_test_binary': y_test_binary.astype(np.int8),
            'y_train_attack': y_train_attack.astype(np.int8),
            'y_test_attack': y_test_attack.astype(np.int8),
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'n_features': X_train_normalized.shape[1],
            'n_attack_classes': len(np.unique(y_attack)),
            'class_weights': class_weights,
            'sample_weights_train': sample_weights_train,
            'sample_weights_test': sample_weights_test,
            'feature_names': self.feature_names
        }
    
    def save_preprocessed_data(self, data, output_dir='./training_results/data/processed/'):
        """Save preprocessed data efficiently"""
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\nSaving preprocessed data to {output_dir}...")
        
        # Save numpy arrays
        np.save(f'{output_dir}X_train.npy', data['X_train'])
        np.save(f'{output_dir}X_test.npy', data['X_test'])
        np.save(f'{output_dir}y_train_binary.npy', data['y_train_binary'])
        np.save(f'{output_dir}y_test_binary.npy', data['y_test_binary'])
        np.save(f'{output_dir}y_train_attack.npy', data['y_train_attack'])
        np.save(f'{output_dir}y_test_attack.npy', data['y_test_attack'])
        np.save(f'{output_dir}sample_weights_train.npy', data['sample_weights_train'])
        
        # Save scaler, encoder, class weights, and feature names
        joblib.dump(data['scaler'], f'{output_dir}scaler.pkl')
        joblib.dump(data['label_encoder'], f'{output_dir}label_encoder.pkl')
        joblib.dump(data['class_weights'], f'{output_dir}class_weights.pkl')
        joblib.dump(data.get('feature_names', None), f'{output_dir}feature_names.pkl')
        
        print(f"✓ Data saved successfully!")
        
        # Print file sizes
        total_size = 0
        for file in sorted(os.listdir(output_dir)):
            file_path = os.path.join(output_dir, file)
            if os.path.isfile(file_path):
                size_mb = os.path.getsize(file_path) / 1024 / 1024
                print(f"  {file}: {size_mb:.2f} MB")
                total_size += size_mb
        
        print(f"  Total: {total_size:.2f} MB")


if __name__ == "__main__":
    preprocessor = MemoryEfficientPreprocessor()
    
    print("\n" + "="*60)
    print("Memory-Efficient Preprocessing for Large Datasets")
    print("="*60)
    
    # For 1.4M rows on 16GB RAM: use sample_fraction=0.5
    data = preprocessor.preprocess(
        file_path='./datasets/CIC-IDS2017.csv',
        dataset_type='cicids2017',
        sample_fraction=0.5  # Use 50% of data (700K rows)
    )
    
    preprocessor.save_preprocessed_data(
        data, 
        output_dir='./training_results/data/processed/cicids/'
    )