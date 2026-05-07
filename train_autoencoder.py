"""
Deep Autoencoder Training with CUDA GPU Support
For Zero-Day Intrusion Detection System

Dynamically adjusts architecture based on input feature count.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import joblib
import os

# GPU Configuration
print("="*60)
print("GPU Configuration")
print("="*60)
print(f"Num GPUs Available: {len(tf.config.list_physical_devices('GPU'))}")
print(f"GPU Devices: {tf.config.list_physical_devices('GPU')}")

# Verify CUDA
print(f"Built with CUDA: {tf.test.is_built_with_cuda()}")
print(f"GPU devices available: {tf.config.list_physical_devices('GPU')}")

if len(tf.config.list_physical_devices('GPU')) > 0:
    for gpu in tf.config.list_physical_devices('GPU'):
        print(f"GPU: {gpu}")
else:
    print("WARNING: No GPU detected! Training will be slow.")

print("="*60)


class DeepAutoencoder:
    def __init__(self, input_dim, encoding_dim=32, seed=42):
        """
        Initialize Autoencoder
        
        Args:
            input_dim: Number of input features
            encoding_dim: Dimension of bottleneck layer
            seed: Random seed for reproducibility
        """
        np.random.seed(seed)
        tf.random.set_seed(seed)
        
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.model = None
        self.encoder = None
        self.reconstruction_error_threshold = None
        
    def build_model(self):
        """Build deep autoencoder with architecture sized to input dimension"""
        print("\nBuilding Deep Autoencoder...")
        print(f"Input dimension: {self.input_dim}")
        print(f"Bottleneck dimension: {self.encoding_dim}")
        
        # Dynamic layer sizing based on input dimension
        # For ~80 features: 128 → 64 → 32 (bottleneck) → 64 → 128
        # For ~1500 features: 512 → 256 → 128 → 64 (bottleneck) → 128 → 256 → 512
        if self.input_dim <= 100:
            layer_sizes = [128, 64]
        elif self.input_dim <= 300:
            layer_sizes = [256, 128, 64]
        else:
            layer_sizes = [512, 256, 128, 64]
        
        # Encoder
        input_layer = layers.Input(shape=(self.input_dim,))
        x = input_layer
        
        for i, size in enumerate(layer_sizes):
            x = layers.Dense(size, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.2 if i < len(layer_sizes) - 1 else 0.1)(x)
        
        # Bottleneck
        x = layers.Dense(self.encoding_dim, activation='relu', name='bottleneck')(x)
        
        # Decoder (mirror of encoder)
        for i, size in enumerate(reversed(layer_sizes)):
            x = layers.Dense(size, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.1 if i == 0 else 0.2)(x)
        
        # Output layer
        x = layers.Dense(self.input_dim, activation='linear')(x)
        
        # Autoencoder model
        self.model = Model(input_layer, x)
        
        print("\nAutoencoder Architecture:")
        self.model.summary()
        
        # Encoder model (for getting bottleneck features)
        self.encoder = Model(input_layer, 
                            self.model.get_layer('bottleneck').output)
        
        return self.model
    
    def compile_model(self, learning_rate=0.001):
        """Compile model with optimizer and loss"""
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='mse',  # Mean Squared Error for reconstruction
            metrics=['mae']
        )
        
        print(f"\nCompiled with Adam optimizer (lr={learning_rate})")
    
    def train(self, X_train, X_val=None, epochs=100, batch_size=256, 
              verbose=1):
        """
        Train autoencoder on normal traffic
        
        Args:
            X_train: Training data (normal traffic only)
            X_val: Validation data
            epochs: Number of training epochs
            batch_size: Batch size for training
            verbose: Verbosity level
        """
        print(f"\nTraining Autoencoder on {len(X_train)} normal samples...")
        print(f"Batch size: {batch_size}")
        print(f"Epochs: {epochs}")
        
        # Validation data
        if X_val is None:
            X_val = X_train
            print("Using training data as validation")
        
        # Callbacks
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=7,
            min_lr=1e-6,
            verbose=1
        )
        
        checkpoint = ModelCheckpoint(
            './training_results/models/autoencoder_best.h5',
            monitor='val_loss',
            save_best_only=True,
            verbose=0
        )
        
        # Ensure checkpoint directory exists
        os.makedirs('./training_results/models', exist_ok=True)
        
        # Train
        history = self.model.fit(
            X_train, X_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_val, X_val),
            callbacks=[early_stop, reduce_lr, checkpoint],
            verbose=verbose
        )
        
        print("\nTraining completed!")
        
        return history
    
    def compute_reconstruction_error(self, X, percentile=95):
        """
        Compute reconstruction error for dataset
        
        Args:
            X: Input data
            percentile: Percentile for threshold (default 95th)
        
        Returns:
            reconstruction_errors: MSE for each sample
            threshold: Error threshold for anomaly detection
        """
        print(f"\nComputing reconstruction errors...")
        
        # Predictions
        X_pred = self.model.predict(X, batch_size=256, verbose=0)
        
        # Reconstruction error (MSE per sample)
        reconstruction_errors = np.mean(np.power(X - X_pred, 2), axis=1)
        
        # Threshold
        threshold = np.percentile(reconstruction_errors, percentile)
        
        print(f"Mean reconstruction error: {reconstruction_errors.mean():.6f}")
        print(f"Std reconstruction error: {reconstruction_errors.std():.6f}")
        print(f"Min reconstruction error: {reconstruction_errors.min():.6f}")
        print(f"Max reconstruction error: {reconstruction_errors.max():.6f}")
        print(f"{percentile}th percentile (threshold): {threshold:.6f}")
        
        self.reconstruction_error_threshold = threshold
        
        return reconstruction_errors, threshold
    
    def save_model(self, model_path='./models/autoencoder_final.h5'):
        """Save trained autoencoder"""
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        self.model.save(model_path)
        print(f"\nAutoencoder saved to {model_path}")
        
        # Save threshold
        threshold_path = model_path.replace('.h5', '_threshold.pkl')
        joblib.dump(self.reconstruction_error_threshold, threshold_path)
        print(f"Threshold saved to {threshold_path}")
    
    def load_model(self, model_path='./models/autoencoder_final.h5'):
        """Load trained autoencoder"""
        self.model = keras.models.load_model(model_path)
        print(f"Autoencoder loaded from {model_path}")
        
        # Load threshold
        threshold_path = model_path.replace('.h5', '_threshold.pkl')
        if os.path.exists(threshold_path):
            self.reconstruction_error_threshold = joblib.load(threshold_path)
            print(f"Threshold loaded from {threshold_path}")
    
    @staticmethod
    def plot_training_history(history, save_path='./reports/training_history.png'):
        """Plot training history"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        
        # Loss
        axes[0].plot(history.history['loss'], label='Train Loss')
        axes[0].plot(history.history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].set_title('Autoencoder Training Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # MAE
        axes[1].plot(history.history['mae'], label='Train MAE')
        axes[1].plot(history.history['val_mae'], label='Val MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].set_title('Autoencoder Training MAE')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nTraining plot saved to {save_path}")
        plt.close()


def main():
    """Main training pipeline"""
    
    print("\n" + "="*60)
    print("AUTOENCODER TRAINING PIPELINE")
    print("="*60)
    
    # Load preprocessed data
    print("\nLoading preprocessed data...")
    X_train = np.load('./data/processed/cicids/X_train.npy')
    X_test = np.load('./data/processed/cicids/X_test.npy')
    y_train = np.load('./data/processed/cicids/y_train_binary.npy')
    y_test = np.load('./data/processed/cicids/y_test_binary.npy')
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    
    # Separate normal traffic (label=0)
    X_train_normal = X_train[y_train == 0]
    X_test_normal = X_test[y_test == 0]
    
    print(f"\nNormal traffic samples in train: {len(X_train_normal)}")
    print(f"Normal traffic samples in test: {len(X_test_normal)}")
    
    # Initialize autoencoder
    input_dim = X_train.shape[1]
    autoencoder = DeepAutoencoder(input_dim=input_dim, encoding_dim=32)
    
    # Build and compile
    autoencoder.build_model()
    autoencoder.compile_model(learning_rate=0.001)
    
    # Train on normal traffic ONLY
    history = autoencoder.train(
        X_train=X_train_normal,
        X_val=X_test_normal,
        epochs=100,
        batch_size=256,
        verbose=1
    )
    
    # Plot training history
    DeepAutoencoder.plot_training_history(history)
    
    # Compute reconstruction error threshold
    reconstruction_errors_train, threshold = autoencoder.compute_reconstruction_error(
        X_train_normal, 
        percentile=95
    )
    
    # Save model
    autoencoder.save_model('./models/autoencoder_final.h5')
    
    # Test reconstruction error on anomalies
    print("\n" + "="*60)
    print("Testing on Attack Traffic")
    print("="*60)
    
    X_test_attacks = X_test[y_test == 1]
    print(f"Attack samples in test set: {len(X_test_attacks)}")
    
    reconstruction_errors_attacks, _ = autoencoder.compute_reconstruction_error(
        X_test_attacks, 
        percentile=95
    )
    
    # Visualize reconstruction errors
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.hist(reconstruction_errors_train, bins=50, alpha=0.7, label='Normal')
    plt.axvline(threshold, color='r', linestyle='--', label=f'Threshold ({threshold:.6f})')
    plt.xlabel('Reconstruction Error')
    plt.ylabel('Frequency')
    plt.title('Reconstruction Error Distribution (Normal Traffic)')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.hist(reconstruction_errors_attacks, bins=50, alpha=0.7, label='Attacks', color='orange')
    plt.axvline(threshold, color='r', linestyle='--', label=f'Threshold ({threshold:.6f})')
    plt.xlabel('Reconstruction Error')
    plt.ylabel('Frequency')
    plt.title('Reconstruction Error Distribution (Attack Traffic)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('./reports/reconstruction_error_distribution.png', dpi=300, bbox_inches='tight')
    print("\nReconstruction error distribution saved!")
    plt.close()
    
    print("\n" + "="*60)
    print("AUTOENCODER TRAINING COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
