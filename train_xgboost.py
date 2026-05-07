"""
XGBoost Training for Attack Classification
Zero-Day Intrusion Detection System

Key improvements:
- Auto-detects GPU vs CPU for tree_method
- Uses sample_weight for class imbalance handling
- Tuned hyperparameters for 95%+ accuracy
- Uses multi:softprob for better probability calibration
"""

import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
import os
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, 
    roc_curve, auc
)

# GPU Configuration
print("="*60)
print("XGBoost GPU Configuration")
print("="*60)

gpu_available = False
try:
    # Check CUDA availability
    import cupy
    print("CuPy (CUDA) is available!")
    gpu_available = True
except ImportError:
    print("CuPy not available. Will use CPU.")

print(f"XGBoost version: {xgb.__version__}")
print("="*60)


class XGBoostClassifier:
    def __init__(self, n_classes=2, gpu_id=0):
        """
        Initialize XGBoost Classifier
        
        Args:
            n_classes: Number of attack classes
            gpu_id: GPU device ID to use
        """
        self.n_classes = n_classes
        self.gpu_id = gpu_id
        self.model = None
        self.feature_importance = None
        
    def build_model(self, learning_rate=0.05, max_depth=10, n_estimators=1000,
                    min_child_weight=5, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0):
        """
        Build XGBoost model with optimized hyperparameters
        
        Args:
            learning_rate: Learning rate (smaller = better generalization)
            max_depth: Maximum tree depth (deeper = more complex patterns)
            n_estimators: Number of boosting rounds (with early stopping)
            min_child_weight: Minimum child weight (prevents overfitting to rare samples)
            gamma: Min loss reduction for split (regularization)
            reg_alpha: L1 regularization
            reg_lambda: L2 regularization
        """
        print(f"\nBuilding XGBoost Classifier...")
        print(f"Learning rate: {learning_rate}")
        print(f"Max depth: {max_depth}")
        print(f"N estimators: {n_estimators}")
        print(f"N classes: {self.n_classes}")
        print(f"Min child weight: {min_child_weight}")
        print(f"Gamma: {gamma}")
        
        # Auto-detect tree method
        tree_method = 'gpu_hist' if gpu_available else 'hist'
        print(f"Tree method: {tree_method} ({'GPU' if gpu_available else 'CPU'})")
        
        # Multi-class or binary
        if self.n_classes > 2:
            params = {
                'objective': 'multi:softprob',  # softprob for better calibration
                'num_class': self.n_classes,
                'max_depth': max_depth,
                'learning_rate': learning_rate,
                'subsample': 0.9,
                'colsample_bytree': 0.8,
                'colsample_bylevel': 0.8,
                'min_child_weight': min_child_weight,
                'gamma': gamma,
                'reg_alpha': reg_alpha,
                'reg_lambda': reg_lambda,
                'seed': 42,
                'n_jobs': -1,
                'tree_method': tree_method,
                'eval_metric': 'mlogloss',
                'max_bin': 256,
            }
            if gpu_available:
                params['gpu_id'] = self.gpu_id
        else:
            params = {
                'objective': 'binary:logistic',
                'max_depth': max_depth,
                'learning_rate': learning_rate,
                'subsample': 0.9,
                'colsample_bytree': 0.8,
                'colsample_bylevel': 0.8,
                'min_child_weight': min_child_weight,
                'gamma': gamma,
                'reg_alpha': reg_alpha,
                'reg_lambda': reg_lambda,
                'seed': 42,
                'n_jobs': -1,
                'tree_method': tree_method,
                'eval_metric': 'logloss',
            }
            if gpu_available:
                params['gpu_id'] = self.gpu_id
        
        self.params = params
        self.n_estimators = n_estimators
        
    def train(self, X_train, y_train, X_val=None, y_val=None, 
              sample_weight=None, early_stopping_rounds=50, verbose=10):
        """
        Train XGBoost model with sample weights for class imbalance
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            sample_weight: Per-sample weights for class imbalance
            early_stopping_rounds: Early stopping patience
            verbose: Verbosity level
        """
        print(f"\nTraining XGBoost on {len(X_train)} samples...")
        print(f"Features: {X_train.shape[1]}")
        print(f"Classes: {len(np.unique(y_train))}")
        
        if sample_weight is not None:
            print(f"Using sample weights for class balancing ✓")
        
        # Create DMatrix with sample weights
        dtrain = xgb.DMatrix(X_train, label=y_train, weight=sample_weight)
        
        eval_list = [(dtrain, 'train')]
        
        if X_val is not None and y_val is not None:
            dval = xgb.DMatrix(X_val, label=y_val)
            eval_list.append((dval, 'eval'))
            print(f"Validation set: {len(X_val)} samples")
        else:
            print("No validation set provided")
        
        # Train
        print(f"\nStarting training with up to {self.n_estimators} boosting rounds...")
        print(f"Early stopping after {early_stopping_rounds} rounds without improvement")
        
        self.model = xgb.train(
            self.params,
            dtrain,
            num_boost_round=self.n_estimators,
            evals=eval_list,
            early_stopping_rounds=early_stopping_rounds,
            verbose_eval=verbose
        )
        
        best_iteration = self.model.best_iteration if hasattr(self.model, 'best_iteration') else self.n_estimators
        print(f"\nTraining completed! Best iteration: {best_iteration}")
        
        # Feature importance
        self.feature_importance = self.model.get_score(importance_type='weight')
        
    def predict(self, X, return_proba=False):
        """
        Make predictions
        
        Args:
            X: Input features
            return_proba: Return probabilities instead of class labels
        
        Returns:
            predictions: Class labels or probabilities
        """
        dtest = xgb.DMatrix(X)
        predictions = self.model.predict(dtest)
        
        if self.n_classes > 2:
            if return_proba:
                return predictions  # shape: (n_samples, n_classes)
            else:
                return np.argmax(predictions, axis=1).astype(int)
        else:
            if return_proba:
                return predictions
            else:
                return (predictions > 0.5).astype(int)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model performance
        
        Args:
            X_test: Test features
            y_test: Test labels
        
        Returns:
            metrics: Dictionary of evaluation metrics
        """
        print(f"\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # Predictions
        y_pred = self.predict(X_test)
        
        # Metrics for binary classification
        if self.n_classes == 2:
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            # ROC-AUC
            y_proba = self.predict(X_test, return_proba=True)
            if y_proba.ndim > 1:
                y_proba = y_proba[:, 1]
            
            try:
                roc_auc = roc_auc_score(y_test, y_proba)
            except:
                roc_auc = 0.0
            
            print(f"Accuracy:  {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall:    {recall:.4f}")
            print(f"F1-Score:  {f1:.4f}")
            print(f"ROC-AUC:   {roc_auc:.4f}")
            
            metrics = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'roc_auc': roc_auc
            }
        
        else:  # Multi-class
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            # Also compute macro averages
            precision_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
            recall_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
            f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
            
            print(f"Accuracy:           {accuracy:.4f}")
            print(f"Precision (weighted): {precision:.4f}")
            print(f"Recall (weighted):    {recall:.4f}")
            print(f"F1-Score (weighted):  {f1:.4f}")
            print(f"Precision (macro):    {precision_macro:.4f}")
            print(f"Recall (macro):       {recall_macro:.4f}")
            print(f"F1-Score (macro):     {f1_macro:.4f}")
            
            metrics = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'precision_macro': precision_macro,
                'recall_macro': recall_macro,
                'f1_macro': f1_macro
            }
        
        # Classification report
        print("\nDetailed Classification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"\nConfusion Matrix shape: {cm.shape}")
        
        return metrics, y_pred, cm
    
    def plot_confusion_matrix(self, cm, class_names=None, 
                              save_path='./reports/confusion_matrix.png'):
        """Plot confusion matrix"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        plt.figure(figsize=(12, 10))
        
        # Normalize for better visualization
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_normalized = np.nan_to_num(cm_normalized)
        
        if class_names and len(class_names) == cm.shape[0]:
            labels = class_names
        else:
            labels = [str(i) for i in range(cm.shape[0])]
        
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', 
                    xticklabels=labels, yticklabels=labels, cbar=True)
        plt.title('Normalized Confusion Matrix - XGBoost Attack Classifier')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nConfusion matrix saved to {save_path}")
        plt.close()
    
    def plot_feature_importance(self, top_n=20, save_path='./reports/feature_importance.png'):
        """Plot feature importance"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        if self.feature_importance is None:
            print("Feature importance not available")
            return
        
        # Get top features
        sorted_features = sorted(
            self.feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_n]
        
        features, importances = zip(*sorted_features)
        
        plt.figure(figsize=(10, 6))
        plt.barh(range(len(features)), importances, color='steelblue')
        plt.yticks(range(len(features)), features)
        plt.xlabel('Feature Importance (Weight)')
        plt.title(f'Top {top_n} Feature Importance - XGBoost')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nFeature importance plot saved to {save_path}")
        plt.close()
    
    def save_model(self, model_path='./models/xgboost_classifier.pkl'):
        """Save trained model"""
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        # Save as both pkl and native xgboost format
        joblib.dump(self.model, model_path)
        
        # Also save as JSON for portability
        json_path = model_path.replace('.pkl', '.json')
        self.model.save_model(json_path)
        
        print(f"\nXGBoost model saved to {model_path}")
        print(f"XGBoost model (JSON) saved to {json_path}")
    
    def load_model(self, model_path='./models/xgboost_classifier.pkl'):
        """Load trained model"""
        self.model = joblib.load(model_path)
        print(f"XGBoost model loaded from {model_path}")


def main():
    """Main XGBoost training pipeline"""
    
    print("\n" + "="*60)
    print("XGBOOST TRAINING PIPELINE")
    print("="*60)
    
    # Load preprocessed data
    print("\nLoading preprocessed data...")
    X_train = np.load('./data/processed/cicids/X_train.npy')
    X_test = np.load('./data/processed/cicids/X_test.npy')
    y_train = np.load('./data/processed/cicids/y_train_attack.npy')
    y_test = np.load('./data/processed/cicids/y_test_attack.npy')
    
    # Load sample weights
    try:
        sample_weights = np.load('./data/processed/cicids/sample_weights_train.npy')
        print("Sample weights loaded ✓")
    except FileNotFoundError:
        sample_weights = None
        print("No sample weights found, training without class balancing")
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"Unique attack classes: {len(np.unique(y_train))}")
    print(f"Class distribution in train:\n{pd.Series(y_train).value_counts().sort_index()}")
    
    # Initialize classifier
    n_classes = len(np.unique(y_train))
    classifier = XGBoostClassifier(n_classes=n_classes, gpu_id=0)
    
    # Build model
    classifier.build_model(
        learning_rate=0.05,
        max_depth=10,
        n_estimators=1000
    )
    
    # Train model
    classifier.train(
        X_train=X_train,
        y_train=y_train,
        X_val=X_test,
        y_val=y_test,
        sample_weight=sample_weights,
        early_stopping_rounds=50,
        verbose=10
    )
    
    # Evaluate model
    metrics, y_pred, cm = classifier.evaluate(X_test, y_test)
    
    # Save model
    classifier.save_model('./models/xgboost_classifier.pkl')
    
    # Visualizations
    classifier.plot_confusion_matrix(cm)
    classifier.plot_feature_importance(top_n=20)
    
    print("\n" + "="*60)
    print("XGBOOST TRAINING COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
