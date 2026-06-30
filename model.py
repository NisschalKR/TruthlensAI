#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fake News Detection System using LSTM/BiLSTM
Simplified version without BERT to avoid compatibility issues
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Core libraries
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (Embedding, Dense, LSTM, Bidirectional, 
                                     Dropout, GlobalMaxPooling1D, SpatialDropout1D)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

# ML and evaluation
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
import joblib

# Text processing
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Visualization
import plotly.graph_objects as go
import plotly.express as px
import pickle
import os
from datetime import datetime

# Download NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Set seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration parameters"""
    # Model Parameters
    VOCAB_SIZE = 15000
    MAX_LENGTH = 200
    EMBEDDING_DIM = 128
    LSTM_UNITS = 128
    DENSE_UNITS = 64
    DROPOUT_RATE = 0.3
    
    # Training
    BATCH_SIZE = 64
    EPOCHS = 20
    LEARNING_RATE = 1e-3
    VALIDATION_SPLIT = 0.2
    
    # Paths - CORRECTED PATHS
    BASE_PATH = "C:/Users/Nisschal KR/Desktop/fake_news"
    DATA_PATH = os.path.join(BASE_PATH, "input/News _dataset/")  # Note the space
    MODEL_SAVE_PATH = os.path.join(BASE_PATH, "models/")
    REPORTS_PATH = os.path.join(BASE_PATH, "reports/")
    
    @classmethod
    def setup_directories(cls):
        """Create necessary directories"""
        for path in [cls.MODEL_SAVE_PATH, cls.DATA_PATH, cls.REPORTS_PATH]:
            os.makedirs(path, exist_ok=True)
            print(f"Created/Verified directory: {path}")

Config.setup_directories()

# ============================================================================
# TEXT PREPROCESSING
# ============================================================================

class TextPreprocessor:
    """Text preprocessing for fake news detection"""
    
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
    def clean_text(self, text):
        """Clean and preprocess text"""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def tokenize_and_lemmatize(self, text):
        """Tokenize and lemmatize text"""
        tokens = word_tokenize(text)
        # Remove stopwords and lemmatize
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens 
                 if word not in self.stop_words and len(word) > 2]
        return ' '.join(tokens)
    
    def preprocess_pipeline(self, texts):
        """Full preprocessing pipeline"""
        print("Preprocessing text...")
        cleaned_texts = [self.clean_text(text) for text in texts]
        processed_texts = [self.tokenize_and_lemmatize(text) for text in cleaned_texts]
        print(f"Preprocessed {len(processed_texts)} texts")
        return processed_texts

# ============================================================================
# DEEP LEARNING MODELS
# ============================================================================

class LSTMModel:
    """LSTM-based fake news classifier"""
    
    def __init__(self, vocab_size=Config.VOCAB_SIZE, max_length=Config.MAX_LENGTH):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.model = None
        
    def build_model(self):
        """Build LSTM model"""
        model = Sequential([
            Embedding(input_dim=self.vocab_size, 
                     output_dim=Config.EMBEDDING_DIM,
                     input_length=self.max_length),
            SpatialDropout1D(0.2),
            Bidirectional(LSTM(Config.LSTM_UNITS, return_sequences=True)),
            Dropout(Config.DROPOUT_RATE),
            LSTM(Config.LSTM_UNITS // 2),
            Dropout(Config.DROPOUT_RATE),
            Dense(Config.DENSE_UNITS, activation='relu'),
            Dropout(Config.DROPOUT_RATE / 2),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=Config.LEARNING_RATE),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(name='precision'),
                    tf.keras.metrics.Recall(name='recall')]
        )
        
        self.model = model
        return model

class BiLSTMModel:
    """BiLSTM-based fake news classifier"""
    
    def __init__(self, vocab_size=Config.VOCAB_SIZE, max_length=Config.MAX_LENGTH):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.model = None
        
    def build_model(self):
        """Build BiLSTM model"""
        model = Sequential([
            Embedding(input_dim=self.vocab_size,
                     output_dim=Config.EMBEDDING_DIM,
                     input_length=self.max_length),
            SpatialDropout1D(0.2),
            Bidirectional(LSTM(Config.LSTM_UNITS, return_sequences=True)),
            Dropout(Config.DROPOUT_RATE),
            Bidirectional(LSTM(Config.LSTM_UNITS // 2)),
            Dropout(Config.DROPOUT_RATE),
            Dense(Config.DENSE_UNITS * 2, activation='relu'),
            Dropout(Config.DROPOUT_RATE),
            Dense(Config.DENSE_UNITS, activation='relu'),
            Dropout(Config.DROPOUT_RATE / 2),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=Config.LEARNING_RATE),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(name='precision'),
                    tf.keras.metrics.Recall(name='recall')]
        )
        
        self.model = model
        return model

class HybridLSTM:
    """Hybrid model with multiple LSTM layers"""
    
    def __init__(self, vocab_size=Config.VOCAB_SIZE, max_length=Config.MAX_LENGTH):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.model = None
        
    def build_model(self):
        """Build hybrid model"""
        model = Sequential([
            Embedding(input_dim=self.vocab_size,
                     output_dim=Config.EMBEDDING_DIM,
                     input_length=self.max_length),
            SpatialDropout1D(0.3),
            Bidirectional(LSTM(256, return_sequences=True)),
            Dropout(0.4),
            Bidirectional(LSTM(128, return_sequences=True)),
            GlobalMaxPooling1D(),
            Dropout(0.4),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(name='precision'),
                    tf.keras.metrics.Recall(name='recall')]
        )
        
        self.model = model
        return model

# ============================================================================
# MODEL TRAINING AND EVALUATION
# ============================================================================

class ModelTrainer:
    """Handle model training and evaluation"""
    
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.models = {}
        self.histories = {}
        self.tokenizer = None
        
    def prepare_data(self):
        """Prepare and preprocess data"""
        print("Loading datasets...")
        
        # CORRECTED FILE PATHS
        fake_path = os.path.join(Config.DATA_PATH, "Fake.csv")
        true_path = os.path.join(Config.DATA_PATH, "True.csv")
        
        print(f"Looking for files at:")
        print(f"Fake.csv: {fake_path}")
        print(f"True.csv: {true_path}")
        
        # Check if files exist
        if not os.path.exists(fake_path):
            print(f"ERROR: File not found: {fake_path}")
            # Try alternative paths
            alternative_paths = [
                os.path.join(Config.BASE_PATH, "input/News_dataset/Fake.csv"),
                os.path.join(Config.BASE_PATH, "Fake.csv"),
                "Fake.csv"
            ]
            for path in alternative_paths:
                if os.path.exists(path):
                    fake_path = path
                    print(f"Found Fake.csv at: {fake_path}")
                    break
        
        if not os.path.exists(true_path):
            print(f"ERROR: File not found: {true_path}")
            alternative_paths = [
                os.path.join(Config.BASE_PATH, "input/News_dataset/True.csv"),
                os.path.join(Config.BASE_PATH, "True.csv"),
                "True.csv"
            ]
            for path in alternative_paths:
                if os.path.exists(path):
                    true_path = path
                    print(f"Found True.csv at: {true_path}")
                    break
        
        if not os.path.exists(fake_path) or not os.path.exists(true_path):
            raise FileNotFoundError(f"Could not find dataset files. Please check the paths.")
        
        # Load datasets
        df_fake = pd.read_csv(fake_path)
        df_true = pd.read_csv(true_path)
        
        print(f"Fake dataset shape: {df_fake.shape}")
        print(f"True dataset shape: {df_true.shape}")
        
        # Add labels
        df_fake['label'] = 1  # Fake
        df_true['label'] = 0  # Real
        
        # Combine
        df = pd.concat([df_true, df_fake], ignore_index=True)
        
        # Shuffle
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print(f"\nDataset loaded: {len(df)} samples")
        print(f"Real news: {len(df[df['label']==0])}")
        print(f"Fake news: {len(df[df['label']==1])}")
        
        # Handle missing values
        df['title'] = df['title'].fillna('')
        df['text'] = df['text'].fillna('')
        
        # Display sample data
        print("\nSample data:")
        print(df[['title', 'label']].head())
        
        # Combine text
        df['combined_text'] = df['title'] + ' ' + df['text']
        
        # Take a sample if dataset is too large (for faster testing)
        if len(df) > 10000:
            print(f"\nDataset is large ({len(df)} samples). Taking sample of 10000...")
            df = df.sample(n=10000, random_state=42).reset_index(drop=True)
        
        # Preprocess
        processed_texts = self.preprocessor.preprocess_pipeline(df['combined_text'].tolist())
        
        # Split data
        X = processed_texts
        y = df['label'].values
        
        # Split into train, validation, test
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )
        
        print(f"\nData split:")
        print(f"Training: {len(X_train)} samples")
        print(f"Validation: {len(X_val)} samples")
        print(f"Testing: {len(X_test)} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def tokenize_data(self, X_train, X_val, X_test, vocab_size=Config.VOCAB_SIZE):
        """Tokenize and pad sequences"""
        # Create tokenizer
        tokenizer = Tokenizer(num_words=vocab_size, oov_token='<OOV>')
        tokenizer.fit_on_texts(X_train)
        
        # Vocabulary info
        word_index = tokenizer.word_index
        print(f"Vocabulary size: {len(word_index)}")
        print(f"Top 10 words: {list(word_index.items())[:10]}")
        
        # Convert to sequences
        X_train_seq = tokenizer.texts_to_sequences(X_train)
        X_val_seq = tokenizer.texts_to_sequences(X_val)
        X_test_seq = tokenizer.texts_to_sequences(X_test)
        
        # Pad sequences
        X_train_pad = pad_sequences(X_train_seq, maxlen=Config.MAX_LENGTH, padding='post')
        X_val_pad = pad_sequences(X_val_seq, maxlen=Config.MAX_LENGTH, padding='post')
        X_test_pad = pad_sequences(X_test_seq, maxlen=Config.MAX_LENGTH, padding='post')
        
        print(f"\nSequence shapes:")
        print(f"Train: {X_train_pad.shape}")
        print(f"Validation: {X_val_pad.shape}")
        print(f"Test: {X_test_pad.shape}")
        
        return X_train_pad, X_val_pad, X_test_pad, tokenizer
    
    def train_model(self, model_class, model_name, X_train, y_train, X_val, y_val):
        """Train a specific model"""
        print(f"\n{'='*60}")
        print(f"TRAINING {model_name.upper()} MODEL")
        print(f"{'='*60}")
        
        # Create and build model
        model_instance = model_class()
        model = model_instance.build_model()
        
        print(f"Model summary:")
        model.summary()
        
        # Callbacks
        callbacks = [
            EarlyStopping(patience=5, monitor='val_accuracy', restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6, verbose=1),
            ModelCheckpoint(
                os.path.join(Config.MODEL_SAVE_PATH, f"{model_name}_best.h5"),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Train model
        print(f"\nStarting training...")
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=Config.EPOCHS,
            batch_size=Config.BATCH_SIZE,
            callbacks=callbacks,
            verbose=1
        )
        
        # Save model
        model.save(os.path.join(Config.MODEL_SAVE_PATH, f"{model_name}_final.h5"))
        
        # Store model instance
        model_instance.model = model
        self.models[model_name] = model_instance
        self.histories[model_name] = history
        
        return model_instance, history
    
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models"""
        print(f"\n{'='*60}")
        print("MODEL EVALUATION")
        print(f"{'='*60}")
        
        results = []
        
        for model_name, model_instance in self.models.items():
            print(f"\nEvaluating {model_name}...")
            
            # Make predictions
            y_pred_proba = model_instance.model.predict(X_test, verbose=0)
            y_pred = (y_pred_proba > 0.5).astype(int)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            # Store results
            result = {
                'Model': model_name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'Confusion_Matrix': cm
            }
            results.append(result)
            
            # Print results
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-Score: {f1:.4f}")
            print("\nClassification Report:")
            print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))
            
            # Plot confusion matrix
            self.plot_confusion_matrix(cm, model_name)
        
        return results
    
    def plot_confusion_matrix(self, cm, model_name):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Real', 'Fake'],
                   yticklabels=['Real', 'Fake'])
        plt.title(f'{model_name} - Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        save_path = os.path.join(Config.REPORTS_PATH, f"{model_name}_cm.png")
        plt.savefig(save_path, dpi=300)
        print(f"Confusion matrix saved to: {save_path}")
        plt.show()
    
    def plot_training_history(self, model_name):
        """Plot training history"""
        if model_name not in self.histories:
            return
            
        history = self.histories[model_name]
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Accuracy plot
        axes[0].plot(history.history['accuracy'], label='Train Accuracy')
        axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
        axes[0].set_title(f'{model_name} - Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Loss plot
        axes[1].plot(history.history['loss'], label='Train Loss')
        axes[1].plot(history.history['val_loss'], label='Val Loss')
        axes[1].set_title(f'{model_name} - Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(Config.REPORTS_PATH, f"{model_name}_history.png")
        plt.savefig(save_path, dpi=300)
        print(f"Training history saved to: {save_path}")
        plt.show()
    
    def create_ensemble(self, X_test, y_test):
        """Create ensemble of models"""
        print(f"\n{'='*60}")
        print("CREATING ENSEMBLE MODEL")
        print(f"{'='*60}")
        
        # Get predictions from all models
        predictions = []
        model_names = []
        
        for model_name, model_instance in self.models.items():
            y_pred = model_instance.model.predict(X_test, verbose=0)
            predictions.append(y_pred)
            model_names.append(model_name)
        
        # Average predictions
        ensemble_pred = np.mean(predictions, axis=0)
        ensemble_pred_binary = (ensemble_pred > 0.5).astype(int)
        
        # Evaluate ensemble
        accuracy = accuracy_score(y_test, ensemble_pred_binary)
        precision = precision_score(y_test, ensemble_pred_binary)
        recall = recall_score(y_test, ensemble_pred_binary)
        f1 = f1_score(y_test, ensemble_pred_binary)
        
        print(f"Ensemble Performance (Average of {len(model_names)} models):")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        # Save ensemble predictions
        ensemble_results = {
            'models': model_names,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        save_path = os.path.join(Config.MODEL_SAVE_PATH, 'ensemble_results.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump(ensemble_results, f)
        
        print(f"Ensemble results saved to: {save_path}")
        
        return ensemble_results
    
    def save_all_models(self):
        """Save all models and tokenizer"""
        print("\nSaving models and tokenizer...")
        
        # Save tokenizer
        tokenizer_path = os.path.join(Config.MODEL_SAVE_PATH, 'tokenizer.pkl')
        with open(tokenizer_path, 'wb') as f:
            pickle.dump(self.tokenizer, f)
        print(f"Tokenizer saved to: {tokenizer_path}")
        
        # Save preprocessor
        preprocessor_path = os.path.join(Config.MODEL_SAVE_PATH, 'preprocessor.pkl')
        with open(preprocessor_path, 'wb') as f:
            pickle.dump(self.preprocessor, f)
        print(f"Preprocessor saved to: {preprocessor_path}")
        
        # Save model metadata
        metadata = {
            'vocab_size': Config.VOCAB_SIZE,
            'max_length': Config.MAX_LENGTH,
            'models_trained': list(self.models.keys()),
            'embedding_dim': Config.EMBEDDING_DIM,
            'lstm_units': Config.LSTM_UNITS,
            'training_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        metadata_path = os.path.join(Config.MODEL_SAVE_PATH, 'metadata.pkl')
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        print(f"Metadata saved to: {metadata_path}")
        
        print("All models saved successfully!")

# ============================================================================
# PREDICTION SYSTEM
# ============================================================================

class FakeNewsPredictor:
    """Make predictions using trained models"""
    
    def __init__(self):
        self.models = {}
        self.tokenizer = None
        self.preprocessor = None
        
    def load_models(self):
        """Load trained models"""
        try:
            # Load tokenizer
            tokenizer_path = os.path.join(Config.MODEL_SAVE_PATH, 'tokenizer.pkl')
            with open(tokenizer_path, 'rb') as f:
                self.tokenizer = pickle.load(f)
            print(f"Tokenizer loaded from: {tokenizer_path}")
            
            # Load preprocessor
            preprocessor_path = os.path.join(Config.MODEL_SAVE_PATH, 'preprocessor.pkl')
            with open(preprocessor_path, 'rb') as f:
                self.preprocessor = pickle.load(f)
            print(f"Preprocessor loaded from: {preprocessor_path}")
            
            # Load models
            model_files = ['lstm', 'bilstm', 'hybrid']
            for model_name in model_files:
                model_path = os.path.join(Config.MODEL_SAVE_PATH, f'{model_name}_final.h5')
                if os.path.exists(model_path):
                    self.models[model_name] = load_model(model_path)
                    print(f"Loaded {model_name} model from: {model_path}")
                else:
                    print(f"Warning: {model_name} model not found at {model_path}")
            
            if not self.models:
                print("ERROR: No models loaded!")
                return False
            
            print(f"Successfully loaded {len(self.models)} models")
            return True
            
        except Exception as e:
            print(f"Error loading models: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def predict_single(self, text, threshold=0.5):
        """Predict if single text is fake news"""
        # Preprocess
        processed_text = self.preprocessor.preprocess_pipeline([text])[0]
        
        # Tokenize and pad
        sequence = self.tokenizer.texts_to_sequences([processed_text])
        padded = pad_sequences(sequence, maxlen=Config.MAX_LENGTH, padding='post')
        
        # Get predictions from all models
        predictions = {}
        for model_name, model in self.models.items():
            pred = model.predict(padded, verbose=0)[0][0]
            predictions[model_name] = pred
        
        # Ensemble prediction (average)
        ensemble_pred = np.mean(list(predictions.values()))
        
        # Determine result
        is_fake = ensemble_pred > threshold
        confidence = ensemble_pred if is_fake else 1 - ensemble_pred
        
        result = {
            'text_preview': text[:100] + '...' if len(text) > 100 else text,
            'is_fake': bool(is_fake),
            'confidence': float(confidence),
            'ensemble_score': float(ensemble_pred),
            'individual_predictions': predictions,
            'prediction': 'FAKE NEWS' if is_fake else 'REAL NEWS',
            'threshold_used': threshold
        }
        
        return result
    
    def predict_batch(self, texts, threshold=0.5):
        """Predict for multiple texts"""
        results = []
        for i, text in enumerate(texts):
            if i % 100 == 0:
                print(f"Processing text {i+1}/{len(texts)}...")
            result = self.predict_single(text, threshold)
            results.append(result)
        return results

# ============================================================================
# VISUALIZATION
# ============================================================================

class Visualizer:
    """Create visualizations for results"""
    
    @staticmethod
    def plot_metrics_comparison(results_df):
        """Plot comparison of model metrics"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(results_df))
        width = 0.2
        
        ax.bar(x - 1.5*width, results_df['Accuracy'], width, label='Accuracy', alpha=0.8)
        ax.bar(x - 0.5*width, results_df['Precision'], width, label='Precision', alpha=0.8)
        ax.bar(x + 0.5*width, results_df['Recall'], width, label='Recall', alpha=0.8)
        ax.bar(x + 1.5*width, results_df['F1-Score'], width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Scores')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(results_df['Model'], rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, (acc, prec, rec, f1) in enumerate(zip(results_df['Accuracy'], 
                                                    results_df['Precision'], 
                                                    results_df['Recall'], 
                                                    results_df['F1-Score'])):
            ax.text(i - 1.5*width, acc + 0.01, f'{acc:.3f}', ha='center', va='bottom', fontsize=8)
            ax.text(i - 0.5*width, prec + 0.01, f'{prec:.3f}', ha='center', va='bottom', fontsize=8)
            ax.text(i + 0.5*width, rec + 0.01, f'{rec:.3f}', ha='center', va='bottom', fontsize=8)
            ax.text(i + 1.5*width, f1 + 0.01, f'{f1:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        save_path = os.path.join(Config.REPORTS_PATH, "model_comparison.png")
        plt.savefig(save_path, dpi=300)
        print(f"Model comparison plot saved to: {save_path}")
        plt.show()
    
    @staticmethod
    def create_dashboard(results):
        """Create interactive dashboard"""
        fig = go.Figure()
        
        models = [r['Model'] for r in results]
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        for metric in metrics:
            values = [r[metric] for r in results]
            fig.add_trace(go.Bar(
                name=metric,
                x=models,
                y=values,
                text=[f'{v:.3f}' for v in values],
                textposition='auto',
            ))
        
        fig.update_layout(
            title='Fake News Detection Model Performance',
            xaxis_title='Models',
            yaxis_title='Score',
            barmode='group',
            template='plotly_white',
            height=500
        )
        
        save_path = os.path.join(Config.REPORTS_PATH, "interactive_dashboard.html")
        fig.write_html(save_path)
        print(f"Interactive dashboard saved to: {save_path}")
        return fig

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    
    print("\n" + "=" * 60)
    print("FAKE NEWS DETECTION SYSTEM")
    print("=" * 60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Working directory: {os.getcwd()}")
    print("=" * 60)
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    try:
        # Prepare data
        X_train, X_val, X_test, y_train, y_val, y_test = trainer.prepare_data()
        
        # Tokenize data
        X_train_pad, X_val_pad, X_test_pad, tokenizer = trainer.tokenize_data(X_train, X_val, X_test)
        trainer.tokenizer = tokenizer
        
        print("\n" + "=" * 60)
        print("STARTING MODEL TRAINING")
        print("=" * 60)
        
        # Train models
        lstm_model, lstm_history = trainer.train_model(LSTMModel, 'lstm', 
                                                      X_train_pad, y_train, X_val_pad, y_val)
        trainer.plot_training_history('lstm')
        
        bilstm_model, bilstm_history = trainer.train_model(BiLSTMModel, 'bilstm', 
                                                          X_train_pad, y_train, X_val_pad, y_val)
        trainer.plot_training_history('bilstm')
        
        hybrid_model, hybrid_history = trainer.train_model(HybridLSTM, 'hybrid', 
                                                          X_train_pad, y_train, X_val_pad, y_val)
        trainer.plot_training_history('hybrid')
        
        # Evaluate models
        results = trainer.evaluate_models(X_test_pad, y_test)
        
        # Create ensemble
        ensemble_results = trainer.create_ensemble(X_test_pad, y_test)
        
        # Save all models
        trainer.save_all_models()
        
        # Create visualizations
        visualizer = Visualizer()
        results_df = pd.DataFrame(results)
        visualizer.plot_metrics_comparison(results_df)
        visualizer.create_dashboard(results)
        
        # Save results to CSV
        results_csv_path = os.path.join(Config.REPORTS_PATH, "model_results.csv")
        results_df.to_csv(results_csv_path, index=False)
        print(f"\nResults saved to: {results_csv_path}")
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
        # Test predictions
        print("\n" + "=" * 60)
        print("TESTING PREDICTIONS")
        print("=" * 60)
        
        predictor = FakeNewsPredictor()
        if predictor.load_models():
            # Sample predictions
            sample_texts = [
                "Breaking: Scientists discover cure for cancer in common fruit - A recent study published in Nature Medicine reveals that consuming three bananas daily can completely eliminate cancer cells within a month.",
                "President announces new economic stimulus package to support small businesses and create jobs across the country.",
                "Aliens landed in New York's Central Park last night, according to eyewitness reports. The government has confirmed the incident and is working with extraterrestrial representatives.",
                "Study shows moderate exercise for 30 minutes daily improves mental health and reduces depression symptoms by 40%.",
                "The moon landing was faked by NASA in a Hollywood studio, according to newly leaked documents from former government officials."
            ]
            
            print("\nSAMPLE PREDICTIONS:")
            print("-" * 60)
            
            for i, text in enumerate(sample_texts, 1):
                result = predictor.predict_single(text)
                print(f"\n{i}. Text: {result['text_preview']}")
                print(f"   Prediction: {result['prediction']}")
                print(f"   Confidence: {result['confidence']:.2%}")
                print(f"   Ensemble Score: {result['ensemble_score']:.3f}")
                for model_name, score in result['individual_predictions'].items():
                    print(f"   {model_name.upper()}: {score:.3f}")
        
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print(f"Models trained: {list(trainer.models.keys())}")
        print(f"Best performing model: {max(results, key=lambda x: x['F1-Score'])['Model']}")
        print(f"Ensemble accuracy: {ensemble_results['accuracy']:.4f}")
        print(f"Total training time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        print("\nFiles created:")
        print(f"1. Models saved in: {Config.MODEL_SAVE_PATH}")
        print(f"2. Reports saved in: {Config.REPORTS_PATH}")
        print(f"3. Tokenizer and metadata saved")
        
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        print("\nPlease check the following:")
        print("1. The dataset files (Fake.csv and True.csv) exist in the correct location")
        print(f"2. Current path: {os.getcwd()}")
        print("3. Update the DATA_PATH in Config class if needed")
    except Exception as e:
        print(f"\nERROR during execution: {e}")
        import traceback
        traceback.print_exc()

# ============================================================================
# QUICK TEST FUNCTION
# ============================================================================

def quick_test():
    """Quick test without full training"""
    print("\n" + "=" * 60)
    print("QUICK TEST - LOADING EXISTING MODELS")
    print("=" * 60)
    
    predictor = FakeNewsPredictor()
    if predictor.load_models():
        test_texts = [
            "New study confirms that climate change is accelerating faster than predicted",
            "Elvis Presley was spotted alive in a small town in Michigan yesterday",
            "The government passes new legislation to improve healthcare access",
            "Drinking bleach cures COVID-19, says anonymous doctor on social media"
        ]
        
        for text in test_texts:
            result = predictor.predict_single(text)
            print(f"\nText: {result['text_preview']}")
            print(f"Result: {result['prediction']} (Confidence: {result['confidence']:.2%})")
    else:
        print("No trained models found. Please run full training first.")

if __name__ == "__main__":
    # Run full training
    main()
    
    # Or run quick test if models already exist
    # quick_test()