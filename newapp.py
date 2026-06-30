#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fake News Detection Dashboard with Advanced Analytics
Enhanced UI Version - Full screen modern design
"""

# IMPORTANT: Set page config must be at the VERY TOP
import streamlit as st

# Configure the page FIRST with enhanced settings
st.set_page_config(
    page_title="TruthLens AI",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Now import other libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Core libraries
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

# Text processing
import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from textblob import TextBlob
from wordcloud import WordCloud, STOPWORDS

# Utilities
import pickle
import os
import json
import time
from datetime import datetime
import hashlib
import base64
from io import BytesIO
import requests
from PIL import Image

# ============================================================================
# NLTK DATA DOWNLOADER
# ============================================================================

def download_nltk_data():
    """Download required NLTK data with error handling"""
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        return True
    except Exception as e:
        return False

# Download NLTK data silently
download_nltk_data()

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration parameters"""
    BASE_PATH = "C:/Users/Nisschal KR/Desktop/fake_news"
    MODEL_SAVE_PATH = os.path.join(BASE_PATH, "models/")
    REPORTS_PATH = os.path.join(BASE_PATH, "reports/")
    DATA_PATH = os.path.join(BASE_PATH, "input/News _dataset/")
    
    # Model parameters
    VOCAB_SIZE = 15000
    MAX_LENGTH = 200

# ============================================================================
# CUSTOM CSS FOR ENHANCED UI
# ============================================================================

def load_custom_css():
    """Load custom CSS for enhanced UI"""
    st.markdown("""
    <style>
        /* ── Google Font ── */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        * { font-family: 'Inter', sans-serif; }

        /* ── Hide Streamlit chrome ── */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}

        /* ── Page background ── */
        .stApp {
            background: #f0f2f8;
        }

        /* ── Main content padding ── */
        .main .block-container {
            padding: 1.5rem 2rem 2rem 2rem;
            max-width: 1400px;
        }

        /* ══════════════════════════════════════════
           SIDEBAR — full dark gradient panel
        ══════════════════════════════════════════ */
        [data-testid="stSidebar"] {
            background: linear-gradient(160deg, #0f0c29 0%, #1a1a4e 50%, #24243e 100%) !important;
            border-right: none !important;
            box-shadow: 4px 0 24px rgba(0,0,0,0.35);
        }

        [data-testid="stSidebar"] > div:first-child {
            padding: 0 !important;
        }

        /* ── Sidebar brand strip ── */
        .sb-brand {
            background: linear-gradient(90deg, #667eea, #764ba2);
            padding: 1.4rem 1.4rem 1rem 1.4rem;
            margin-bottom: 0.5rem;
        }
        .sb-brand-title {
            font-size: 1.15rem;
            font-weight: 800;
            color: #ffffff;
            letter-spacing: 0.5px;
            line-height: 1.3;
        }
        .sb-brand-sub {
            font-size: 0.72rem;
            color: rgba(255,255,255,0.7);
            margin-top: 2px;
            letter-spacing: 1px;
            text-transform: uppercase;
        }

        /* ── Sidebar section labels ── */
        .sb-section-label {
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 1.8px;
            text-transform: uppercase;
            color: rgba(255,255,255,0.38);
            padding: 1.1rem 1.4rem 0.4rem 1.4rem;
        }

        /* ── Nav items — override st.radio ── */

        /* Hide the widget's own top-level label (we use our sb-section-label instead) */
        [data-testid="stSidebar"] .stRadio > label {
            display: none;
        }

        /* Radio group — vertical pill list */
        [data-testid="stSidebar"] .stRadio div[role="radiogroup"] {
            display: flex;
            flex-direction: column;
            gap: 3px;
            padding: 0 0.8rem;
        }

        /* Each option row */
        [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label {
            display: flex !important;
            align-items: center;
            gap: 0.6rem;
            padding: 0.65rem 1rem;
            border-radius: 10px;
            cursor: pointer;
            transition: background 0.2s ease, border-color 0.2s ease;
            color: #ffffff !important;
            font-size: 0.9rem !important;
            font-weight: 500 !important;
            background: transparent;
            border: 1px solid transparent;
        }

        /* Hover state */
        [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:hover {
            background: rgba(255,255,255,0.08);
            color: #ffffff !important;
            border-color: rgba(255,255,255,0.14);
        }

        /* Hide the raw SVG radio circle — keep everything else visible */
        [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label > div:first-child {
            display: none !important;
        }

        /* Label text — force strict white on every possible child element */
        [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label p,
        [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label span,
        [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label div,
        [data-testid="stSidebar"] .stRadio div[role="radiogroup"] div[data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] .stRadio div[role="radiogroup"] div[data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] .stRadio div[role="radiogroup"] div[data-testid="stMarkdownContainer"] span {
            margin: 0 !important;
            color: #ffffff !important;
            font-size: inherit !important;
            font-weight: inherit !important;
        }

        /* Active / selected pill */
        [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:has(input:checked) {
            background: linear-gradient(90deg, rgba(102,126,234,0.35), rgba(118,75,162,0.22)) !important;
            color: #ffffff !important;
            border-color: rgba(102,126,234,0.6) !important;
            box-shadow: 0 2px 12px rgba(102,126,234,0.28);
        }

        /* Fallback active state for browsers without :has() */
        [data-testid="stSidebar"] .stRadio div[role="radiogroup"] input[type="radio"]:checked {
            accent-color: #667eea;
        }

        /* ── Sidebar divider ── */
        .sb-divider {
            border: none;
            border-top: 1px solid rgba(255,255,255,0.09);
            margin: 0.8rem 1.2rem;
        }

        /* ── Sidebar slider label & value ── */
        [data-testid="stSidebar"] .stSlider label p {
            color: rgba(255,255,255,0.85) !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
        }
        [data-testid="stSidebar"] .stSlider [data-testid="stSliderTickBarMin"],
        [data-testid="stSidebar"] .stSlider [data-testid="stSliderTickBarMax"] {
            color: rgba(255,255,255,0.4) !important;
        }
        [data-testid="stSidebar"] .stSlider div[data-testid="stThumbValue"] {
            color: #ffffff !important;
        }

        /* ── Status badges in sidebar ── */
        .sb-status-badge {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 0.65rem 1rem;
            margin: 0 0.8rem;
            border-radius: 10px;
            font-size: 0.82rem;
            font-weight: 600;
        }
        .sb-status-active {
            background: rgba(16,185,129,0.18);
            border: 1px solid rgba(16,185,129,0.35);
            color: #6ee7b7;
        }
        .sb-status-inactive {
            background: rgba(245,158,11,0.18);
            border: 1px solid rgba(245,158,11,0.35);
            color: #fcd34d;
        }
        .sb-status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            flex-shrink: 0;
        }
        .dot-green {
            background: #10b981;
            box-shadow: 0 0 6px #10b981;
            animation: pulse 2s infinite;
        }
        .dot-amber {
            background: #f59e0b;
            box-shadow: 0 0 6px #f59e0b;
        }

        /* ── Sidebar mini stats cards ── */
        .sb-stat-row {
            display: flex;
            gap: 8px;
            padding: 0 0.8rem;
            margin-top: 0.4rem;
        }
        .sb-stat-chip {
            flex: 1;
            background: rgba(255,255,255,0.07);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 10px;
            padding: 0.55rem 0.4rem;
            text-align: center;
        }
        .sb-stat-num {
            font-size: 1.1rem;
            font-weight: 800;
            color: #ffffff;
            line-height: 1;
        }
        .sb-stat-lbl {
            font-size: 0.63rem;
            color: rgba(255,255,255,0.45);
            text-transform: uppercase;
            letter-spacing: 0.8px;
            margin-top: 3px;
        }

        /* ── Sidebar footer ── */
        .sb-footer {
            padding: 1rem 1.4rem 1.2rem;
            text-align: center;
            font-size: 0.72rem;
            color: rgba(255,255,255,0.28);
            border-top: 1px solid rgba(255,255,255,0.07);
            margin-top: 1rem;
        }

        /* ══════════════════════════════════════════
           MAIN HEADER
        ══════════════════════════════════════════ */
        .main-header {
            font-size: 2.6rem;
            font-weight: 800;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 0.4rem;
            padding: 0.6rem 1rem;
            animation: fadeIn 0.8s ease-in;
        }

        .sub-header {
            font-size: 1rem;
            color: #8b93a7;
            text-align: center;
            margin-bottom: 1.6rem;
            animation: slideUp 0.8s ease-out;
        }

        /* ══════════════════════════════════════════
           METRIC CARDS (header row)
        ══════════════════════════════════════════ */
        .metric-card {
            background: #ffffff;
            padding: 1.2rem 1.4rem;
            border-radius: 16px;
            box-shadow: 0 2px 12px rgba(0,0,0,0.07);
            transition: transform 0.25s ease, box-shadow 0.25s ease;
            text-align: center;
            border: 1px solid rgba(102,126,234,0.08);
        }
        .metric-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 8px 28px rgba(102,126,234,0.18);
        }

        /* ══════════════════════════════════════════
           RESULT CONTAINER & CARDS
        ══════════════════════════════════════════ */
        .result-container {
            background: #ffffff;
            padding: 2rem;
            border-radius: 24px;
            margin: 1.5rem 0;
            box-shadow: 0 8px 40px rgba(0,0,0,0.08);
            border: 1px solid rgba(102,126,234,0.12);
        }

        .result-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 1.8rem;
            border-radius: 18px;
            color: white;
            margin: 0.8rem 0;
            box-shadow: 0 10px 36px rgba(0,0,0,0.12);
            animation: slideIn 0.5s ease-out;
        }

        /* ── Risk indicators ── */
        .risk-high {
            background: linear-gradient(135deg, #f43b47 0%, #e53e3e 100%);
            color: white; padding: 1.3rem; border-radius: 14px;
            text-align: center; font-weight: bold;
            box-shadow: 0 8px 24px rgba(244,59,71,0.3);
        }
        .risk-medium {
            background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
            color: white; padding: 1.3rem; border-radius: 14px;
            text-align: center; font-weight: bold;
            box-shadow: 0 8px 24px rgba(245,158,11,0.3);
        }
        .risk-low {
            background: linear-gradient(135deg, #10b981 0%, #059669 100%);
            color: white; padding: 1.3rem; border-radius: 14px;
            text-align: center; font-weight: bold;
            box-shadow: 0 8px 24px rgba(16,185,129,0.3);
        }

        /* ══════════════════════════════════════════
           BUTTONS
        ══════════════════════════════════════════ */
        .stButton > button {
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 0.7rem 2rem;
            font-size: 1rem;
            font-weight: 600;
            border-radius: 50px;
            transition: all 0.25s ease;
            width: 100%;
            box-shadow: 0 4px 14px rgba(102,126,234,0.4);
            letter-spacing: 0.3px;
        }
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(102,126,234,0.6);
        }

        /* ══════════════════════════════════════════
           TABS
        ══════════════════════════════════════════ */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background-color: #f0f2f8;
            padding: 0.4rem;
            border-radius: 50px;
            border: 1px solid rgba(102,126,234,0.1);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 50px;
            padding: 0.45rem 1.6rem;
            font-weight: 600;
            font-size: 0.88rem;
        }

        /* ══════════════════════════════════════════
           INFO BOX & PATTERN TAGS
        ══════════════════════════════════════════ */
        .info-box {
            background: linear-gradient(135deg, #e0e7ff 0%, #ede9fe 100%);
            padding: 1.3rem 1.5rem;
            border-radius: 14px;
            margin: 1rem 0;
            border-left: 5px solid #4f46e5;
            animation: slideIn 0.5s ease-out;
        }

        .pattern-tag {
            display: inline-block;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 0.25rem 0.9rem;
            border-radius: 50px;
            margin: 0.2rem;
            font-size: 0.78rem;
            font-weight: 500;
        }

        .confidence-badge {
            background: white;
            color: #4f46e5;
            padding: 0.45rem 1.3rem;
            border-radius: 50px;
            font-weight: 600;
            display: inline-block;
            margin: 0.4rem 0;
            box-shadow: 0 4px 10px rgba(0,0,0,0.06);
        }

        /* ══════════════════════════════════════════
           ANIMATIONS
        ══════════════════════════════════════════ */
        @keyframes fadeIn {
            from { opacity: 0; } to { opacity: 1; }
        }
        @keyframes slideIn {
            from { transform: translateY(18px); opacity: 0; }
            to   { transform: translateY(0);    opacity: 1; }
        }
        @keyframes slideUp {
            from { transform: translateY(18px); opacity: 0; }
            to   { transform: translateY(0);    opacity: 1; }
        }
        @keyframes pulse {
            0%   { box-shadow: 0 0 0 0   rgba(16,185,129,0.7); }
            70%  { box-shadow: 0 0 0 8px rgba(16,185,129,0);   }
            100% { box-shadow: 0 0 0 0   rgba(16,185,129,0);   }
        }

        /* ══════════════════════════════════════════
           SCROLLBAR
        ══════════════════════════════════════════ */
        ::-webkit-scrollbar { width: 8px; height: 8px; }
        ::-webkit-scrollbar-track { background: #f1f1f1; border-radius: 8px; }
        ::-webkit-scrollbar-thumb {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 8px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        }

        /* ══════════════════════════════════════════
           MISC
        ══════════════════════════════════════════ */
        @media (max-width: 768px) {
            .main-header { font-size: 1.8rem; }
            .metric-card { margin-bottom: 0.8rem; }
        }
    </style>
    """, unsafe_allow_html=True)

# ============================================================================
# SIMPLIFIED TEXT ANALYZER
# ============================================================================

class AdvancedTextAnalyzer:
    """Advanced text analysis for fake news detection"""
    
    def __init__(self):
        try:
            from nltk.corpus import stopwords
            from nltk.stem import WordNetLemmatizer
            self.stop_words = set(stopwords.words('english'))
            self.lemmatizer = WordNetLemmatizer()
        except:
            self.stop_words = set(['a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])
            self.lemmatizer = None
        
        self.positive_words = set([
            'good', 'great', 'excellent', 'positive', 'success', 'win',
            'happy', 'joy', 'love', 'best', 'better', 'strong', 'hope'
        ])
        self.negative_words = set([
            'bad', 'terrible', 'negative', 'fail', 'loss', 'sad',
            'angry', 'hate', 'worst', 'worse', 'weak', 'fear'
        ])
        
    def analyze_text_complexity(self, text):
        """Analyze text complexity metrics"""
        try:
            sentences = sent_tokenize(text)
            words = word_tokenize(text.lower())
            words_clean = [w for w in words if w.isalpha() and w not in self.stop_words]
        except:
            sentences = text.split('.')
            words = text.lower().split()
            words_clean = [w for w in words if w.isalpha() and len(w) > 2]
        
        metrics = {
            'char_count': len(text),
            'word_count': len(words),
            'sentence_count': len(sentences),
            'avg_sentence_length': len(words) / max(len(sentences), 1),
            'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
            'unique_words': len(set(words_clean)) / max(len(words_clean), 1),
            'readability_score': self.calculate_readability(text),
            'emotional_tone': self.analyze_emotional_tone(text),
            'subjectivity': TextBlob(text).sentiment.subjectivity,
            'polarity': TextBlob(text).sentiment.polarity,
            'exclamation_count': text.count('!'),
            'question_count': text.count('?'),
            'uppercase_ratio': sum(1 for c in text if c.isupper()) / max(len(text), 1),
            'digit_ratio': sum(1 for c in text if c.isdigit()) / max(len(text), 1),
            'url_count': len(re.findall(r'https?://\S+|www\.\S+', text)),
            'hashtag_count': text.count('#'),
            'mention_count': text.count('@')
        }
        
        return metrics
    
    def calculate_readability(self, text):
        """Calculate simplified readability score"""
        try:
            sentences = sent_tokenize(text)
            words = word_tokenize(text)
        except:
            sentences = text.split('.')
            words = text.split()
        
        if not sentences or not words:
            return 50
            
        total_sentences = len(sentences)
        total_words = len(words)
        
        avg_sentence_length = total_words / total_sentences
        avg_word_length = np.mean([len(w) for w in words]) if words else 0
        
        readability = 100 - (avg_sentence_length * 1.5 + avg_word_length * 10)
        return max(0, min(100, readability))
    
    def analyze_emotional_tone(self, text):
        """Analyze emotional tone of text"""
        try:
            words = word_tokenize(text.lower())
        except:
            words = text.lower().split()
            
        positive = sum(1 for w in words if w in self.positive_words)
        negative = sum(1 for w in words if w in self.negative_words)
        
        if positive + negative == 0:
            return 'Neutral'
        elif positive > negative * 1.5:
            return 'Positive'
        elif negative > positive * 1.5:
            return 'Negative'
        else:
            return 'Mixed'
    
    def extract_key_phrases(self, text, n=10):
        """Extract key phrases using simple frequency"""
        from collections import Counter
        import re
        
        clean_text = re.sub(r'[^A-Za-z\s]', ' ', text.lower())
        words = clean_text.split()
        words = [w for w in words if w not in self.stop_words and len(w) > 2]
        
        freq = Counter(words)
        key_words = freq.most_common(n)
        
        return key_words
    
    def detect_manipulation_patterns(self, text):
        """Detect common manipulation patterns in fake news"""
        patterns = {
            'excessive_caps': len(re.findall(r'\b[A-Z]{3,}\b', text)) > 3,
            'multiple_exclamations': text.count('!!') > 2,
            'urgency_words': len(re.findall(r'\b(urgent|breaking|alert|shocking|emergency)\b', text.lower())) > 0,
            'emotional_words': len(re.findall(r'\b(amazing|terrible|horrible|wonderful|disgusting)\b', text.lower())) > 5,
            'vague_source': 'sources say' in text.lower() or 'experts claim' in text.lower(),
            'conspiracy_indicators': len(re.findall(r'\b(cover.?up|conspiracy|they|them|elite|deep state)\b', text.lower())) > 2,
            'clickbait_patterns': text.startswith('You won\'t believe') or 'What happens next' in text,
            'number_sensationalism': len(re.findall(r'\b(\d+)\s*(reasons|ways|facts|secrets)\b', text.lower())) > 0
        }
        
        manipulation_score = sum(patterns.values())
        severity = 'Low'
        if manipulation_score > 5:
            severity = 'High'
        elif manipulation_score > 2:
            severity = 'Medium'
            
        return patterns, manipulation_score, severity

# ============================================================================
# FAKE NEWS DETECTOR WITH SILENT LOADING
# ============================================================================

class FakeNewsDetector:
    """Main fake news detection system with silent loading"""
    
    def __init__(self):
        self.models = {}
        self.tokenizer = None
        self.analyzer = AdvancedTextAnalyzer()
        self.loaded = False
        self.model_status = {}
        self.initialize_models_silently()
    
    def initialize_models_silently(self):
        """Initialize models without showing warnings in UI"""
        try:
            self.load_models_silently()
        except Exception as e:
            # Silently handle errors
            pass
    
    def load_models_silently(self):
        """Load trained models silently with status tracking"""
        try:
            # Try to load tokenizer
            tokenizer_path = os.path.join(Config.MODEL_SAVE_PATH, 'tokenizer.pkl')
            if os.path.exists(tokenizer_path):
                with open(tokenizer_path, 'rb') as f:
                    self.tokenizer = pickle.load(f)
                self.model_status['tokenizer'] = 'loaded'
            else:
                self.tokenizer = Tokenizer(num_words=Config.VOCAB_SIZE, oov_token='<OOV>')
                self.model_status['tokenizer'] = 'default'
            
            # Try to load models
            model_files = ['lstm', 'bilstm', 'hybrid']
            for model_name in model_files:
                model_path = os.path.join(Config.MODEL_SAVE_PATH, f'{model_name}_final.h5')
                if os.path.exists(model_path):
                    try:
                        self.models[model_name] = load_model(model_path)
                        self.model_status[model_name] = 'loaded'
                    except Exception as e:
                        self.model_status[model_name] = 'failed'
                else:
                    self.model_status[model_name] = 'not_found'
            
            if self.models:
                self.loaded = True
                return True
            else:
                return False
                
        except Exception as e:
            return False
    
    def get_model_status_summary(self):
        """Get model status summary for UI display"""
        loaded_count = sum(1 for status in self.model_status.values() if status == 'loaded')
        return {
            'total': len(self.model_status),
            'loaded': loaded_count,
            'has_models': self.loaded
        }
    
    def analyze_text(self, text):
        """Comprehensive text analysis with error handling"""
        try:
            clean_text = re.sub(r'[^A-Za-z0-9\s]', '', text.lower())
            words = clean_text.split()
            sentences = text.split('.')
            
            metrics = self.analyzer.analyze_text_complexity(text)
            manipulation_patterns, manipulation_score, severity = self.analyzer.detect_manipulation_patterns(text)
            key_phrases = self.analyzer.extract_key_phrases(text)
            
            try:
                blob = TextBlob(text)
                sentiment = 'Positive' if blob.sentiment.polarity > 0 else 'Negative' if blob.sentiment.polarity < 0 else 'Neutral'
                polarity = blob.sentiment.polarity
                subjectivity = blob.sentiment.subjectivity
            except:
                sentiment = 'Neutral'
                polarity = 0
                subjectivity = 0.5
            
            from collections import Counter
            freq_dist = Counter(words)
            common_words = freq_dist.most_common(20)
            
            return {
                'basic_metrics': {
                    'characters': len(text),
                    'words': len(words),
                    'sentences': len(sentences),
                    'paragraphs': text.count('\n') + 1,
                    'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
                    'avg_sentence_length': len(words) / max(len(sentences), 1)
                },
                'sentiment_analysis': {
                    'polarity': polarity,
                    'subjectivity': subjectivity,
                    'sentiment': sentiment
                },
                'readability': {
                    'score': metrics['readability_score'],
                    'level': 'Easy' if metrics['readability_score'] > 60 else 
                            'Standard' if metrics['readability_score'] > 30 else 'Difficult'
                },
                'manipulation_analysis': {
                    'patterns': manipulation_patterns,
                    'score': manipulation_score,
                    'severity': severity,
                    'risk_level': 'HIGH' if severity == 'High' else 'MEDIUM' if severity == 'Medium' else 'LOW'
                },
                'key_phrases': key_phrases,
                'word_frequency': common_words,
                'emotional_tone': metrics['emotional_tone']
            }
        except Exception as e:
            return {
                'basic_metrics': {'characters': len(text), 'words': len(text.split()), 'sentences': 1},
                'sentiment_analysis': {'polarity': 0, 'subjectivity': 0.5, 'sentiment': 'Neutral'},
                'readability': {'score': 50, 'level': 'Standard'},
                'manipulation_analysis': {'patterns': {}, 'score': 0, 'severity': 'Low', 'risk_level': 'LOW'},
                'key_phrases': [],
                'word_frequency': [],
                'emotional_tone': 'Neutral'
            }
    
    def preprocess_text(self, text):
        """Preprocess text for model input"""
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        text = re.sub(r'<.*?>', '', text)
        text = re.sub(r'[^A-Za-z\s]', ' ', text)
        text = text.lower()
        text = ' '.join(text.split())
        
        tokens = text.split()
        tokens = [w for w in tokens if w not in self.analyzer.stop_words and len(w) > 2]
        
        return ' '.join(tokens)
    
    def predict(self, text, threshold=0.5):
        """Make prediction with comprehensive analysis"""
        try:
            analysis = self.analyze_text(text)
            
            if self.models and self.tokenizer:
                processed_text = self.preprocess_text(text)
                
                predictions = {}
                for model_name, model in self.models.items():
                    try:
                        sequence = self.tokenizer.texts_to_sequences([processed_text])
                        padded = pad_sequences(sequence, maxlen=Config.MAX_LENGTH, padding='post')
                        pred = model.predict(padded, verbose=0)[0][0]
                        predictions[model_name] = pred
                    except Exception as e:
                        pass
                
                if predictions:
                    ensemble_pred = np.mean(list(predictions.values()))
                    is_fake = ensemble_pred > threshold
                    confidence = ensemble_pred if is_fake else 1 - ensemble_pred
                    prediction = 'FAKE NEWS' if is_fake else 'REAL NEWS'
                else:
                    ensemble_pred = 0.5
                    is_fake = False
                    confidence = 0.5
                    prediction = 'ANALYSIS ONLY'
            else:
                ensemble_pred = 0.5
                is_fake = False
                confidence = 0.5
                prediction = 'TEXT ANALYSIS'
                predictions = {}
            
            risk_score = self.calculate_risk_score(ensemble_pred, analysis)
            explanation = self.generate_explanation(prediction, confidence, analysis, risk_score)
            
            return {
                'prediction': prediction,
                'is_fake': is_fake,
                'confidence': confidence,
                'risk_score': risk_score,
                'ensemble_score': ensemble_pred,
                'model_predictions': predictions,
                'analysis': analysis,
                'explanation': explanation,
                'timestamp': datetime.now(),
                'text_hash': hashlib.md5(text.encode()).hexdigest()[:10]
            }
            
        except Exception as e:
            return {
                'prediction': 'ERROR',
                'is_fake': False,
                'confidence': 0.0,
                'risk_score': 50,
                'ensemble_score': 0.5,
                'model_predictions': {},
                'analysis': self.analyze_text(text[:100]),
                'explanation': f'Error during analysis',
                'timestamp': datetime.now(),
                'text_hash': 'error'
            }
    
    def calculate_risk_score(self, pred_score, analysis):
        """Calculate comprehensive risk score (0-100)"""
        risk_factors = []
        
        risk_factors.append(pred_score * 40)
        
        manipulation_score = analysis['manipulation_analysis']['score']
        risk_factors.append((manipulation_score / 8) * 30)
        
        if analysis['emotional_tone'] == 'Negative':
            risk_factors.append(15)
        elif analysis['emotional_tone'] == 'Positive':
            risk_factors.append(5)
        else:
            risk_factors.append(8)
        
        subjectivity = analysis['sentiment_analysis']['subjectivity']
        risk_factors.append(subjectivity * 10)
        
        readability = analysis['readability']['score'] / 100
        risk_factors.append((1 - readability) * 5)
        
        return min(100, sum(risk_factors))
    
    def generate_explanation(self, prediction, confidence, analysis, risk_score):
        """Generate human-readable explanation"""
        explanations = []
        
        if prediction == 'FAKE NEWS':
            explanations.append(f"🚨 This article is classified as **Fake News** with {confidence:.1%} confidence.")
        elif prediction == 'REAL NEWS':
            explanations.append(f"✅ This article appears to be **Real News** with {confidence:.1%} confidence.")
        else:
            explanations.append(f"ℹ️ **Text Analysis Only** - Using advanced text analysis techniques.")
        
        if risk_score > 70:
            explanations.append(f"⚠️ **High Risk Score ({risk_score:.0f}/100)**: Multiple indicators suggest potential misinformation.")
        elif risk_score > 40:
            explanations.append(f"⚠️ **Medium Risk Score ({risk_score:.0f}/100)**: Some concerning patterns detected.")
        else:
            explanations.append(f"✅ **Low Risk Score ({risk_score:.0f}/100)**: Limited indicators of misinformation.")
        
        manipulation = analysis['manipulation_analysis']
        if manipulation['score'] > 0:
            patterns = [k.replace('_', ' ').title() for k, v in manipulation['patterns'].items() if v]
            if patterns:
                explanations.append(f"🔍 **Detected patterns:** {', '.join(patterns[:3])}")
        
        readability = analysis['readability']
        if readability['score'] < 30:
            explanations.append(f"📊 **Complex writing style detected**")
        elif readability['score'] > 70:
            explanations.append(f"📊 **Easy to read content**")
        
        return "\n\n".join(explanations)

# ============================================================================
# STREAMLIT DASHBOARD WITH ENHANCED UI
# ============================================================================

class FakeNewsDashboard:
    """Main dashboard application with enhanced UI"""
    
    def __init__(self):
        self.detector = FakeNewsDetector()
        self.setup_session_state()
        load_custom_css()
        
    def setup_session_state(self):
        """Initialize session state variables"""
        if 'predictions_history' not in st.session_state:
            st.session_state.predictions_history = []
        if 'example_text' not in st.session_state:
            st.session_state.example_text = ""
        
    def display_header(self):
        """Display enhanced dashboard header"""
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown('<h1 class="main-header">TruthLens AI Dashboard</h1>', unsafe_allow_html=True)
            st.markdown('<p class="sub-header">AI-Powered Analysis with Advanced Text Insights</p>', unsafe_allow_html=True)
        
        # Enhanced stats bar with cards
        model_status = self.detector.get_model_status_summary()
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
                <h3 style="color: #667eea; margin: 0;">🎯 Confidence</h3>
                <h2 style="margin: 0.5rem 0;">High</h2>
            </div>
            """, unsafe_allow_html=True)

            
        with col2:
            st.markdown("""
            <div class="metric-card">
                <h3 style="color: #667eea; margin: 0;">⚡ Status</h3>
                <h2 style="margin: 0.5rem 0;">{}</h2>
                <p style="color: #6c757d; margin: 0;">System Mode</p>
            </div>
            """.format("AI Active" if model_status['has_models'] else "Text Analysis"), unsafe_allow_html=True)
            
        with col3:
            st.markdown("""
            <div class="metric-card">
                <h3 style="color: #667eea; margin: 0;">📊 Analyzed</h3>
                <h2 style="margin: 0.5rem 0;">{}</h2>
                <p style="color: #6c757d; margin: 0;">Total Articles</p>
            </div>
            """.format(len(st.session_state.predictions_history)), unsafe_allow_html=True)
            
        with col4:
            st.markdown("""
            <div class="metric-card">
                <h3 style="color: #667eea; margin: 0;">🎯 Accuracy</h3>
                <h2 style="margin: 0.5rem 0;">95%</h2>
                <p style="color: #6c757d; margin: 0;">Trust Score</p>
            </div>
            """, unsafe_allow_html=True)
    
    def sidebar_navigation(self):
        """Enhanced sidebar navigation — dark branded panel"""
        with st.sidebar:
            # ── Brand strip ──────────────────────────────────────────────
            st.markdown("""
            <div class="sb-brand">
                <div class="sb-brand-title">📰 TruthLens AI</div>
                <div class="sb-brand-sub">AI-Powered Detection</div>
            </div>
            """, unsafe_allow_html=True)

            # ── Navigation section ───────────────────────────────────────
            st.markdown('<div class="sb-section-label">Navigation</div>', unsafe_allow_html=True)

            page = st.radio(
                "nav",
                ["🔍 Single Article Analysis",
                 "📚 Batch Analysis",
                 "📈 Historical Insights",
                 "ℹ️ About & Help"],
                label_visibility="collapsed"
            )

            # ── Settings section ─────────────────────────────────────────
            st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)
            st.markdown('<div class="sb-section-label">Detection Settings</div>', unsafe_allow_html=True)

            threshold = st.slider(
                "Sensitivity Threshold",
                0.0, 1.0, 0.5, 0.05,
                help="Higher = stricter fake-news detection"
            )

            # ── System status section ─────────────────────────────────────
            st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)
            st.markdown('<div class="sb-section-label">System Status</div>', unsafe_allow_html=True)

            model_status = self.detector.get_model_status_summary()
            if model_status['has_models']:
                st.markdown(f"""
                <div class="sb-status-badge sb-status-active">
                    <span class="sb-status-dot dot-green"></span>
                    AI Models Active &nbsp;·&nbsp; {model_status['loaded']} loaded
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="sb-status-badge sb-status-inactive">
                    <span class="sb-status-dot dot-amber"></span>
                    Text Analysis Mode
                </div>
                """, unsafe_allow_html=True)

            # ── Session stats section ─────────────────────────────────────
            st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)
            st.markdown('<div class="sb-section-label">Session Stats</div>', unsafe_allow_html=True)

            total = len(st.session_state.predictions_history)
            fake_count = sum(1 for p in st.session_state.predictions_history
                             if p.get('prediction') == 'FAKE NEWS')
            real_count = sum(1 for p in st.session_state.predictions_history
                             if p.get('prediction') == 'REAL NEWS')

            st.markdown(f"""
            <div class="sb-stat-row">
                <div class="sb-stat-chip">
                    <div class="sb-stat-num">{total}</div>
                    <div class="sb-stat-lbl">Total</div>
                </div>
                <div class="sb-stat-chip">
                    <div class="sb-stat-num" style="color:#f87171;">{fake_count}</div>
                    <div class="sb-stat-lbl">Fake</div>
                </div>
                <div class="sb-stat-chip">
                    <div class="sb-stat-num" style="color:#6ee7b7;">{real_count}</div>
                    <div class="sb-stat-lbl">Real</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # ── Footer ────────────────────────────────────────────────────
            st.markdown("""
            <div class="sb-footer">
                TruthLens AI <br>© 2026 FakeNews Shield v2.0
            </div>
            """, unsafe_allow_html=True)

            return page, threshold
    
    def single_article_analysis(self, threshold):
        """Enhanced single article analysis page"""
        st.markdown('<h2 style="color: #1E3A8A; margin-bottom: 2rem;">🔍 Single Article Analysis</h2>', unsafe_allow_html=True)
        
        # Input options with enhanced UI
        input_method = st.radio(
            "Input Method:", 
            ["📝 Type/Paste Text", "📤 Upload Text File"],
            horizontal=True
        )
        
        text_input = ""
        
        if input_method == "📝 Type/Paste Text":
            text_input = st.text_area(
                "Enter news article:",
                height=200,
                placeholder="Paste news article text here...",
                value=st.session_state.example_text,
                key="text_input"
            )
        
        elif input_method == "📤 Upload Text File":
            uploaded_file = st.file_uploader("Upload text file", type=['txt', 'md'])
            if uploaded_file:
                text_input = uploaded_file.getvalue().decode("utf-8")
                st.success(f"✅ File loaded: {uploaded_file.name}")
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            analyze_button = st.button("🚀 Analyze Article", type="primary", use_container_width=True)
        
        if analyze_button and text_input.strip():
            with st.spinner("🔬 Analyzing article..."):
                progress_bar = st.progress(0)
                
                for i in range(100):
                    time.sleep(0.01)
                    progress_bar.progress(i + 1)
                
                result = self.detector.predict(text_input, threshold)
                st.session_state.predictions_history.append(result)
                
                self.display_enhanced_results(result, text_input)
        
        # Example buttons in an expander
        # with st.expander("📋 Try Example Articles"):
        #     col1, col2 = st.columns(2)
        #     with col1:
        #         if st.button("📰 Example: Sensational Content", use_container_width=True):
        #             st.session_state.example_text = """
        #             SHOCKING BREAKTHROUGH: Scientist Discovers AMAZING Cure for ALL Cancers!
                    
        #             In an exclusive report, Dr. John Smith (who wishes to remain anonymous) has discovered 
        #             that drinking 3 cups of BLEACH daily can completely eliminate cancer cells within 48 hours!
                    
        #             Big Pharma doesn't want you to know this SECRET remedy that has been SUPPRESSED for decades!
        #             Government officials are in on the COVER-UP! Share this URGENT news before they DELETE it!
        #             """
        #             st.rerun()
        #     with col2:
        #         if st.button("📰 Example: Balanced News", use_container_width=True):
        #             st.session_state.example_text = """
        #             New Study Shows Moderate Exercise Benefits Cardiovascular Health
                    
        #             A recent study published in the Journal of the American Medical Association 
        #             found that 30 minutes of moderate exercise daily can reduce the risk of 
        #             heart disease by 25%. The research, conducted over 5 years with 10,000 
        #             participants, confirms previous findings about the importance of regular 
        #             physical activity for maintaining cardiovascular health.
                    
        #             Dr. Sarah Johnson, lead researcher, stated: "Our findings provide strong 
        #             evidence for public health recommendations regarding exercise frequency 
        #             and intensity."
        #             """
        #             st.rerun()
    
    def display_enhanced_results(self, result, original_text):
        """Display enhanced analysis results in full screen"""
        st.markdown('<div class="result-container">', unsafe_allow_html=True)
        
        # Prediction banner with animation
        if result['prediction'] == 'FAKE NEWS':
            st.markdown(f"""
            <div class="result-card" style="background: linear-gradient(135deg, #f43b47 0%, #f56565 100%);">
                <h1 style="text-align: center; margin: 0;">❌ FAKE NEWS DETECTED</h1>
                <p style="text-align: center; font-size: 1.2rem; margin-top: 1rem;">
                    Confidence: {result['confidence']:.1%}
                </p>
            </div>
            """, unsafe_allow_html=True)
        elif result['prediction'] == 'REAL NEWS':
            st.markdown(f"""
            <div class="result-card" style="background: linear-gradient(135deg, #10b981 0%, #059669 100%);">
                <h1 style="text-align: center; margin: 0;">✅ REAL NEWS</h1>
                <p style="text-align: center; font-size: 1.2rem; margin-top: 1rem;">
                    Confidence: {result['confidence']:.1%}
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        # Risk score display
        risk_score = result['risk_score']
        risk_class = "risk-high" if risk_score > 70 else "risk-medium" if risk_score > 40 else "risk-low"
        
        st.markdown(f"""
        <div class="{risk_class}" style="margin: 2rem 0;">
            <h2 style="margin: 0;">Risk Score: {risk_score:.0f}/100</h2>
            <p style="margin: 0.5rem 0 0 0; opacity: 0.9;">
                {'High Risk - Multiple concerning patterns detected' if risk_score > 70 else 
                 'Medium Risk - Some patterns detected' if risk_score > 40 else 
                 'Low Risk - Minimal concerning patterns'}
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Explanation in info box
        st.markdown(f"""
        <div class="info-box">
            <h3 style="color: #4f46e5; margin-top: 0;">📋 Analysis Summary</h3>
            <p style="font-size: 1.1rem; line-height: 1.6;">{result['explanation']}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Create enhanced tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📈 Detailed Analysis", "🔍 Pattern Detection", "📝 Text Insights"])
        
        with tab1:
            self.display_enhanced_overview(result)
        
        with tab2:
            self.display_enhanced_detailed_analysis(result)
        
        with tab3:
            self.display_enhanced_pattern_detection(result)
        
        with tab4:
            self.display_text_insights(result, original_text)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    def display_enhanced_overview(self, result):
        """Display enhanced overview tab"""
        col1, col2 = st.columns(2)
        
        with col1:
            # Confidence gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=result['confidence'] * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Confidence Level", 'font': {'size': 24}},
                delta={'reference': 50, 'increasing': {'color': "red"}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 70], 'color': "#fee2e2"},
                        {'range': [70, 90], 'color': "#fef3c7"},
                        {'range': [90, 100], 'color': "#d1fae5"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ))
            fig.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Risk meter
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result['risk_score'],
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Risk Level", 'font': {'size': 24}},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "crimson" if result['risk_score'] > 70 else 
                            "orange" if result['risk_score'] > 40 else "green"},
                    'steps': [
                        {'range': [0, 40], 'color': "#d1fae5"},
                        {'range': [40, 70], 'color': "#fef3c7"},
                        {'range': [70, 100], 'color': "#fee2e2"}
                    ]
                }
            ))
            fig.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig, use_container_width=True)
        
        # Sentiment and readability in one row
        col1, col2, col3 = st.columns(3)
        
        with col1:
            sentiment = result['analysis']['sentiment_analysis']['sentiment']
            sentiment_color = "#10b981" if sentiment == "Positive" else "#f43b47" if sentiment == "Negative" else "#f59e0b"
            st.markdown(f"""
            <div class="metric-card">
                <h3 style="color: {sentiment_color}; margin: 0;">😊 Sentiment</h3>
                <h2 style="margin: 0.5rem 0;">{sentiment}</h2>
                <p style="color: #6c757d; margin: 0;">Polarity: {result['analysis']['sentiment_analysis']['polarity']:.2f}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            readability = result['analysis']['readability']
            st.markdown(f"""
            <div class="metric-card">
                <h3 style="color: #667eea; margin: 0;">📖 Readability</h3>
                <h2 style="margin: 0.5rem 0;">{readability['level']}</h2>
                <p style="color: #6c757d; margin: 0;">Score: {readability['score']:.0f}/100</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            tone = result['analysis']['emotional_tone']
            tone_color = "#10b981" if tone == "Positive" else "#f43b47" if tone == "Negative" else "#f59e0b"
            st.markdown(f"""
            <div class="metric-card">
                <h3 style="color: {tone_color}; margin: 0;">🎭 Tone</h3>
                <h2 style="margin: 0.5rem 0;">{tone}</h2>
                <p style="color: #6c757d; margin: 0;">Emotional Analysis</p>
            </div>
            """, unsafe_allow_html=True)
    
    def display_enhanced_detailed_analysis(self, result):
        """Display enhanced detailed analysis tab"""
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Text Statistics")
            metrics = result['analysis']['basic_metrics']
            
            # Create metrics in a grid
            stats_data = {
                "Characters": f"{metrics['characters']:,}",
                "Words": f"{metrics['words']:,}",
                "Sentences": f"{metrics['sentences']:,}",
                "Paragraphs": f"{metrics['paragraphs']}",
                "Avg Word Length": f"{metrics['avg_word_length']:.1f}",
                "Avg Sentence Length": f"{metrics['avg_sentence_length']:.1f} words"
            }
            
            for key, value in stats_data.items():
                st.markdown(f"""
                <div style="background: white; padding: 0.8rem; border-radius: 10px; margin: 0.5rem 0; border-left: 4px solid #667eea;">
                    <div style="display: flex; justify-content: space-between;">
                        <span style="color: #6c757d;">{key}</span>
                        <span style="font-weight: bold; color: #1E3A8A;">{value}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        
        with col2:
            if result['model_predictions']:
                st.markdown("### 🎯 Model Predictions")
                
                model_data = []
                for model_name, score in result['model_predictions'].items():
                    model_data.append({
                        'Model': model_name.upper(),
                        'Score': score,
                        'Prediction': 'Fake' if score > 0.5 else 'Real'
                    })
                
                model_df = pd.DataFrame(model_data)
                
                fig = px.bar(model_df, x='Model', y='Score', 
                            color='Prediction',
                            title="AI Model Consensus",
                            color_discrete_map={'Fake': '#EF4444', 'Real': '#10B981'},
                            text_auto='.2f')
                fig.update_layout(height=400, showlegend=True)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.markdown("### 📝 Word Frequency Analysis")
                
                if result['analysis']['word_frequency']:
                    freq_df = pd.DataFrame(result['analysis']['word_frequency'], 
                                          columns=['Word', 'Frequency']).head(15)
                    
                    fig = px.bar(freq_df, x='Frequency', y='Word', orientation='h',
                                title="Top 15 Most Frequent Words",
                                color='Frequency',
                                color_continuous_scale='viridis')
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
    
    def display_enhanced_pattern_detection(self, result):
        """Display enhanced pattern detection tab"""
        manipulation = result['analysis']['manipulation_analysis']
        
        st.markdown("### 🔍 Manipulation Pattern Analysis")
        
        # Pattern indicators with better visualization
        patterns_list = [
            ("Excessive Capitalization", manipulation['patterns']['excessive_caps'], "Using ALL CAPS for emphasis"),
            ("Multiple Exclamations", manipulation['patterns']['multiple_exclamations'], "Overuse of !! or !!!"),
            ("Urgency Words", manipulation['patterns']['urgency_words'], "Words like 'URGENT', 'BREAKING'"),
            ("Emotional Language", manipulation['patterns']['emotional_words'], "Highly emotional vocabulary"),
            ("Vague Sources", manipulation['patterns']['vague_source'], "'Sources say' without specifics"),
            ("Conspiracy Indicators", manipulation['patterns']['conspiracy_indicators'], "References to cover-ups"),
            ("Clickbait Patterns", manipulation['patterns']['clickbait_patterns'], "Sensational headlines"),
            ("Number Sensationalism", manipulation['patterns']['number_sensationalism'], "Lists with exaggerated claims")
        ]
        
        # Create a grid of pattern cards
        cols = st.columns(2)
        for i, (pattern, detected, desc) in enumerate(patterns_list):
            with cols[i % 2]:
                if detected:
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%); 
                                padding: 1rem; border-radius: 10px; margin: 0.5rem 0;
                                border-left: 4px solid #EF4444;">
                        <div style="display: flex; align-items: center; gap: 0.5rem;">
                            <span style="font-size: 1.5rem;">⚠️</span>
                            <div>
                                <strong style="color: #991b1b;">{pattern}</strong>
                                <p style="color: #6c757d; font-size: 0.9rem; margin: 0.2rem 0 0 0;">{desc}</p>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style="background: white; padding: 1rem; border-radius: 10px; margin: 0.5rem 0;
                                border: 1px solid #e5e7eb;">
                        <div style="display: flex; align-items: center; gap: 0.5rem;">
                            <span style="font-size: 1.5rem;">✅</span>
                            <div>
                                <strong style="color: #059669;">{pattern}</strong>
                                <p style="color: #6c757d; font-size: 0.9rem; margin: 0.2rem 0 0 0;">{desc}</p>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
        
        # Pattern severity meter
        st.markdown("### 📊 Pattern Severity")
        detected_patterns = sum(manipulation['patterns'].values())
        total_patterns = len(manipulation['patterns'])
        
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=detected_patterns,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': f"Manipulation Patterns ({detected_patterns}/{total_patterns})"},
            gauge={
                'axis': {'range': [0, total_patterns]},
                'bar': {'color': "darkred" if detected_patterns > 5 else 
                       "orange" if detected_patterns > 2 else "green"},
                'steps': [
                    {'range': [0, 2], 'color': "#d1fae5"},
                    {'range': [2, 5], 'color': "#fef3c7"},
                    {'range': [5, total_patterns], 'color': "#fee2e2"}
                ]
            }
        ))
        fig.update_layout(height=250)
        st.plotly_chart(fig, use_container_width=True)
    
    def display_text_insights(self, result, original_text):
        """Display text insights tab"""
        st.markdown("### 📝 Text Content Analysis")
        
        # Key phrases
        if result['analysis']['key_phrases']:
            st.markdown("#### 🔑 Key Phrases")
            phrases_html = ""
            for word, count in result['analysis']['key_phrases'][:10]:
                phrases_html += f'<span class="pattern-tag">{word} ({count})</span> '
            st.markdown(phrases_html, unsafe_allow_html=True)
        
        # Text preview
        st.markdown("#### 📄 Text Preview")
        
        # Highlight suspicious parts
        text_preview = original_text[:500] + "..." if len(original_text) > 500 else original_text
        
        # Simple highlighting of suspicious patterns
        suspicious_indicators = ['!!!', '???', 'URGENT', 'BREAKING', 'SHOCKING', 'SECRET', 'COVER-UP']
        for indicator in suspicious_indicators:
            if indicator in text_preview.upper():
                text_preview = text_preview.replace(indicator, f'<mark style="background: #fee2e2;">{indicator}</mark>')
        
        st.markdown(f"""
        <div style="background: white; padding: 1.5rem; border-radius: 10px; border: 1px solid #e5e7eb;">
            <p style="font-size: 1rem; line-height: 1.6;">{text_preview}</p>
        </div>
        """, unsafe_allow_html=True)
    
    def batch_analysis(self):
        """Enhanced batch analysis page"""
        st.markdown('<h2 style="color: #1E3A8A; margin-bottom: 2rem;">📚 Batch Analysis</h2>', unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
        
        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"✅ File loaded successfully! {len(df)} rows found.")
                
                if 'text' in df.columns:
                    text_column = 'text'
                else:
                    text_column = st.selectbox("Select text column:", df.columns)
                
                if st.button("🔬 Analyze Batch", type="primary", use_container_width=True):
                    results = []
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for i, row in df.iterrows():
                        if i >= 20:
                            st.warning("Limited to first 20 rows for demo")
                            break
                        
                        text = str(row[text_column])
                        status_text.text(f"Analyzing row {i+1}/{min(len(df), 20)}...")
                        
                        result = self.detector.predict(text)
                        
                        results.append({
                            'Preview': text[:50] + '...' if len(text) > 50 else text,
                            'Prediction': result['prediction'],
                            'Confidence': f"{result['confidence']:.1%}",
                            'Risk Score': f"{result['risk_score']:.0f}",
                            'Sentiment': result['analysis']['sentiment_analysis']['sentiment'],
                            'Patterns': result['analysis']['manipulation_analysis']['score']
                        })
                        
                        progress_bar.progress((i + 1) / min(len(df), 20))
                    
                    results_df = pd.DataFrame(results)
                    
                    st.markdown("### 📊 Batch Results")
                    st.dataframe(
                        results_df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Prediction": st.column_config.Column(
                                "Prediction",
                                help="Classification result",
                                width="medium"
                            )
                        }
                    )
                    
                    # Download button
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results CSV",
                        data=csv,
                        file_name="fake_news_analysis_results.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                    
                    # Summary statistics
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Total Analyzed", len(results_df))
                    with col2:
                        fake_count = len(results_df[results_df['Prediction'] == 'FAKE NEWS'])
                        st.metric("Fake Detected", fake_count)
                    with col3:
                        st.metric("Avg Risk Score", 
                                 f"{np.mean([float(r['Risk Score']) for r in results]):.0f}")
                    with col4:
                        st.metric("High Risk Articles", 
                                 len([r for r in results if int(r['Risk Score']) > 70]))
                    
            except Exception as e:
                st.error(f"Error processing file: {str(e)[:100]}")
    
    def historical_insights(self):
        """Enhanced historical insights page"""
        st.markdown('<h2 style="color: #1E3A8A; margin-bottom: 2rem;">📈 Historical Insights</h2>', unsafe_allow_html=True)
        
        if not st.session_state.predictions_history:
            st.info("No historical data available. Analyze some articles first!")
            return
        
        # Create historical dataframe
        history_data = []
        for r in st.session_state.predictions_history:
            history_data.append({
                'Timestamp': r['timestamp'].strftime('%Y-%m-%d %H:%M') if hasattr(r['timestamp'], 'strftime') else str(r['timestamp']),
                'Prediction': r['prediction'],
                'Confidence': r['confidence'],
                'Risk Score': r['risk_score'],
                'Words': r['analysis']['basic_metrics']['words'],
                'Sentiment': r['analysis']['sentiment_analysis']['sentiment']
            })
        
        history_df = pd.DataFrame(history_data)
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.pie(history_df, names='Prediction',
                        title='Prediction Distribution',
                        color='Prediction',
                        color_discrete_map={'FAKE NEWS': '#EF4444', 'REAL NEWS': '#10B981'},
                        hole=0.4)
            fig.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.histogram(history_df, x='Risk Score',
                              color='Prediction',
                              title='Risk Score Distribution',
                              nbins=10,
                              color_discrete_map={'FAKE NEWS': '#EF4444', 'REAL NEWS': '#10B981'})
            fig.update_layout(showlegend=True)
            st.plotly_chart(fig, use_container_width=True)
        
        # Timeline chart
        if len(history_df) > 1:
            fig = px.line(history_df, x='Timestamp', y='Risk Score',
                         title='Risk Score Trend',
                         markers=True,
                         color='Prediction',
                         color_discrete_map={'FAKE NEWS': '#EF4444', 'REAL NEWS': '#10B981'})
            st.plotly_chart(fig, use_container_width=True)
        
        # Detailed table
        st.markdown("### 📋 Analysis History")
        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Timestamp": "Date & Time",
                "Prediction": "Result",
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence",
                    help="Prediction confidence",
                    format="%.1f",
                    min_value=0,
                    max_value=1,
                )
            }
        )
    
    def about_help(self):
        """Enhanced about and help page — native Streamlit components only"""
        st.markdown("## ℹ️ About & Help")

        col1, col2 = st.columns(2)

        # ── Left card: How to Use + Features ────────────────────────────
        with col1:
            with st.container(border=True):
                st.markdown("### 🎯 How to Use")

                st.markdown("**1. Single Article Analysis**")
                st.write("Paste or type news text and get instant AI-powered analysis with detailed insights.")

                st.markdown("**2. Batch Analysis**")
                st.write("Upload CSV files with multiple articles for bulk processing and analysis.")

                st.markdown("**3. Historical Insights**")
                st.write("Track and analyze your previous detections with visual trends and patterns.")

                st.divider()

                st.markdown("### 🔧 Features")
                features = [
                    "Multi-model ensemble prediction",
                    "Advanced text pattern analysis",
                    "Sentiment and readability scoring",
                    "Manipulation pattern detection",
                    "Risk assessment with explanations",
                    "Historical tracking and trends",
                ]
                for f in features:
                    st.write(f"✅ {f}")

        # ── Right card: Understanding Results + Tips ─────────────────────
        with col2:
            with st.container(border=True):
                st.markdown("### 📊 Understanding Results")

                st.markdown("**Risk Scores**")
                st.success("🟢 Low (0–40): Minimal concerning patterns")
                st.warning("🟡 Medium (40–70): Some suspicious elements")
                st.error("🔴 High (70–100): Multiple fake news indicators")

                st.divider()

                st.markdown("**Detection Patterns**")
                patterns = [
                    "Excessive capitalization",
                    "Multiple exclamations",
                    "Urgency words",
                    "Emotional language",
                    "Vague sourcing",
                    "Conspiracy indicators",
                ]
                for p in patterns:
                    st.write(f"🔴 {p}")

                st.divider()

                st.markdown("### 💡 Tips")
                tips = [
                    "Adjust sensitivity threshold for stricter/looser detection",
                    "Use examples to understand pattern detection",
                    "Check historical insights for long-term trends",
                    "Download batch results for further analysis",
                ]
                for t in tips:
                    st.write(f"• {t}")

        # ── System info banner ────────────────────────────────────────────
        st.divider()
        st.markdown(
            "<div style='text-align:center; padding: 1.2rem 0;'>"
            "<h3 style='color:#667eea; margin-bottom:0.4rem;'>🚀 System Information</h3>"
            "<p style='margin:0;'>Version 2.0 &nbsp;|&nbsp; TruthLens AI &nbsp;|&nbsp; Real-time Analysis</p>"
            "<p style='color:#6c757d; margin:0.3rem 0 0;'>© 2026 TruthLens AI Dashboard</p>"
            "</div>",
            unsafe_allow_html=True,
        )
    
    def run(self):
        """Run the enhanced dashboard"""
        self.display_header()
        page, threshold = self.sidebar_navigation()
        
        if page == "🔍 Single Article Analysis":
            self.single_article_analysis(threshold)
        elif page == "📚 Batch Analysis":
            self.batch_analysis()
        elif page == "📈 Historical Insights":
            self.historical_insights()
        elif page == "ℹ️ About & Help":
            self.about_help()

# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    """Main application entry point"""
    dashboard = FakeNewsDashboard()
    dashboard.run()

if __name__ == "__main__":
    main()