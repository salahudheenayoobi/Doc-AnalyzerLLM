"""
Configuration module for Document Analyzer LLM
"""

import os
from typing import Dict, Any

# Application configuration
class AppConfig:
    """Application configuration settings"""
    
    # App metadata
    APP_NAME = "Document Analyzer LLM"
    APP_VERSION = "1.0.0"
    APP_DESCRIPTION = "A powerful web application for analyzing PDF documents using AI and machine learning"
    
    # Streamlit configuration
    STREAMLIT_CONFIG = {
        "page_title": "Document Analyzer",
        "page_icon": "📄",
        "layout": "wide",
        "initial_sidebar_state": "expanded"
    }
    
    # Analysis configuration defaults
    DEFAULT_MAX_SUMMARY_LENGTH = 150
    DEFAULT_MIN_QUESTIONS = 3
    DEFAULT_PASSAGE_WORD_LIMIT = 200
    
    # Analysis type options
    ANALYSIS_TYPES = [
        "Full Analysis",
        "Summary Only", 
        "Questions Only",
        "Text Extraction Only"
    ]
    
    # Slider limits
    SUMMARY_LENGTH_MIN = 50
    SUMMARY_LENGTH_MAX = 500
    MIN_QUESTIONS_MIN = 1
    MIN_QUESTIONS_MAX = 10
    PASSAGE_WORD_LIMIT_MIN = 100
    PASSAGE_WORD_LIMIT_MAX = 500
    
    # File processing limits
    MAX_FILE_SIZE_MB = 10
    MAX_TEXT_PREVIEW_CHARS = 1000
    MAX_SUMMARIZATION_CHARS = 2000
    
    # Model configuration
    MODELS = {
        "summarization": {
            "model_name": "t5-small",
            "max_new_tokens": 150,
            "min_length": 30,
            "do_sample": False
        },
        "question_generation": {
            "model_name": "valhalla/t5-base-qg-hl"
        },
        "question_answering": {
            "model_name": "deepset/roberta-base-squad2"
        }
    }
    
    # Visualization settings
    VISUALIZATION_CONFIG = {
        "wordcloud_width": 800,
        "wordcloud_height": 400,
        "bar_chart_color": "#1E88E5",
        "histogram_bins": 20
    }
    
    # NLTK configuration
    NLTK_DATA = ["punkt"]
    
    # File paths
    TEMP_FILE_PATH = "temp_document.pdf"
    DEFAULT_PDF_PATH = "document.pdf"
    DEFAULT_TEXT_PATH = "extracted_text.txt"
    
    # CSS styling
    CUSTOM_CSS = """
    <style>
        .main-header {
            font-size: 3rem;
            font-weight: bold;
            text-align: center;
            color: #1E88E5;
            margin-bottom: 2rem;
        }
        .sub-header {
            font-size: 1.5rem;
            font-weight: bold;
            color: #333;
            margin-top: 2rem;
            margin-bottom: 1rem;
        }
        .analysis-card {
            background-color: #f0f2f6;
            padding: 1rem;
            border-radius: 10px;
            margin-bottom: 1rem;
            border-left: 4px solid #1E88E5;
        }
        .metric-card {
            background-color: white;
            padding: 1rem;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            margin-bottom: 1rem;
        }
    </style>
    """


def get_analysis_config() -> Dict[str, Any]:
    """Get analysis configuration with default values"""
    return {
        "max_summary_length": AppConfig.DEFAULT_MAX_SUMMARY_LENGTH,
        "min_questions": AppConfig.DEFAULT_MIN_QUESTIONS,
        "word_limit": AppConfig.DEFAULT_PASSAGE_WORD_LIMIT
    }


def validate_file_size(file_size_mb: float) -> bool:
    """Validate file size is within limits"""
    return file_size_mb <= AppConfig.MAX_FILE_SIZE_MB


def get_model_config(model_type: str) -> Dict[str, Any]:
    """Get configuration for a specific model type"""
    if model_type in AppConfig.MODELS:
        return AppConfig.MODELS[model_type]
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def get_visualization_config() -> Dict[str, Any]:
    """Get visualization configuration"""
    return AppConfig.VISUALIZATION_CONFIG.copy()


def get_streamlit_config() -> Dict[str, Any]:
    """Get Streamlit configuration"""
    return AppConfig.STREAMLIT_CONFIG.copy()


# Environment-specific configurations
class DevelopmentConfig(AppConfig):
    """Development environment configuration"""
    DEBUG = True
    LOG_LEVEL = "DEBUG"


class ProductionConfig(AppConfig):
    """Production environment configuration"""
    DEBUG = False
    LOG_LEVEL = "INFO"


# Configuration factory
def get_config(env: str = "development") -> AppConfig:
    """Get configuration based on environment"""
    if env.lower() == "production":
        return ProductionConfig()
    else:
        return DevelopmentConfig()