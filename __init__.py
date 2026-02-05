"""
Document Analyzer LLM Package

A powerful web application for analyzing PDF documents using AI and machine learning.
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"
__description__ = "A powerful web application for analyzing PDF documents using AI and machine learning"

# Import main modules for easy access
from .config import AppConfig, get_config
from .extract import extract_text_from_pdf
from .main import (
    generate_summary,
    generate_questions,
    answer_questions,
    analyze_text
)

# Package metadata
__all__ = [
    'AppConfig',
    'get_config',
    'extract_text_from_pdf', 
    'generate_summary',
    'generate_questions',
    'answer_questions',
    'analyze_text'
]


def get_version():
    """Get the current version of the package"""
    return __version__


def get_author():
    """Get the author of the package"""
    return __author__


def get_description():
    """Get the description of the package"""
    return __description__


# Initialize package
def init_package():
    """Initialize the package and perform basic setup"""
    import nltk
    
    # Download required NLTK data
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("Downloading NLTK data...")
        nltk.download('punkt')
    
    print(f"Document Analyzer LLM v{__version__} initialized successfully!")


if __name__ == "__main__":
    init_package()