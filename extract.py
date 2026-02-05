"""
PDF Text Extraction Module

This module provides functionality to extract text from PDF documents
using pdfplumber library.
"""

import pdfplumber
from typing import Optional, Union


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text from a PDF file.
    
    Args:
        pdf_path (str): Path to the PDF file
        
    Returns:
        str: Extracted text from the PDF
        
    Raises:
        FileNotFoundError: If the PDF file doesn't exist
        Exception: If there's an error reading the PDF
    """
    try:
        with pdfplumber.open(pdf_path) as pdf:
            extracted_text = ""
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    extracted_text += page_text + "\n"
        
        return extracted_text.strip()
    
    except FileNotFoundError:
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    except Exception as e:
        raise Exception(f"Error extracting text from PDF: {str(e)}")


def save_extracted_text(text: str, output_path: str) -> None:
    """
    Save extracted text to a file.
    
    Args:
        text (str): The text to save
        output_path (str): Path where to save the text file
    """
    with open(output_path, "w", encoding="utf-8") as text_file:
        text_file.write(text)


def extract_and_save(pdf_path: str, output_path: str) -> str:
    """
    Extract text from PDF and save it to a text file.
    
    Args:
        pdf_path (str): Path to the PDF file
        output_path (str): Path where to save the extracted text
        
    Returns:
        str: The extracted text
    """
    extracted_text = extract_text_from_pdf(pdf_path)
    save_extracted_text(extracted_text, output_path)
    return extracted_text


if __name__ == "__main__":
    # Example usage
    pdf_path = "document.pdf"
    output_text_file = "extracted_text.txt"
    
    try:
        extracted_text = extract_and_save(pdf_path, output_text_file)
        print(f"Text extracted and saved to {output_text_file}")
        print(f"Extracted {len(extracted_text.split())} words")
    except Exception as e:
        print(f"Error: {e}")