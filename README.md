# Document Analyzer LLM

A powerful web application for analyzing PDF documents using AI and machine learning. Extract text, generate summaries, create questions and answers, and perform comprehensive text analysis.

## Features

- 📄 **Text Extraction**: Extract text from PDF documents using pdfplumber
- 📋 **Document Summarization**: Generate concise summaries using T5 transformer models
- ❓ **Question Generation**: Automatically generate and answer questions from document content
- 📊 **Text Analysis**: Word frequency analysis, sentence length distribution, and word clouds
- ☁️ **Interactive Visualizations**: Plotly charts and word cloud visualizations
- 🎨 **Modern UI**: Beautiful Streamlit interface with responsive design

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup


2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download NLTK data:
```python
python -c "import nltk; nltk.download('punkt')"
```

4. Run the application:
```bash
streamlit run app.py
```

## Usage

1. Open your browser and navigate to `http://localhost:8501`
2. Upload a PDF document using the file uploader
3. Select the type of analysis you want to perform:
   - **Full Analysis**: Complete analysis including text extraction, summary, Q&A, and visualizations
   - **Summary Only**: Generate document summary only
   - **Questions Only**: Generate questions and answers only
   - **Text Extraction Only**: Extract and download raw text only
4. Configure advanced options:
   - Max Summary Length: Control the length of generated summaries
   - Minimum Questions: Set the number of questions to generate
   - Passage Word Limit: Control text chunking for question generation
5. View and download results

## Project Structure

```
Doc-AnalyzerLLM/
├── app.py              # Main Streamlit application
├── extract.py          # PDF text extraction script
├── main.py            # Core analysis functions
├── requirements.txt    # Python dependencies
├── README.md          # Project documentation
├── .gitignore         # Git ignore file
├── setup.py           # Package setup script
├── config.py          # Configuration management
├── document.pdf       # Sample PDF document
├── extracted_text.txt # Sample extracted text
└── temp_document.pdf  # Temporary file for processing
```

## Dependencies

### Core Libraries
- **Streamlit**: Web framework for the user interface
- **pdfplumber**: PDF text extraction
- **transformers**: AI models for summarization and question generation
- **torch**: PyTorch for deep learning models

### Text Processing
- **nltk**: Natural language processing toolkit
- **pandas**: Data manipulation and analysis
- **matplotlib**: Static plotting library

### Visualization
- **plotly**: Interactive charts and graphs
- **wordcloud**: Word cloud generation

## Models Used

- **T5-Small**: For document summarization
- **T5-Base-QG-HL**: For question generation
- **RoBERTa-Base-SQuAD2**: For question answering

## Configuration

The application can be configured through the sidebar options:

- **Analysis Type**: Choose the type of analysis to perform
- **Max Summary Length**: Control summary output length (50-500 tokens)
- **Minimum Questions**: Set number of questions to generate (1-10)
- **Passage Word Limit**: Control text chunking for processing (100-500 words)

## Troubleshooting

### Common Issues

1. **Model Download Failures**: Ensure you have internet connection for downloading transformer models
2. **PDF Processing Errors**: The application works best with text-based PDFs, not scanned images
3. **Memory Issues**: Large documents may require more RAM for processing

### Performance Tips

- For large documents, consider using shorter word limits for better performance
- Summaries are generated from the first 2000 characters for faster processing
- Questions are generated from text chunks to maintain context

## Development

### Running Tests

```bash
# Run the application in development mode
streamlit run app.py --server.port 8501 --server.headless false
```

### Adding New Features

1. Modify the core analysis functions in `main.py`
2. Update the Streamlit interface in `app.py`
3. Add new dependencies to `requirements.txt` if needed
4. Update this README with feature documentation

## Contributing


## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

For questions, suggestions, or support, please open an issue in the repository.

## Acknowledgments

- [Streamlit](https://streamlit.io/) for the excellent web framework
- [Hugging Face](https://huggingface.co/) for the transformer models
