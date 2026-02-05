import streamlit as st
import pdfplumber
import nltk
from transformers import pipeline
from nltk.tokenize import sent_tokenize
import pandas as pd
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import io
import base64

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Set page configuration
st.set_page_config(
    page_title="Document Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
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
""", unsafe_allow_html=True)

# Title and description
st.markdown('<div class="main-header">📄 Document Analyzer</div>', unsafe_allow_html=True)
st.markdown("Upload a PDF document to analyze its content, generate summaries, and extract insights.")

# Sidebar for configuration
st.sidebar.header("Analysis Configuration")
analysis_type = st.sidebar.selectbox(
    "Select Analysis Type",
    ["Full Analysis", "Summary Only", "Questions Only", "Text Extraction Only"]
)

# Advanced options
st.sidebar.subheader("Advanced Options")
max_summary_length = st.sidebar.slider("Max Summary Length", 50, 500, 150)
min_questions = st.sidebar.slider("Minimum Questions", 1, 10, 3)
word_limit = st.sidebar.slider("Passage Word Limit", 100, 500, 200)

# File uploader
uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

if uploaded_file is not None:
    # Create a temporary file to store the uploaded PDF
    with open("temp_document.pdf", "wb") as f:
        f.write(uploaded_file.getvalue())
    
    # Extract text from PDF
    with st.spinner("Extracting text from PDF..."):
        with pdfplumber.open("temp_document.pdf") as pdf:
            extracted_text = ""
            for page in pdf.pages:
                extracted_text += page.extract_text() + "\n"
    
    if extracted_text.strip():
        st.success("✅ PDF text extracted successfully!")
        
        # Display document info
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Pages", len(pdf.pages))
        
        with col2:
            word_count = len(extracted_text.split())
            st.metric("Word Count", f"{word_count:,}")
        
        with col3:
            char_count = len(extracted_text)
            st.metric("Character Count", f"{char_count:,}")
        
        with col4:
            sentences = sent_tokenize(extracted_text)
            st.metric("Sentence Count", len(sentences))
        
        # Text extraction section
        if analysis_type in ["Full Analysis", "Text Extraction Only"]:
            st.markdown('<div class="sub-header">📝 Extracted Text</div>', unsafe_allow_html=True)
            
            # Show first 1000 characters preview
            st.text_area("Text Preview (first 1000 characters)", 
                        extracted_text[:1000], 
                        height=200, 
                        disabled=True)
            
            # Download extracted text
            st.download_button(
                label="📥 Download Extracted Text",
                data=extracted_text,
                file_name="extracted_text.txt",
                mime="text/plain"
            )
        
        # Summary section
        if analysis_type in ["Full Analysis", "Summary Only"]:
            st.markdown('<div class="sub-header">📋 Document Summary</div>', unsafe_allow_html=True)
            
            with st.spinner("Generating summary..."):
                try:
                    # Load summarization model
                    summarizer = pipeline("summarization", model="t5-small")
                    
                    # Summarize the document
                    summary = summarizer(
                        extracted_text[:2000],  # Limit input length for faster processing
                        max_new_tokens=max_summary_length,
                        min_length=30,
                        do_sample=False
                    )
                    
                    summary_text = summary[0]['summary_text']
                    
                    st.markdown('<div class="analysis-card">', unsafe_allow_html=True)
                    st.write(summary_text)
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"Error generating summary: {e}")
                    st.info("Please ensure you have internet connection and the required models are available.")
        
        # Questions and Answers section
        if analysis_type in ["Full Analysis", "Questions Only"]:
            st.markdown('<div class="sub-header">❓ Questions & Answers</div>', unsafe_allow_html=True)
            
            with st.spinner("Generating questions and answers..."):
                try:
                    # Split text into passages
                    sentences = sent_tokenize(extracted_text)
                    passages = []
                    current_passage = ""
                    
                    for sentence in sentences:
                        if len(current_passage.split()) + len(sentence.split()) < word_limit:
                            current_passage += " " + sentence
                        else:
                            passages.append(current_passage.strip())
                            current_passage = sentence
                    if current_passage:
                        passages.append(current_passage.strip())
                    
                    # Load question generation and QA models
                    qg_pipeline = pipeline("text2text-generation", model="valhalla/t5-base-qg-hl")
                    qa_pipeline = pipeline("question-answering", model="deepset/roberta-base-squad2")
                    
                    # Generate questions for each passage first
                    st.markdown("### 📝 Generating Questions from Document Passages")
                    
                    for idx, passage in enumerate(passages):  # Process all passages in the document
                        with st.expander(f"**Passage {idx + 1}** (Length: {len(passage.split())} words)"):
                            st.write(passage[:500] + "..." if len(passage) > 500 else passage)
                            
                            # Generate questions for this passage
                            input_text = f"generate questions: {passage}"
                            results = qg_pipeline(input_text)
                            questions = results[0]['generated_text'].split('<sep>')
                            questions = [q.strip() for q in questions if q.strip()]
                            
                            # Ensure we have at least the minimum number of questions
                            if len(questions) < min_questions:
                                # If we don't have enough questions, try to generate more from different parts of the passage
                                passage_sentences = sent_tokenize(passage)
                                additional_questions = []
                                
                                # Try to generate more questions from sentence chunks
                                for i in range(len(passage_sentences)):
                                    if len(questions) >= min_questions:
                                        break
                                    # Take 2-3 sentences at a time to generate additional questions
                                    chunk_size = min(3, len(passage_sentences) - i)
                                    chunk = ' '.join(passage_sentences[i:i+chunk_size])
                                    if len(chunk.split()) > 10:  # Only process if chunk has meaningful content
                                        chunk_input = f"generate questions: {chunk}"
                                        chunk_results = qg_pipeline(chunk_input)
                                        chunk_questions = chunk_results[0]['generated_text'].split('<sep>')
                                        chunk_questions = [q.strip() for q in chunk_questions if q.strip()]
                                        additional_questions.extend(chunk_questions)
                                
                                # Combine original and additional questions
                                all_questions = questions + additional_questions
                                # Remove duplicates while preserving order
                                seen = set()
                                unique_questions = []
                                for q in all_questions:
                                    if q not in seen and q:
                                        seen.add(q)
                                        unique_questions.append(q)
                                
                                questions = unique_questions[:min_questions]
                            else:
                                questions = questions[:min_questions]
                            
                            if questions:
                                st.markdown(f"**Generated Questions ({len(questions)}):**")
                                for q_idx, question in enumerate(questions, 1):
                                    st.write(f"{q_idx}. {question}")
                                
                                # Now answer each question for this passage
                                st.markdown("**Answers:**")
                                for q_idx, question in enumerate(questions, 1):
                                    with st.spinner(f"Answering question {q_idx}..."):
                                        answer = qa_pipeline({'question': question, 'context': passage})
                                        st.success(f"**Q{q_idx}:** {question}")
                                        st.write(f"**A{q_idx}:** {answer['answer']}")
                                        st.write(f"**Confidence:** {answer['score']:.2%}")
                                        st.divider()
                            else:
                                st.info("No questions could be generated from this passage.")
                
                except Exception as e:
                    st.error(f"Error generating Q&A: {e}")
                    st.info("Please ensure you have internet connection and the required models are available.")
        
        # Text analysis section (only in full analysis)
        if analysis_type == "Full Analysis":
            st.markdown('<div class="sub-header">📊 Text Analysis</div>', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Word frequency analysis
                words = extracted_text.lower().split()
                word_freq = {}
                for word in words:
                    word = word.strip('.,!?";:()[]{}')
                    if len(word) > 3:  # Filter out short words
                        word_freq[word] = word_freq.get(word, 0) + 1
                
                # Top 10 most frequent words
                top_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:10]
                df_words = pd.DataFrame(top_words, columns=['Word', 'Frequency'])
                
                fig = px.bar(df_words, x='Word', y='Frequency', title="Top 10 Most Frequent Words")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Sentence length distribution
                sentence_lengths = [len(sentence.split()) for sentence in sentences]
                df_lengths = pd.DataFrame({'Sentence Length': sentence_lengths})
                
                fig = px.histogram(df_lengths, x='Sentence Length', nbins=20, title="Sentence Length Distribution")
                st.plotly_chart(fig, use_container_width=True)
            
    
    else:
        st.error("❌ No text could be extracted from the PDF. Please ensure it's not a scanned document.")
else:
    st.info("👆 Please upload a PDF file to begin analysis.")
    st.markdown("""
    ### Features:
    - 📄 **Text Extraction**: Extract text from PDF documents
    - 📋 **Document Summarization**: Generate concise summaries using AI
    - ❓ **Question Generation**: Automatically generate and answer questions
    - 📊 **Text Analysis**: Word frequency, sentence analysis, and word clouds
    - ☁️ **Visualizations**: Interactive charts and word clouds
    
    ### Supported Documents:
    - Text-based PDFs
    - Documents with selectable text
    - Note: Scanned PDFs may not work properly
    """)

# Footer
st.markdown("---")
st.markdown("Made with ❤️ using Streamlit and Transformers")