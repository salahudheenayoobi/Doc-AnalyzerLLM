"""
Core Analysis Module

This module contains the main functions for document analysis including
summarization, question generation, question answering, and text analysis.
"""

import nltk
from nltk.tokenize import sent_tokenize
from transformers import pipeline
from typing import List, Dict, Tuple, Optional
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import plotly.express as px


# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


def generate_summary(text: str, max_length: int = 150, min_length: int = 30) -> str:
    """
    Generate a summary of the given text using T5 model.
    
    Args:
        text (str): The text to summarize
        max_length (int): Maximum length of the summary
        min_length (int): Minimum length of the summary
        
    Returns:
        str: Generated summary
    """
    try:
        summarizer = pipeline("summarization", model="t5-small")
        summary = summarizer(
            text[:2000],  # Limit input length for faster processing
            max_new_tokens=max_length,
            min_length=min_length,
            do_sample=False
        )
        return summary[0]['summary_text']
    except Exception as e:
        raise Exception(f"Error generating summary: {str(e)}")


def split_text_into_passages(text: str, word_limit: int = 200) -> List[str]:
    """
    Split text into passages based on word limit.
    
    Args:
        text (str): The text to split
        word_limit (int): Maximum words per passage
        
    Returns:
        List[str]: List of text passages
    """
    sentences = sent_tokenize(text)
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
    
    return passages


def generate_questions(passage: str, min_questions: int = 3) -> List[str]:
    """
    Generate questions from a text passage using T5 model.
    
    Args:
        passage (str): The text passage to generate questions from
        min_questions (int): Minimum number of questions to generate
        
    Returns:
        List[str]: List of generated questions
    """
    try:
        qg_pipeline = pipeline("text2text-generation", model="valhalla/t5-base-qg-hl")
        input_text = f"generate questions: {passage}"
        results = qg_pipeline(input_text)
        questions = results[0]['generated_text'].split('<sep>')
        questions = [q.strip() for q in questions if q.strip()]
        
        # Ensure we have at least the minimum number of questions
        if len(questions) < min_questions:
            # Try to generate more questions from sentence chunks
            passage_sentences = sent_tokenize(passage)
            additional_questions = []
            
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
        
        return questions
    
    except Exception as e:
        raise Exception(f"Error generating questions: {str(e)}")


def answer_question(question: str, context: str) -> Dict[str, str]:
    """
    Answer a question using the given context.
    
    Args:
        question (str): The question to answer
        context (str): The context to use for answering
        
    Returns:
        Dict[str, str]: Dictionary containing answer and confidence score
    """
    try:
        qa_pipeline = pipeline("question-answering", model="deepset/roberta-base-squad2")
        answer = qa_pipeline({'question': question, 'context': context})
        
        return {
            'question': question,
            'answer': answer['answer'],
            'confidence': f"{answer['score']:.2%}"
        }
    except Exception as e:
        raise Exception(f"Error answering question: {str(e)}")


def answer_questions(questions: List[str], context: str) -> List[Dict[str, str]]:
    """
    Answer multiple questions using the given context.
    
    Args:
        questions (List[str]): List of questions to answer
        context (str): The context to use for answering
        
    Returns:
        List[Dict[str, str]]: List of dictionaries containing answers and confidence scores
    """
    answers = []
    for question in questions:
        try:
            answer = answer_question(question, context)
            answers.append(answer)
        except Exception as e:
            answers.append({
                'question': question,
                'answer': f"Error: {str(e)}",
                'confidence': "0%"
            })
    
    return answers


def analyze_text_frequency(text: str, min_word_length: int = 3) -> Dict[str, int]:
    """
    Analyze word frequency in text.
    
    Args:
        text (str): The text to analyze
        min_word_length (int): Minimum word length to include in analysis
        
    Returns:
        Dict[str, int]: Dictionary of word frequencies
    """
    words = text.lower().split()
    word_freq = {}
    
    for word in words:
        word = word.strip('.,!?";:()[]{}')
        if len(word) >= min_word_length:
            word_freq[word] = word_freq.get(word, 0) + 1
    
    return word_freq


def get_sentence_lengths(text: str) -> List[int]:
    """
    Get the lengths of all sentences in the text.
    
    Args:
        text (str): The text to analyze
        
    Returns:
        List[int]: List of sentence lengths
    """
    sentences = sent_tokenize(text)
    return [len(sentence.split()) for sentence in sentences]


def create_wordcloud(text: str, width: int = 800, height: int = 400) -> str:
    """
    Create a word cloud from text and return as base64 encoded image.
    
    Args:
        text (str): The text to create word cloud from
        width (int): Width of the word cloud
        height (int): Height of the word cloud
        
    Returns:
        str: Base64 encoded word cloud image
    """
    try:
        # Generate word cloud
        wordcloud = WordCloud(
            width=width,
            height=height,
            background_color='white',
            max_words=100,
            relative_scaling=0.5,
            random_state=42
        ).generate(text)
        
        # Convert to base64
        import base64
        import io
        
        buffer = io.BytesIO()
        wordcloud.to_image().save(buffer, format='PNG')
        buffer.seek(0)
        img_str = base64.b64encode(buffer.getvalue()).decode()
        
        return f"data:image/png;base64,{img_str}"
    
    except Exception as e:
        raise Exception(f"Error creating word cloud: {str(e)}")


def create_frequency_chart(word_freq: Dict[str, int], top_n: int = 10) -> str:
    """
    Create a frequency chart and return as HTML.
    
    Args:
        word_freq (Dict[str, int]): Dictionary of word frequencies
        top_n (int): Number of top words to display
        
    Returns:
        str: HTML representation of the chart
    """
    try:
        # Get top N words
        top_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:top_n]
        df = pd.DataFrame(top_words, columns=['Word', 'Frequency'])
        
        # Create plotly chart
        fig = px.bar(df, x='Word', y='Frequency', title="Top Word Frequencies")
        fig.update_layout(height=400)
        
        return fig.to_html(include_plotlyjs='cdn', full_html=False)
    
    except Exception as e:
        raise Exception(f"Error creating frequency chart: {str(e)}")


def create_sentence_length_chart(sentence_lengths: List[int]) -> str:
    """
    Create a sentence length distribution chart and return as HTML.
    
    Args:
        sentence_lengths (List[int]): List of sentence lengths
        
    Returns:
        str: HTML representation of the chart
    """
    try:
        df = pd.DataFrame({'Sentence Length': sentence_lengths})
        
        # Create histogram
        fig = px.histogram(df, x='Sentence Length', nbins=20, title="Sentence Length Distribution")
        fig.update_layout(height=400)
        
        return fig.to_html(include_plotlyjs='cdn', full_html=False)
    
    except Exception as e:
        raise Exception(f"Error creating sentence length chart: {str(e)}")


def analyze_document(document_text: str, max_summary_length: int = 150, 
                    min_questions: int = 3, word_limit: int = 200) -> Dict:
    """
    Perform comprehensive document analysis.
    
    Args:
        document_text (str): The text to analyze
        max_summary_length (int): Maximum length for summary
        min_questions (int): Minimum number of questions to generate
        word_limit (int): Word limit for text passages
        
    Returns:
        Dict: Comprehensive analysis results
    """
    results = {}
    
    # Generate summary
    try:
        results['summary'] = generate_summary(
            document_text, 
            max_length=max_summary_length
        )
    except Exception as e:
        results['summary'] = f"Error generating summary: {str(e)}"
    
    # Split into passages and generate Q&A
    passages = split_text_into_passages(document_text, word_limit)
    qa_results = []
    
    for idx, passage in enumerate(passages):
        try:
            questions = generate_questions(passage, min_questions)
            answers = answer_questions(questions, passage)
            
            qa_results.append({
                'passage_id': idx + 1,
                'passage': passage,
                'questions': answers
            })
        except Exception as e:
            qa_results.append({
                'passage_id': idx + 1,
                'passage': passage,
                'questions': [{'question': 'Error', 'answer': str(e), 'confidence': '0%'}]
            })
    
    results['qa_results'] = qa_results
    
    # Text analysis
    try:
        word_freq = analyze_text_frequency(document_text)
        sentence_lengths = get_sentence_lengths(document_text)
        
        results['analysis'] = {
            'word_count': len(document_text.split()),
            'char_count': len(document_text),
            'sentence_count': len(sentence_lengths),
            'word_frequency': word_freq,
            'sentence_lengths': sentence_lengths
        }
    except Exception as e:
        results['analysis'] = {'error': f"Error in text analysis: {str(e)}"}
    
    return results


if __name__ == "__main__":
    # Example usage
    with open("extracted_text.txt", "r", encoding="utf-8") as file:
        document_text = file.read()
    
    print("Document Analysis Example:")
    print("=" * 50)
    
    # Generate summary
    summary = generate_summary(document_text[:1000])
    print(f"Summary: {summary}")
    
    # Split into passages
    passages = split_text_into_passages(document_text, 200)
    print(f"\nSplit into {len(passages)} passages")
    
    # Generate questions for first passage
    if passages:
        questions = generate_questions(passages[0], 3)
        print(f"\nGenerated questions: {questions}")
        
        # Answer questions
        answers = answer_questions(questions, passages[0])
        for answer in answers:
            print(f"Q: {answer['question']}")
            print(f"A: {answer['answer']}")
            print(f"Confidence: {answer['confidence']}")
            print()