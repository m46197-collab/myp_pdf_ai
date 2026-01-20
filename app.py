from PyPDF2 import PdfReader

def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""

    for page in reader.pages:
        text += page.extract_text()

    return text

import streamlit as st
from transformers import pipeline
from PyPDF2 import PdfReader
import textwrap

# Initialize the summarizer model
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

# Function to extract text from a PDF
def extract_text_from_pdf(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

# Function to chunk text into smaller pieces for summarization
def chunk_text(text, max_chunk_words=800):
    words = text.split()
    chunks = []
    while len(words) > max_chunk_words:
        chunk = words[:max_chunk_words]
        chunks.append(" ".join(chunk))
        words = words[max_chunk_words:]
    if words:
        chunks.append(" ".join(words))  # Append remaining words as a final chunk
    return chunks

# Function to summarize a chunk of text
def summarize_chunk(chunk, bullet=False):
    try:
        # Summarize the chunk using the model
        summary = summarizer(chunk, max_length=300, min_length=150, do_sample=False)[0]['summary_text']
        
        # If bullet points are desired, return the summary in bullet-point form
        if bullet:
            return f"• {summary.strip()}"
        return summary.strip()
    
    except Exception as e:
        st.error(f"Error summarizing chunk: {str(e)}")
        return ""

# Function to summarize chunks sequentially
def summarize_chunks_sequential(chunks, bullet=False):
    summaries = []
    for i, chunk in enumerate(chunks):
        st.info(f"Summarizing chunk {i + 1}/{len(chunks)}...")
        summaries.append(summarize_chunk(chunk, bullet=bullet))
    return summaries

# Function to summarize the entire document in a hierarchical manner
def hierarchical_summary(text, max_chunk_words=800, bullet=False):
    # Chunk the text into smaller chunks
    chunks = chunk_text(text, max_chunk_words=max_chunk_words)
    
    # Summarize each chunk sequentially
    chunk_summaries = summarize_chunks_sequential(chunks, bullet=bullet)
    
    # Combine chunk summaries into a final summary
    final_summary = "\n".join(chunk_summaries)
    
    # Optionally: Further summarize the combined chunk summaries (for very large texts)
    final_summary = summarize_chunk(final_summary, bullet=bullet)
    
    return final_summary

# Streamlit app interface
st.title("PDF Summarization AI")

# Upload PDF
uploaded_file = st.file_uploader("Upload your PDF file", type="pdf")

if uploaded_file is not None:
    # Extract text from PDF
    pdf_text = extract_text_from_pdf(uploaded_file)
    st.write(f"Extracted {len(pdf_text)} characters of text from the PDF.")

    # Choose summarization method
    summarization_type = st.selectbox("Choose summarization type", ["Paragraph Summary", "Bullet Points"])
    
    # Adjust chunking and summarization settings
    max_chunk_words = st.slider("Max words per chunk", min_value=500, max_value=1000, value=800, step=100)

    if summarization_type == "Bullet Points":
        bullet = True
    else:
        bullet = False

    # Show summary result
    st.subheader("Summarized Content")
    final_summary = hierarchical_summary(pdf_text, max_chunk_words=max_chunk_words, bullet=bullet)
    st.write(final_summary)

    # Display a download link for the summarized content
    st.download_button("Download Summary", final_summary, file_name="summary.txt", mime="text/plain")
