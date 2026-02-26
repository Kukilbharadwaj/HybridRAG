"""
Streamlit UI for Advanced RAG System
"""

import os
import streamlit as st
import tempfile
from pathlib import Path
from dotenv import load_dotenv
from llm import AdvancedRAGSystem

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Advanced RAG System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


def initialize_session_state():
    """Initialize Streamlit session state"""
    if 'rag' not in st.session_state:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            st.error(
                "⚠️ GROQ_API_KEY not found in environment variables. "
                "Please create a .env file with your API key."
            )
            st.stop()
        
        # Initialize RAG system
        st.session_state.rag = AdvancedRAGSystem(
            groq_api_key=api_key,
            chunk_size=800,
            chunk_overlap=150,
            vector_k=10,
            bm25_k=10,
            final_k=5,
            vector_weight=0.5
        )
    
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    if 'pdf_loaded' not in st.session_state:
        st.session_state.pdf_loaded = False
    
    if 'pdf_name' not in st.session_state:
        st.session_state.pdf_name = ""


def main():
    """Main application"""
    initialize_session_state()
    
    # Header
    st.title("🤖 Advanced RAG System with Groq LLM")
    
    st.markdown("""
    **Features:**
    - 📄 PDF document processing
    - 🔍 Hybrid search (Vector + BM25)
    - 🎯 Cross-encoder reranking
    - 💬 Powered by Groq's Llama model
    """)
    
    # Sidebar for PDF upload
    with st.sidebar:
        st.header("📤 Upload PDF Document")
        
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=['pdf'],
            help="Upload a PDF document to analyze"
        )
        
        if uploaded_file is not None:
            if st.button("🚀 Process PDF", type="primary", use_container_width=True):
                with st.spinner("Processing PDF..."):
                    try:
                        # Save uploaded file to temporary location
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                            tmp_file.write(uploaded_file.getvalue())
                            tmp_path = tmp_file.name
                        
                        # Load the PDF
                        num_chunks = st.session_state.rag.load_pdf(tmp_path)
                        
                        # Update session state
                        st.session_state.pdf_loaded = True
                        st.session_state.pdf_name = uploaded_file.name
                        
                        # Clean up temp file
                        Path(tmp_path).unlink()
                        
                        st.success(
                            f"✅ PDF loaded successfully!\n\n"
                            f"📄 File: {uploaded_file.name}\n\n"
                            f"📊 Created {num_chunks} chunks\n\n"
                            f"💡 You can now ask questions!"
                        )
                    except Exception as e:
                        st.error(f"❌ Error loading PDF: {str(e)}")
        
        # Display status
        st.divider()
        if st.session_state.pdf_loaded:
            st.success(f"📄 Document loaded: {st.session_state.pdf_name}")
        else:
            st.info("👆 Upload a PDF to get started")
        
        # Clear conversation button
        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        
        st.divider()
        st.markdown("**Note:** Your Groq API key is loaded from the `.env` file.")
    
    # Main chat interface
    st.header("💬 Ask Questions")
    
    # Display example questions if no messages
    if len(st.session_state.messages) == 0:
        st.markdown("### Example Questions:")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📝 What is the main topic?", use_container_width=True):
                if st.session_state.pdf_loaded:
                    st.session_state.messages.append({
                        "role": "user",
                        "content": "What is the main topic of this document?"
                    })
                    st.rerun()
        
        with col2:
            if st.button("📋 Summarize key points", use_container_width=True):
                if st.session_state.pdf_loaded:
                    st.session_state.messages.append({
                        "role": "user",
                        "content": "Can you summarize the key points?"
                    })
                    st.rerun()
        
        with col3:
            if st.button("🎯 What are the conclusions?", use_container_width=True):
                if st.session_state.pdf_loaded:
                    st.session_state.messages.append({
                        "role": "user",
                        "content": "What are the conclusions?"
                    })
                    st.rerun()
        
        st.divider()
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about the document..."):
        if not st.session_state.pdf_loaded:
            st.warning("⚠️ Please upload and process a PDF document first.")
        else:
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        answer = st.session_state.rag.query(prompt, show_sources=True)
                        st.markdown(answer)
                        st.session_state.messages.append({"role": "assistant", "content": answer})
                    except Exception as e:
                        error_msg = f"❌ Error: {str(e)}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "content": error_msg})


if __name__ == "__main__":
    main()
