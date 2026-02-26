# Advanced RAG System with Groq LLM

An advanced Retrieval-Augmented Generation (RAG) system featuring hybrid search, cross-encoder reranking, and Groq's powerful LLM.

## 🌟 Features

- **PDF Document Processing**: Load and process PDF documents
- **Hybrid Search**: Combines vector similarity (FAISS) and keyword search (BM25)
- **Cross-Encoder Reranking**: Improves relevance of retrieved chunks
- **Groq LLM Integration**: Fast inference with Llama 3.3 70B
- **Gradio Web UI**: User-friendly interface for document Q&A
- **CLI Mode**: Terminal-based interactive mode

## 📁 Project Structure

```
.
├── app.py              # Streamlit web UI (run this for the web interface)
├── llm.py              # Core RAG system implementation
├── requirements.txt    # Python dependencies
├── .env               # Environment variables (API keys)
└── README.md          # This file
```

## 🚀 Installation

1. **Clone or download this project**

2. **Create a virtual environment** (recommended):
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

4. **Set up your Groq API key**:
   - Get your API key from [Groq Console](https://console.groq.com)
   - Create a `.env` file in the project root:
     ```
     GROQ_API_KEY=your_api_key_here
     ```

## 💻 Usage

### Option 1:  Web UI (Recommended)

Run the web interface:
```powershell
streamlit run app.py
```

Then:
1. Open your browser to `http://127.0.0.1:7860`
2. Upload a PDF document
3. Wait for processing
4. Ask questions about the document

### Option 2: CLI Mode

Run the terminal interface:
```powershell
python llm.py
```

Or load a PDF directly:
```powershell
python llm.py path/to/your/document.pdf
```

## 🔧 Configuration

You can customize the RAG system in `app.py` or `llm.py`:

```python
rag = AdvancedRAGSystem(
    chunk_size=800,        # Size of text chunks
    chunk_overlap=150,     # Overlap between chunks
    vector_k=10,          # Results from vector search
    bm25_k=10,            # Results from BM25 search
    final_k=5,            # Final results after reranking
    vector_weight=0.5     # Weight for vector vs BM25 (0-1)
)
```

## 📝 Example Questions

- "What is the main topic of this document?"
- "Can you summarize the key points?"
- "What are the conclusions?"
- "What does the document say about [specific topic]?"

## 🛠️ Technologies Used

- **LangChain**: Document processing and text splitting
- **FAISS**: Vector similarity search
- **BM25**: Keyword-based search
- **Sentence Transformers**: Embeddings and reranking
- **Groq**: Fast LLM inference
- **Streamlit**: Web UI framework

## 📄 License

This project is open source and available for educational purposes.

## 🐛 Troubleshooting

**Issue**: "GROQ_API_KEY not found"
- **Solution**: Make sure you created a `.env` file with your API key

**Issue**: Module not found errors
- **Solution**: Make sure all dependencies are installed: `pip install -r requirements.txt`

**Issue**: Out of memory
- **Solution**: Reduce `chunk_size` or `final_k` in the configuration

## 🤝 Contributing

Feel free to open issues or submit pull requests for improvements!

