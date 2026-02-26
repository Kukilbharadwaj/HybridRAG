"""

import os
from typing import List, Tuple
from dataclasses import dataclass

# PDF Loading
from langchain_community.document_loaders.pdf import PyPDFLoader

# Text Splitting
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Vector Store
from langchain_community.vectorstores import FAISS

# BM25 for keyword search
from rank_bm25 import BM25Okapi

# Reranking
from sentence_transformers import CrossEncoder

# Groq LLM
from groq import Groq

# Environment variables
from dotenv import load_dotenv

# Utilities
import numpy as np
from pathlib import Path

# Load environment variables
load_dotenv()


@dataclass
class RetrievedChunk:
    """Represents a retrieved document chunk with its score"""
    content: str
    page_number: int
    score: float
    source: str  # 'vector', 'bm25', or 'hybrid'


class AdvancedRAGSystem:
    """
    Advanced RAG System with:
    - Hybrid Search (Vector + BM25)
    - Cross-Encoder Reranking
    - Groq LLM for generation
    """
    
    def __init__(
        self,
        groq_api_key: str = None,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        llm_model: str = "llama-3.3-70b-versatile",
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        vector_k: int = 10,
        bm25_k: int = 10,
        final_k: int = 5,
        vector_weight: float = 0.5
    ):
        """
        Initialize the Advanced RAG System
        
        Args:
            groq_api_key: Groq API key (uses env var if not provided)
            embedding_model: HuggingFace embedding model name
            reranker_model: Cross-encoder model for reranking
            llm_model: Groq model name
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            vector_k: Number of results from vector search
            bm25_k: Number of results from BM25 search
            final_k: Final number of chunks after reranking
            vector_weight: Weight for vector search in hybrid (0-1)
        """
        # API Key
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY is required. Set it in .env file or pass it directly.")
        
        # Initialize Groq client
        self.groq_client = Groq(api_key=self.groq_api_key)
        self.llm_model = llm_model
        
        # Chunking parameters
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Retrieval parameters
        self.vector_k = vector_k
        self.bm25_k = bm25_k
        self.final_k = final_k
        self.vector_weight = vector_weight
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
        
        # Initialize embedding model
        print(f"Loading embedding model: {embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Initialize reranker
        print(f"Loading reranker model: {reranker_model}")
        self.reranker = CrossEncoder(reranker_model, max_length=512)
        
        # Storage
        self.vectorstore = None
        self.bm25 = None
        self.chunks = []
        self.chunk_texts = []
        self.is_loaded = False
        
        print("RAG System initialized successfully!")
    
    def load_pdf(self, pdf_path: str) -> int:
        """
        Load and process a PDF document
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Number of chunks created
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
        print(f"\n{'='*50}")
        print(f"Loading PDF: {pdf_path.name}")
        print(f"{'='*50}")
        
        # Load PDF
        loader = PyPDFLoader(str(pdf_path))
        documents = loader.load()
        print(f"Pages loaded: {len(documents)}")
        
        # Split into chunks
        self.chunks = self.text_splitter.split_documents(documents)
        self.chunk_texts = [chunk.page_content for chunk in self.chunks]
        print(f"Chunks created: {len(self.chunks)}")
        
        # Create vector store
        print("Creating vector embeddings...")
        self.vectorstore = FAISS.from_documents(self.chunks, self.embeddings)
        
        # Create BM25 index
        print("Building BM25 index...")
        tokenized_chunks = [text.lower().split() for text in self.chunk_texts]
        self.bm25 = BM25Okapi(tokenized_chunks)
        
        self.is_loaded = True
        print(f"\nDocument processed successfully!")
        print(f"Ready to answer questions about: {pdf_path.name}")
        
        return len(self.chunks)
    
    def _vector_search(self, query: str, k: int) -> List[Tuple[int, float]]:
        """Perform vector similarity search"""
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        # Find indices and normalize scores
        indices_scores = []
        for doc, score in results:
            try:
                idx = self.chunk_texts.index(doc.page_content)
                # FAISS returns L2 distance, convert to similarity
                similarity = 1 / (1 + score)
                indices_scores.append((idx, similarity))
            except ValueError:
                continue
        return indices_scores
    
    def _bm25_search(self, query: str, k: int) -> List[Tuple[int, float]]:
        """Perform BM25 keyword search"""
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top k indices
        top_indices = np.argsort(scores)[::-1][:k]
        
        # Normalize scores
        max_score = max(scores) if max(scores) > 0 else 1
        indices_scores = [(int(idx), scores[idx] / max_score) for idx in top_indices if scores[idx] > 0]
        
        return indices_scores
    
    def _hybrid_search(self, query: str) -> List[Tuple[int, float]]:
        """
        Combine vector and BM25 search with Reciprocal Rank Fusion (RRF)
        """
        vector_results = self._vector_search(query, self.vector_k)
        bm25_results = self._bm25_search(query, self.bm25_k)
        
        # Reciprocal Rank Fusion
        k_rrf = 60  # RRF constant
        scores = {}
        
        # Add vector search scores
        for rank, (idx, _) in enumerate(vector_results):
            scores[idx] = scores.get(idx, 0) + self.vector_weight / (k_rrf + rank + 1)
        
        # Add BM25 scores
        for rank, (idx, _) in enumerate(bm25_results):
            scores[idx] = scores.get(idx, 0) + (1 - self.vector_weight) / (k_rrf + rank + 1)
        
        # Sort by combined score
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_results
    
    def _rerank(self, query: str, candidates: List[Tuple[int, float]]) -> List[RetrievedChunk]:
        """
        Rerank candidates using cross-encoder
        """
        if not candidates:
            return []
        
        # Prepare pairs for reranking
        pairs = [(query, self.chunk_texts[idx]) for idx, _ in candidates]
        
        # Get reranker scores
        rerank_scores = self.reranker.predict(pairs)
        
        # Combine with original indices
        reranked = []
        for i, (idx, _) in enumerate(candidates):
            chunk = self.chunks[idx]
            page_num = chunk.metadata.get('page', 0) + 1
            reranked.append(RetrievedChunk(
                content=self.chunk_texts[idx],
                page_number=page_num,
                score=float(rerank_scores[i]),
                source='hybrid'
            ))
        
        # Sort by reranker score
        reranked.sort(key=lambda x: x.score, reverse=True)
        
        return reranked[:self.final_k]
    
    def retrieve(self, query: str) -> List[RetrievedChunk]:
        """
        Full retrieval pipeline: Hybrid Search -> Reranking
        
        Args:
            query: User query
            
        Returns:
            List of retrieved and reranked chunks
        """
        if not self.is_loaded:
            raise RuntimeError("No document loaded. Call load_pdf() first.")
        
        # Hybrid search
        candidates = self._hybrid_search(query)
        
        # Rerank
        reranked_chunks = self._rerank(query, candidates)
        
        return reranked_chunks
    
    def _build_prompt(self, query: str, chunks: List[RetrievedChunk]) -> str:
        """Build the prompt for the LLM"""
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(f"[Source {i} - Page {chunk.page_number}]\n{chunk.content}")
        
        context = "\n\n---\n\n".join(context_parts)
        
        prompt = f"""You are a helpful AI assistant. Answer the user's question based ONLY on the provided context.

INSTRUCTIONS:
1. Use ONLY the information from the context below to answer
2. If the answer is not in the context, say "I cannot find this information in the document"
3. Be specific and cite the page numbers when possible
4. Provide a comprehensive but concise answer

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""
        
        return prompt
    
    def generate_answer(self, query: str, chunks: List[RetrievedChunk]) -> str:
        """
        Generate answer using Groq LLM
        
        Args:
            query: User question
            chunks: Retrieved context chunks
            
        Returns:
            Generated answer
        """
        prompt = self._build_prompt(query, chunks)
        
        try:
            response = self.groq_client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that answers questions based on provided document context. Be accurate and cite sources when possible."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                model=self.llm_model,
                temperature=0.3,
                max_tokens=1024
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def query(self, question: str, show_sources: bool = True) -> str:
        """
        Full RAG pipeline: Retrieve -> Rerank -> Generate
        
        Args:
            question: User question
            show_sources: Whether to show source information
            
        Returns:
            Generated answer with optional sources
        """
        if not self.is_loaded:
            return "Please load a PDF document first using load_pdf()"
        
        # Retrieve relevant chunks
        chunks = self.retrieve(question)
        
        if not chunks:
            return "No relevant information found in the document."
        
        # Generate answer
        answer = self.generate_answer(question, chunks)
        
        # Add sources if requested
        if show_sources:
            sources = "\n\n📚 **Sources:**\n"
            for i, chunk in enumerate(chunks, 1):
                sources += f"  [{i}] Page {chunk.page_number} (relevance: {chunk.score:.3f})\n"
            answer += sources
        
        return answer


def interactive_session(rag: AdvancedRAGSystem):
    """Run an interactive Q&A session"""
    print("\n" + "="*60)
    print("🤖 ADVANCED RAG SYSTEM - Interactive Mode")
    print("="*60)
    print("Commands:")
    print("  'load <path>'  - Load a new PDF document")
    print("  'quit' or 'exit' - Exit the session")
    print("  Any other text - Ask a question about the document")
    print("="*60 + "\n")
    
    while True:
        try:
            user_input = input("\n📝 You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if user_input.lower().startswith('load '):
                pdf_path = user_input[5:].strip()
                try:
                    rag.load_pdf(pdf_path)
                except Exception as e:
                    print(f"❌ Error loading PDF: {e}")
                continue
            
            if not rag.is_loaded:
                print("⚠️ Please load a PDF first: load <path_to_pdf>")
                continue
            
            print("\n🔍 Searching and analyzing...")
            answer = rag.query(user_input)
            print(f"\n🤖 Assistant:\n{answer}")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


def main():
    """Main entry point for CLI mode"""
    import sys
    
    # Check for API key
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("⚠️ GROQ_API_KEY not found in .env file.")
        api_key = input("Enter your Groq API key: ").strip()
        if not api_key:
            print("❌ API key is required. Exiting.")
            sys.exit(1)
    
    # Initialize RAG system for CLI
    print("\n🚀 Initializing Advanced RAG System...")
    rag = AdvancedRAGSystem(
        groq_api_key=api_key,
        chunk_size=800,
        chunk_overlap=150,
        vector_k=10,
        bm25_k=10,
        final_k=5,
        vector_weight=0.5
    )
    
    # Check if PDF path provided as argument
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
        try:
            rag.load_pdf(pdf_path)
        except Exception as e:
            print(f"❌ Error loading PDF: {e}")
    
    # Start interactive session
    interactive_session(rag)


if __name__ == "__main__":
    main()