import faiss
import numpy as np
import pickle
import os
from typing import List, Tuple
from sentence_transformers import SentenceTransformer
from models import DocumentChunk, SearchResult
from config import EMBEDDING_MODEL, VECTOR_STORE_PATH

class VectorStore:
    """FAISS-based vector store for document chunks."""
    
    def __init__(self):
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        self.index = None
        self.chunks = []
        self.dimension = 384  # Dimension for all-MiniLM-L6-v2
        
    def create_embeddings(self, chunks: List[DocumentChunk]) -> np.ndarray:
        """Create embeddings for document chunks."""
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedding_model.encode(texts)
        return embeddings
    
    def build_index(self, chunks: List[DocumentChunk]):
        """Build FAISS index from document chunks."""
        self.chunks = chunks
        embeddings = self.create_embeddings(chunks)
        
        # Create FAISS index
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings.astype('float32'))
        
        print(f"Built index with {len(chunks)} chunks")
    
    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """Search for similar chunks."""
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")
        
        # Encode query
        query_embedding = self.embedding_model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                chunk = self.chunks[idx]
                result = SearchResult(
                    content=chunk.content,
                    score=float(score),
                    metadata=chunk.metadata
                )
                results.append(result)
        
        return results
    
    def save_index(self, path: str = None):
        """Save the FAISS index and chunks to disk."""
        if path is None:
            path = VECTOR_STORE_PATH
            
        os.makedirs(path, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, os.path.join(path, "faiss.index"))
        
        # Save chunks
        with open(os.path.join(path, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks, f)
        
        print(f"Saved index to {path}")
    
    def load_index(self, path: str = None):
        """Load the FAISS index and chunks from disk."""
        if path is None:
            path = VECTOR_STORE_PATH
            
        index_path = os.path.join(path, "faiss.index")
        chunks_path = os.path.join(path, "chunks.pkl")
        
        if os.path.exists(index_path) and os.path.exists(chunks_path):
            # Load FAISS index
            self.index = faiss.read_index(index_path)
            
            # Load chunks
            with open(chunks_path, "rb") as f:
                self.chunks = pickle.load(f)
            
            print(f"Loaded index from {path} with {len(self.chunks)} chunks")
            return True
        
        return False