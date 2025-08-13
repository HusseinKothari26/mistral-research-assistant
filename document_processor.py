import fitz  # PyMuPDF
import re
from typing import List
from models import DocumentChunk
from config import CHUNK_SIZE, CHUNK_OVERLAP

class DocumentProcessor:
    """Processes the Mistral research paper PDF into chunks."""
    
    def __init__(self):
        self.chunk_size = CHUNK_SIZE
        self.chunk_overlap = CHUNK_OVERLAP
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF file."""
        doc = fitz.open(pdf_path)
        text = ""
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text += f"\n--- Page {page_num + 1} ---\n"
            text += page.get_text()
        
        doc.close()
        return text
    
    def extract_text_from_document(self, document_content: str) -> str:
        """Extract text from the provided document content."""
        # Clean up the text
        text = self._clean_text(document_content)
        return text
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove page headers/footers patterns
        text = re.sub(r'arXiv:\d+\.\d+v\d+.*?\n', '', text)
        # Normalize quotes
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")
        return text.strip()
    
    def chunk_text(self, text: str) -> List[DocumentChunk]:
        """Split text into overlapping chunks."""
        chunks = []
        words = text.split()
        
        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk_words = words[i:i + self.chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            # Create chunk with metadata
            chunk = DocumentChunk(
                content=chunk_text,
                chunk_id=f"chunk_{i//self.chunk_size}",
                metadata={
                    "start_index": i,
                    "end_index": min(i + self.chunk_size, len(words)),
                    "word_count": len(chunk_words)
                }
            )
            chunks.append(chunk)
        
        return chunks
    
    def extract_sections(self, text: str) -> dict:
        """Extract major sections from the paper."""
        sections = {}
        
        # Define section patterns
        section_patterns = {
            "abstract": r"Abstract\s*(.*?)(?=\n1\s+Introduction|\nIntroduction)",
            "introduction": r"(?:1\s+)?Introduction\s*(.*?)(?=\n2\s+|\nMethodology|\nMethods)",
            "methodology": r"(?:2\s+)?(?:Methodology|Methods)\s*(.*?)(?=\n3\s+|\nInfrastructure|\nExperiment)",
            "infrastructure": r"(?:3\s+)?Infrastructure\s*(.*?)(?=\n4\s+|\nData|\nExperiment)",
            "experiments": r"(?:4\s+|5\s+)?(?:Experiment|Results)\s*(.*?)(?=\n6\s+|\nAnalysis|\nConclusion)",
            "conclusion": r"(?:8\s+|9\s+)?Conclusion\s*(.*?)(?=\nReferences|\nCore contributors|$)"
        }
        
        for section_name, pattern in section_patterns.items():
            match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            if match:
                sections[section_name] = match.group(1).strip()
        
        return sections