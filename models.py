from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class DocumentChunk(BaseModel):
    """Represents a chunk of the research paper."""
    content: str = Field(..., description="The text content of the chunk")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Metadata about the chunk")
    chunk_id: str = Field(..., description="Unique identifier for the chunk")
    page_number: Optional[int] = Field(None, description="Page number in the original document")

class QueryRequest(BaseModel):
    """User query request."""
    question: str = Field(..., description="The user's question about the paper")
    session_id: str = Field(..., description="Session identifier for memory tracking")

class SearchResult(BaseModel):
    """Search result from vector store."""
    content: str = Field(..., description="The retrieved content")
    score: float = Field(..., description="Similarity score")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Associated metadata")

class ConversationTurn(BaseModel):
    """A single conversation turn."""
    question: str = Field(..., description="User's question")
    answer: str = Field(..., description="Assistant's answer")
    sources: List[str] = Field(default_factory=list, description="Source chunks used")
    timestamp: datetime = Field(default_factory=datetime.now, description="When this turn occurred")

class AgentState(BaseModel):
    """State for the LangGraph agent."""
    query: str = Field(..., description="Current user query")
    session_id: str = Field(..., description="Session identifier")
    retrieved_docs: List[SearchResult] = Field(default_factory=list, description="Retrieved documents")
    context: str = Field(default="", description="Formatted context from retrieved docs")
    answer: str = Field(default="", description="Generated answer")
    conversation_history: List[ConversationTurn] = Field(default_factory=list, description="Previous conversations")
    
class ResearchAssistantResponse(BaseModel):
    """Final response from the research assistant."""
    answer: str = Field(..., description="The assistant's response")
    sources: List[str] = Field(default_factory=list, description="Source materials referenced")
    confidence: float = Field(default=0.0, description="Confidence in the answer (0-1)")
    follow_up_suggestions: List[str] = Field(default_factory=list, description="Suggested follow-up questions")