from typing import Dict, Any
from langchain.llms.base import LLM
from langchain.schema import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from models import AgentState, ConversationTurn, ResearchAssistantResponse
from vector_store import VectorStore
from document_processor import DocumentProcessor
from config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, LLM_MODEL, MEMORY_WINDOW
import openai
import json
from pydantic import Field  # Import Field for explicit attribute definition
import streamlit as st  # Import Streamlit for session state management

class OpenRouterLLM(LLM):
    """Custom LLM wrapper for OpenRouter API."""
    
    model: str = Field(default=LLM_MODEL)  # Explicitly define the model attribute
    client: Any = Field(default=None)  # Explicitly define the client attribute
    
    def __init__(self, model: str = LLM_MODEL):
        super().__init__()
        self.model = model
        self.client = openai.OpenAI(  # Initialize the client
            api_key=OPENROUTER_API_KEY,
            base_url=OPENROUTER_BASE_URL
        )
    
    def _call(self, prompt: str, stop=None, **kwargs) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1000,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error calling LLM: {str(e)}"
    
    @property
    def _llm_type(self) -> str:
        return "openrouter"

class RAGAgent:  
    """LangGraph-based RAG agent for the Mistral research assistant."""
    
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.llm = OpenRouterLLM()
        self.graph = self._build_graph()
        self.memory = {}  # Session-based memory
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("retrieve", self._retrieve_documents)
        workflow.add_node("format_context", self._format_context)
        workflow.add_node("generate_answer", self._generate_answer)
        workflow.add_node("post_process", self._post_process)
        
        # Add edges
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "format_context")
        workflow.add_edge("format_context", "generate_answer")
        workflow.add_edge("generate_answer", "post_process")
        workflow.add_edge("post_process", END)
        
        return workflow.compile()
    
    def _retrieve_documents(self, state: AgentState) -> Dict[str, Any]:
        """Retrieve relevant documents from vector store."""
        try:
            results = self.vector_store.search(state.query, top_k=5)
            state.retrieved_docs = results
            print(f"Retrieved {len(results)} documents")
        except Exception as e:
            print(f"Error retrieving documents: {e}")
            state.retrieved_docs = []
        
        return {"retrieved_docs": state.retrieved_docs}
    
    def _format_context(self, state: AgentState) -> Dict[str, Any]:
        """Format retrieved documents into context."""
        context_parts = []
        
        # Add memory context if available
        if state.session_id in self.memory:
            recent_conversations = self.memory[state.session_id][-MEMORY_WINDOW:]
            if recent_conversations:
                context_parts.append("=== PREVIOUS CONVERSATION ===")
                for conv in recent_conversations:
                    context_parts.append(f"Q: {conv.question}")
                    context_parts.append(f"A: {conv.answer}")
                context_parts.append("=== CURRENT CONTEXT ===")
        
        # Add retrieved documents
        for i, doc in enumerate(state.retrieved_docs):
            context_parts.append(f"[Source {i+1}] {doc.content}")
        
        state.context = "\n\n".join(context_parts)
        # print(f"Current context: {state.context}")
        return {"context": state.context}
    
    def _generate_answer(self, state: AgentState) -> Dict[str, Any]:
        """Generate answer using LLM."""
        prompt = self._create_prompt(state.query, state.context)
        # print(f"Current context: {state.query}")
        # print(f"Current context: {state.context}")
        try:
            response = self.llm._call(prompt)
            state.answer = response
        except Exception as e:
            state.answer = f"I apologize, but I encountered an error generating a response: {str(e)}"
        
        return {"answer": state.answer}
    
    def _post_process(self, state: AgentState) -> Dict[str, Any]:
        """Post-process the response and update memory."""
        # Update memory
        if state.session_id not in self.memory:
            self.memory[state.session_id] = []
        
        conversation_turn = ConversationTurn(
            question=state.query,
            answer=state.answer,
            sources=[f"Source {i+1}" for i in range(len(state.retrieved_docs))]
        )
        
        self.memory[state.session_id].append(conversation_turn)
        
        # Keep only recent conversations
        if len(self.memory[state.session_id]) > MEMORY_WINDOW * 2:
            self.memory[state.session_id] = self.memory[state.session_id][-MEMORY_WINDOW:]
        
        return {"conversation_history": self.memory[state.session_id]}
    
    def _create_prompt(self, query: str, context: str) -> str:
        """Create the prompt for the LLM."""
        return f"""You are a research assistant specialized in the Mistral AI research paper about "Magistral" - their first reasoning model. 

Use the following context from the research paper to answer the user's question. Be accurate, concise, and cite specific details from the paper when possible.

CONTEXT:
{context}

QUESTION: {query}

Please provide a helpful answer based on the research paper. If the context doesn't contain enough information to fully answer the question, say so clearly. Focus on:
- Technical accuracy based on the paper
- Specific details about Magistral, RLVR, GRPO, or other concepts mentioned
- Practical implications of the research
- Clear explanations of complex concepts

ANSWER:"""
    
    def query(self, question: str, session_id: str) -> ResearchAssistantResponse:
        """Process a user query through the RAG pipeline."""
        # Create initial state
        state = AgentState(
            query=question,
            session_id=session_id,
            conversation_history=self.memory.get(session_id, [])
        )
        
        # Run the graph
        result = self.graph.invoke(state)
        
        # Extract sources
        sources = [f"Retrieved {len(result.get('retrieved_docs', []))} relevant passages from the Mistral paper"]
        
        # Generate follow-up suggestions
        follow_ups = self._generate_follow_ups(question, result.get('answer', ''))
        
        return ResearchAssistantResponse(
            answer=result.get('answer', 'I apologize, but I could not generate a response.'),
            sources=sources,
            confidence=0.8 if result.get('retrieved_docs') else 0.3,
            follow_up_suggestions=follow_ups
        )
    
    def _generate_follow_ups(self, question: str, answer: str) -> list:
        """Generate follow-up question suggestions."""
        base_suggestions = [
            "Can you explain more about the GRPO algorithm?",
            "How does Magistral compare to other reasoning models?",
            "What were the key technical innovations in this work?",
            "What are the performance results on different benchmarks?",
            "How does the multilingual capability work?"
        ]
        
        # Simple heuristic to suggest relevant follow-ups
        question_lower = question.lower()
        if "grpo" in question_lower or "algorithm" in question_lower:
            return ["How does GRPO differ from PPO?", "What modifications were made to the standard GRPO?"]
        elif "performance" in question_lower or "results" in question_lower:
            return ["What benchmarks were used for evaluation?", "How does it compare to DeepSeek-R1?"]
        elif "multilingual" in question_lower:
            return ["How many languages does Magistral support?", "What was the language consistency reward?"]
        else:
            return base_suggestions[:3]

    def get_graph(self):
        """Return the compiled LangGraph workflow for visualization."""
        return self.graph

class MistralResearchApp:
    def __init__(self):
        self.initialize_session_state()
        self.setup_components()

    def initialize_session_state(self):
        """Initialize session state variables."""
        if 'session_id' not in st.session_state:
            st.session_state.session_id = "streamlit_session"
        if 'conversation_history' not in st.session_state:
            st.session_state.conversation_history = []
        if 'vector_store_ready' not in st.session_state:
            st.session_state.vector_store_ready = False
        if 'rag_agent' not in st.session_state:
            st.session_state.rag_agent = None

    def setup_components(self):
        """Setup the RAG components."""
        if not st.session_state.vector_store_ready:
            # Build vector store and RAG agent
            vector_store = VectorStore()
            # Try to load index, else build from sample content
            if not vector_store.load_index():
                processor = DocumentProcessor()
                # You can replace this with actual PDF loading logic
                document_content = "Magistral ... (sample or loaded from PDF)"
                text = processor.extract_text_from_document(document_content)
                chunks = processor.chunk_text(text)
                vector_store.build_index(chunks)
                vector_store.save_index()
            st.session_state.rag_agent = RAGAgent(vector_store)
            st.session_state.vector_store_ready = True

    def handle_user_input(self):
        user_question = st.text_input("Ask a question about the paper:", key="user_question")
        if st.button("ASK"):
            if user_question:
                rag_agent = st.session_state.rag_agent
                session_id = st.session_state.session_id
                response = rag_agent.query(user_question, session_id)
                st.session_state.conversation_history.append({
                    "question": user_question,
                    "answer": response.answer,
                    "sources": response.sources,
                    "confidence": response.confidence,
                    "follow_ups": response.follow_up_suggestions
                })
                st.session_state.user_question = ""  # Clear input

    def render_chat_interface(self):
        self.handle_user_input()
        for turn in st.session_state.conversation_history:
            st.markdown(f"**You:** {turn['question']}")
            st.markdown(f"**Assistant:** {turn['answer']}")
            st.markdown(f"**Sources:** {', '.join(turn['sources'])}")
            st.markdown(f"**Confidence:** {turn['confidence']:.1%}")
            if turn['follow_ups']:
                st.markdown("**Follow-up suggestions:**")
                for suggestion in turn['follow_ups']:
                    st.markdown(f"- {suggestion}")

    def run(self):
        self.render_chat_interface()