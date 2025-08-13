import streamlit as st
import uuid
import os
from document_processor import DocumentProcessor
from vector_store import VectorStore
from rag_agent import RAGAgent
from models import QueryRequest

# Page configuration
st.set_page_config(
    page_title="Mistral Research Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #FF6B6B;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .user-message {
        background-color: #E3F2FD;
        border-left: 5px solid #2196F3;
    }
    .assistant-message {
        background-color: #F1F8E9;
        border-left: 5px solid #4CAF50;
    }
    .source-info {
        background-color: #FFF3E0;
        padding: 0.5rem;
        border-radius: 5px;
        margin-top: 0.5rem;
        font-size: 0.9rem;
    }
    .follow-up-suggestions {
        background-color: #F5F5F5;
        padding: 1rem;
        border-radius: 10px;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

class MistralResearchApp:
    def __init__(self):
        self.initialize_session_state()
        self.setup_components()
    
    def initialize_session_state(self):
        """Initialize session state variables."""
        if 'session_id' not in st.session_state:
            st.session_state.session_id = str(uuid.uuid4())
        
        if 'conversation_history' not in st.session_state:
            st.session_state.conversation_history = []
        
        if 'vector_store_ready' not in st.session_state:
            st.session_state.vector_store_ready = False
        
        if 'rag_agent' not in st.session_state:
            st.session_state.rag_agent = None
    
    def setup_components(self):
        """Setup the RAG components."""
        if not st.session_state.vector_store_ready:
            with st.spinner("Setting up the research assistant..."):
                try:
                    # Initialize vector store
                    vector_store = VectorStore()
                    
                    # Try to load existing index
                    if not vector_store.load_index():
                        st.info("Building vector index from the research paper... This may take a moment.")
                        self.build_vector_store(vector_store)
                    
                    # Initialize RAG agent
                    st.session_state.rag_agent = RAGAgent(vector_store)
                    st.session_state.vector_store_ready = True
                    st.success("Research assistant is ready!")
                    
                except Exception as e:
                    st.error(f"Error setting up components: {str(e)}")
                    st.stop()
    
    def build_vector_store(self, vector_store):
        """Build the vector store from the document content."""
        # Use the document content provided in the user's message
        document_content = """arXiv:2506.10910v1 [cs.CL] 12 Jun 2025
Magistral
Abstract
We introduce Magistral, Mistral's first reasoning model and our own scalable reinforcement learning (RL) pipeline. Instead of relying on existing implementations and RL traces distilled from prior models, we follow a ground up approach, relying solely on our own models and infrastructure. Notably, we demonstrate a stack that enabled us to explore the limits of pure RL training of LLMs, present a simple method to force the reasoning language of the model, and show that RL on text data alone maintains most of the initial checkpoint's capabilities. We find that RL on text maintains or improves multimodal understanding, instruction following and function calling. We present Magistral Medium, trained for reasoning on top of Mistral Medium 3 with RL alone, and we open-source Magistral Small (Apache 2.0) which further includes cold-start data from Magistral Medium.

1 Introduction
Enhancing the reasoning abilities of large language models (LLMs) has emerged as a key frontier in modern AI research. Reasoning models such as o1 [Jaech et al., 2024] differ widely from classic chatbots, leveraging longer chains-of-thought to improve performance on complex tasks. The seminal work by DeepSeek-AI et al. [2025] gave the community crucial insights on the Reinforcement Learning from Verifiable Rewards (RLVR) recipe, for creating reasoning models at scale.

In this paper, we introduce Mistral's first reasoning models: Magistral Small and Magistral Medium, based on the Mistral Small 3 and Mistral Medium 3 models respectively, and outline our proposed RLVR framework in detail. The key contributions of our paper are the following:

• We present in detail how we trained Magistral Medium with RL alone, with no distillation from pre-existing reasoning models, yielding a nearly 50% boost in AIME-24 (pass@1).
• We discuss in depth the infrastructure and design choices that enable large-scale online RL. Our asynchronous system enables fast, continuous RL training by updating generators frequently without interrupting them, balancing efficiency with on-policyness.
• We present a simple yet effective strategy to make the model multilingual, where both the chain-of-thought and the final response are written in the user's language.
• We contribute insights that add to, or contradict, existing RLVR literature, for example on whether RL can improve upon the distillation SFT baseline for small models. We also show that multimodal reasoning capabilities emerge with online RL with textual data on top of a multimodal model. We share the results of our unsuccessful experiments.
• We release the weights of Magistral Small (24B) under the Apache 2 license."""
        
        processor = DocumentProcessor()
        text = processor.extract_text_from_document(document_content)
        chunks = processor.chunk_text(text)
        
        vector_store.build_index(chunks)
        vector_store.save_index()
    
    def render_header(self):
        """Render the app header."""
        st.markdown('<h1 class="main-header">🧠 Mistral Research Assistant</h1>', unsafe_allow_html=True)
        st.markdown("""
        <div style="text-align: center; margin-bottom: 2rem;">
            <p><strong>Explore the Magistral paper through natural language queries</strong></p>
            <p>Ask questions about Mistral's first reasoning model, RLVR methodology, performance results, and more!</p>
        </div>
        """, unsafe_allow_html=True)
    
    def render_sidebar(self):
        """Render the sidebar with information and controls."""
        with st.sidebar:
            st.header("📊 Research Paper Info")
            st.info("""
            **Paper**: Magistral - Mistral's First Reasoning Model
            **Authors**: Mistral AI Team
            **arXiv**: 2506.10910v1
            **Date**: June 12, 2025
            """)
            
            st.header("🔧 Technical Stack")
            st.markdown("""
            - **LLM**: Mistral-7B-Instruct (OpenRouter)
            - **Embeddings**: all-MiniLM-L6-v2
            - **Vector Store**: FAISS
            - **Framework**: LangChain + LangGraph
            - **Memory**: 3-turn conversation window
            """)
            
            st.header("💡 Sample Questions")
            sample_questions = [
                "What is Magistral and how does it differ from other reasoning models?",
                "How does the GRPO algorithm work?",
                "What were the key performance results on AIME benchmarks?",
                "How did they implement multilingual reasoning?",
                "What infrastructure was used for large-scale RL training?"
            ]
            
            for question in sample_questions:
                if st.button(question, key=f"sample_{hash(question)}"):
                    st.session_state.user_input = question
                    st.rerun()
            
            if st.button("🗑️ Clear Conversation"):
                st.session_state.conversation_history = []
                st.rerun()
    
    def render_chat_interface(self):
        """Render the main chat interface."""
        # Display conversation history
        for i, (question, response) in enumerate(st.session_state.conversation_history):
            # User message
            st.markdown(f"""
            <div class="chat-message user-message">
                <strong>🙋 You:</strong><br>
                {question}
            </div>
            """, unsafe_allow_html=True)
            
            # Assistant message
            st.markdown(f"""
            <div class="chat-message assistant-message">
                <strong>🤖 Assistant:</strong><br>
                {response.answer}
            </div>
            """, unsafe_allow_html=True)
            
            # Source information
            if response.sources:
                st.markdown(f"""
                <div class="source-info">
                    <strong>📚 Sources:</strong> {', '.join(response.sources)}<br>
                    <strong>🎯 Confidence:</strong> {response.confidence:.1%}
                </div>
                """, unsafe_allow_html=True)
            
            # Follow-up suggestions
            if response.follow_up_suggestions:
                st.markdown(f"""
                <div class="follow-up-suggestions">
                    <strong>💭 Follow-up suggestions:</strong>
                    <ul>
                        {''.join([f'<li>{suggestion}</li>' for suggestion in response.follow_up_suggestions])}
                    </ul>
                </div>
                """, unsafe_allow_html=True)
    
    def handle_user_input(self):
        """Handle user input and generate response."""
        # Input form
        with st.form("question_form", clear_on_submit=True):
            user_input = st.text_area(
                "Ask a question about the Mistral research paper:",
                height=100,
                placeholder="e.g., How does the GRPO algorithm differ from standard PPO?",
                value=st.session_state.get('user_input', '')
            )
            
            col1, col2, col3 = st.columns([1, 1, 4])
            with col1:
                submit_button = st.form_submit_button("🚀 Ask", use_container_width=True)
            with col2:
                clear_input = st.form_submit_button("🗑️ Clear", use_container_width=True)
        
        # Clear the prefilled input after use
        if 'user_input' in st.session_state:
            del st.session_state.user_input
        
        if submit_button and user_input.strip():
            if st.session_state.rag_agent is None:
                st.error("Research assistant is not ready. Please refresh the page.")
                return
            
            with st.spinner("🤔 Thinking..."):
                try:
                    # Query the RAG agent
                    response = st.session_state.rag_agent.query(
                        user_input, 
                        st.session_state.session_id
                    )
                    
                    # Add to conversation history
                    st.session_state.conversation_history.append((user_input, response))
                    
                    # Rerun to show the new response
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Error processing your question: {str(e)}")
    
    def render_footer(self):
        """Render the footer with additional information."""
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **🔬 About this Demo**
            - Built with LangChain & LangGraph
            - Uses free Mistral-7B via OpenRouter
            - Local FAISS vector storage
            """)
        
        with col2:
            st.markdown("""
            **📈 Features**
            - RAG-based question answering
            - 3-turn conversation memory
            - Source attribution
            - Follow-up suggestions
            """)
        
        with col3:
            st.markdown("""
            **🔧 Technical Details**
            - Pydantic models for type safety
            - Asynchronous agent workflow
            - Semantic search with embeddings
            - Chunk-based document processing
            """)
    
    def run(self):
        """Run the Streamlit app."""
        self.render_header()
        
        # Create main layout
        col1, col2 = st.columns([3, 1])
        
        with col2:
            self.render_sidebar()
        
        with col1:
            # Show setup status
            if not st.session_state.vector_store_ready:
                st.warning("⚠️ Setting up research assistant...")
                return
            
            # Main chat interface
            self.render_chat_interface()
            self.handle_user_input()
        
        self.render_footer()

# Environment setup reminder
def check_environment():
    """Check if required environment variables are set."""
    required_vars = ['OPENROUTER_API_KEY']
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        st.error(f"""
        ❌ **Missing Environment Variables**: {', '.join(missing_vars)}
        
        Please set up your environment:
        1. Create a `.env` file in your project directory
        2. Add: `OPENROUTER_API_KEY=your_api_key_here`
        3. Get your free API key from: https://openrouter.ai/settings/keys
        """)
        st.stop()

def main():
    """Main application entry point."""
    check_environment()
    app = MistralResearchApp()
    app.run()

if __name__ == "__main__":
    main()