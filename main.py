"""
Mistral Research Assistant - Main Entry Point

This is an alternative entry point that demonstrates the core RAG functionality
without Streamlit, useful for testing and debugging.
"""

import os
from document_processor import DocumentProcessor
from vector_store import VectorStore
from rag_agent import RAGAgent
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

def setup_assistant():
    """Setup the research assistant components."""
    print("🔧 Setting up Mistral Research Assistant...")
    
    # Initialize components
    vector_store = VectorStore()
    
    # Try to load existing index, otherwise build new one
    if not vector_store.load_index():
        print("📚 Building vector index from research paper PDF...")
        
        # Path to the PDF file (adjust as needed)
        pdf_path = os.path.join(os.path.dirname(__file__), "data", "mistral-research-paper.pdf")
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found at {pdf_path}")
        
        processor = DocumentProcessor()
        text = processor.extract_text_from_pdf(pdf_path)
        chunks = processor.chunk_text(text)
        
        vector_store.build_index(chunks)
        vector_store.save_index()
    
    # Initialize RAG agent
    rag_agent = RAGAgent(vector_store)
    print("✅ Research assistant ready!")
    
    return rag_agent

def demo_conversation(rag_agent):
    """Demo conversation with the research assistant."""
    session_id = "demo_session"
    
    questions = [
        "What is Magistral?",
        "How does GRPO differ from PPO?",
        "What were the main contributions of this paper?",
        "Can you tell me more about the performance results?"
    ]
    
    print("\n🎯 Demo Conversation:")
    print("=" * 50)
    
    for question in questions:
        print(f"\n🙋 User: {question}")
        
        try:
            response = rag_agent.query(question, session_id)
            print(f"🤖 Assistant: {response.answer}")
            print(f"📚 Sources: {', '.join(response.sources)}")
            print(f"🎯 Confidence: {response.confidence:.1%}")
            
            if response.follow_up_suggestions:
                print(f"💭 Follow-ups: {', '.join(response.follow_up_suggestions[:2])}")
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
        
        print("-" * 40)

def interactive_mode(rag_agent):
    """Interactive mode for asking questions."""
    session_id = "interactive_session"
    
    print("\n🗣️  Interactive Mode - Ask questions about the Mistral paper!")
    print("Type 'quit' to exit")
    print("=" * 60)
    
    while True:
        try:
            question = input("\n🙋 Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            1
            if not question:
                continue
            
            print("🤔 Thinking...")
            response = rag_agent.query(question, session_id)
            
            print(f"\n🤖 Assistant: {response.answer}")
            print(f"\n📚 Sources: {', '.join(response.sources)}")
            print(f"🎯 Confidence: {response.confidence:.1%}")
            
            if response.follow_up_suggestions:
                print(f"\n💭 Follow-up suggestions:")
                for i, suggestion in enumerate(response.follow_up_suggestions[:3], 1):
                    print(f"   {i}. {suggestion}")
        
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}")

def main():
    """Main function."""
    print("🧠 Mistral Research Assistant")
    print("Built with LangChain, LangGraph, and Pydantic")
    print("Using OpenRouter for LLM and Sentence Transformers for embeddings")
    
    # Check environment
    if not os.getenv('OPENROUTER_API_KEY'):
        print("\n❌ Error: OPENROUTER_API_KEY not found in environment")
        print("Please set up your .env file with your OpenRouter API key")
        return
    
    try:
        # Setup assistant
        rag_agent = setup_assistant()
        
        # Choose mode
        print("\nChoose mode:")
        print("1. Demo conversation")
        print("2. Interactive mode")
        
        choice = input("Enter choice (1 or 2): ").strip()
        
        if choice == "1":
            demo_conversation(rag_agent)
        elif choice == "2":
            interactive_mode(rag_agent)
        else:
            print("Invalid choice. Running demo conversation...")
            demo_conversation(rag_agent)
    
    except Exception as e:
        print(f"❌ Fatal error: {str(e)}")

if __name__ == "__main__":
    main()



    
# import os
# from getpass import getpass

# os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY") or getpass(
#     "Enter OpenAI API Key: "
# )

# openai_model = "gpt-4o-mini"

# from langchain_openai import ChatOpenAI

# # For normal accurate responses
# llm = ChatOpenAI(temperature=0.0, model=openai_model)

# # For unique creative responses
# creative_llm = ChatOpenAI(temperature=0.9, model=openai_model)



# def main():
#     print("Hello from mistral-research-assistant!")


# if __name__ == "__main__":
#     main()
