# 🧠 Mistral Research Assistant

A sophisticated research assistant built to help users understand and explore Mistral AI's research papers through natural language questions. This application implements a comprehensive RAG (Retrieval-Augmented Generation) pipeline using LangChain, LangGraph, FAISS vector store, and Streamlit.

## 🚀 Features

- **Interactive Chat Interface**: Clean Streamlit UI for natural language queries about research papers
- **RAG Pipeline**: Semantic search through research papers using FAISS vector store
- **Agent Framework**: LangGraph-based workflow for intelligent query processing
- **Memory Support**: 3-turn conversation memory for contextual follow-ups
- **Source Attribution**: Clear citations and confidence scores
- **Follow-up Suggestions**: Smart suggestions for deeper exploration
- **Type Safety**: Pydantic models throughout for robust data handling
- **Emotional Intelligence**: Optional emotional response handling through LangGraph routing

## 🛠️ Technical Stack

- **Frontend**: Streamlit
- **LLM**: Mistral-7B-Instruct and other open models (via OpenRouter - FREE)
- **Embeddings**: all-MiniLM-L6-v2 (Sentence Transformers)
- **Vector Store**: FAISS (local storage)
- **Agent Framework**: LangChain + LangGraph
- **Data Models**: Pydantic v2
- **Document Processing**: PyMuPDF

## 📋 Requirements

- Python 3.12+
- OpenRouter API key (free tier available)
- Required Python packages (see Installation section)

## 🔧 Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd mistral-research-assistant
```

2. **Create a virtual environment** (optional but recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:

Using pip:
```bash
pip install -r requirements.txt
```

Or using uv (faster):
```bash
pip install uv
uv pip install -e .
```

4. **Set up environment variables**:
- Create a `.env` file in the project root directory
- Add your OpenRouter API key:
  ```
  OPENROUTER_API_KEY=<your-api-key>
  ```
- You can get a free API key from [OpenRouter](https://openrouter.ai/settings/keys)

## 🚀 Usage

### Streamlit Web App (Recommended)

Run the Streamlit application:
```bash
streamlit run streamlit_app.py
```

Open your browser to `http://localhost:8501` and start asking questions about the research papers!

### Command Line Interface

For testing or debugging, you can use the CLI:
```bash
python main.py
```

This provides two modes:
- Demo mode: Shows predefined questions and answers
- Interactive mode: Allows you to ask questions directly in the terminal

### LangGraph Visualization

To visualize the LangGraph workflow:

1. Run the Jupyter notebook:
```bash
jupyter notebook Langgraph-Visualise.ipynb
```

2. Or use the visualization directly in Python:
```python
from rag_agent import RAGAgent
from vector_store import VectorStore

# Initialize components
vector_store = VectorStore()
vector_store.load_index()
agent = RAGAgent(vector_store)

# Get and visualize the graph
graph = agent.get_graph()
graph.show()
```

## 🏗️ Project Architecture

```
📁 Project Structure
├── streamlit_app.py       # Main Streamlit application
├── main.py                # CLI alternative entry point
├── config.py              # Configuration settings
├── models.py              # Pydantic data models
├── document_processor.py  # PDF processing and chunking
├── vector_store.py        # FAISS vector store management
├── rag_agent.py           # LangGraph RAG agent
├── emotional_log.py       # Emotional response handler (optional)
├── langgraph_app.py       # Basic LangGraph demo
├── Langgraph-Visualise.ipynb  # Jupyter notebook for graph visualization
├── pyproject.toml         # Project metadata and dependencies
├── README.md              # Project documentation
└── .env                   # Environment variables (create this)
```

### Component Overview

1. **Document Processor**:
   - Extracts text from PDF research papers
   - Implements smart chunking with overlapping text segments
   - Adds metadata and tracking to chunks

2. **Vector Store**:
   - Manages FAISS index for semantic search
   - Creates embeddings using Sentence Transformers
   - Provides similarity search functions
   - Handles persistence of index and chunks

3. **RAG Agent**:
   - Implements LangGraph workflow for query processing
   - Maintains conversation memory
   - Orchestrates retrieval, context formatting, answer generation, and post-processing
   - Provides follow-up suggestions

4. **Streamlit UI**:
   - Implements clean, user-friendly interface
   - Manages session state
   - Displays conversation history with source attribution
   - Shows follow-up suggestions

### LangGraph Workflow

The core RAG pipeline is implemented as a LangGraph workflow with these nodes:

1. **retrieve**: Searches vector store for relevant document chunks
2. **format_context**: Combines retrieved chunks with conversation history
3. **generate_answer**: Prompts LLM with context and user query
4. **post_process**: Updates memory and generates follow-up suggestions

## 🔍 Implementation Details

### RAG Pipeline

The system uses a RAG (Retrieval-Augmented Generation) approach:

1. **Document Processing**:
   - PDF text extraction using PyMuPDF
   - Text cleaning and normalization
   - Chunking with configurable size and overlap
   - Metadata tracking (page numbers, section info)

2. **Retrieval**:
   - Sentence-Transformers embeddings (all-MiniLM-L6-v2)
   - FAISS vector store for efficient similarity search
   - Top-k retrieval with configurable parameters

3. **Answer Generation**:
   - Context assembly from retrieved chunks and conversation history
   - Specialized prompting for research paper analysis
   - Answer generation using Mistral-7B-Instruct via OpenRouter
   - Confidence scoring and source attribution

### Memory System

The assistant maintains conversation context through:

- Session-based memory tracking
- Configurable memory window (default: 3 turns)
- Storage of questions, answers, and source materials
- Context carryover for follow-up questions

### Type Safety

Pydantic models are used throughout the codebase:

- `DocumentChunk`: Represents a chunk of the research paper
- `QueryRequest`: User query request structure
- `SearchResult`: Search result from vector store
- `ConversationTurn`: A single conversation turn
- `AgentState`: State for the LangGraph agent
- `ResearchAssistantResponse`: Final response structure

## 🔧 Configuration

Key settings in `config.py`:

```python
# OpenRouter Configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Model Configuration
LLM_MODEL = "mistralai/mistral-7b-instruct:free"  # Free Mistral model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Sentence transformer model

# Vector Store Configuration
VECTOR_STORE_PATH = "./vector_store"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Memory Configuration
MEMORY_WINDOW = 3  # Keep last 3 conversations
```

## 🚨 Troubleshooting

### Common Issues

1. **OpenRouter API Key Error**:
   - Ensure your `.env` file has the correct API key
   - Verify the key is active on OpenRouter dashboard
   - Check that the `.env` file is in the correct location

2. **ImportError or ModuleNotFoundError**:
   - Ensure all dependencies are installed correctly
   - Try running `pip install -e .` to install project dependencies

3. **Vector Store Issues**:
   - If you encounter issues with the vector store, try deleting the `vector_store` directory and let the system rebuild it

4. **LangGraph Visualization**:
   - For visualization issues, ensure graphviz is installed:
     ```bash
     pip install graphviz
     ```
   - On macOS, you may need: `brew install graphviz`

### Performance Tips

- The vector store is cached locally after first build
- Adjust `CHUNK_SIZE` and `CHUNK_OVERLAP` based on available memory
- For better retrieval quality, consider using a more powerful embedding model

## 🎯 Sample Questions

Try asking questions like:

- "What is Magistral and how does it differ from other reasoning models?"
- "How does the GRPO algorithm work in this paper?"
- "What were the key performance results on AIME benchmarks?"
- "How did they implement multilingual reasoning capabilities?"
- "What infrastructure was used for large-scale RL training?"
- "Can you explain the reward shaping methodology?"

## 📈 Future Enhancements

- Support for multiple research papers
- Advanced filtering and search capabilities
- Export conversation history
- Integration with more LLM providers
- Enhanced visualization of paper structure
- Improved emotional intelligence routing

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve the assistant!

## 📄 License

This project is for educational and research purposes. Please respect the original research papers' copyright and Mistral AI's terms of service.

🔍 Technical Stack Used:

Frontend: Streamlit with custom CSS
LLM: Mistral-7B-Instruct (free via OpenRouter)
Embeddings: all-MiniLM-L6-v2 (Sentence Transformers)
Vector Store: FAISS (local, no external DB needed)
Agent: LangGraph state machine
Data: Pydantic v2 for type safety
Memory: Session-based conversation tracking

🎯 Ready for Demo:
The application is ready to demonstrate:

✅ Working UI with chat interface
✅ RAG queries with grounded responses
✅ LangGraph agent workflow
✅ Memory support for follow-ups
✅ Free Mistral model integration
✅ Source attribution and confidence scores

Everything is set up to run locally with no external database dependencies - just add your free OpenRouter API key and you're ready to go! The app will automatically build the vector index on first run and cache it for subsequent use.
