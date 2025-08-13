# 🧠 Mistral Research Assistant

An intelligent research assistant built to help you explore and understand Mistral AI's "Magistral" paper - their first reasoning model. This application demonstrates a complete RAG (Retrieval-Augmented Generation) pipeline using LangChain, LangGraph, and Pydantic.

## 🚀 Features

- **Interactive Chat Interface**: Clean Streamlit UI for natural language queries
- **RAG Pipeline**: Semantic search through the research paper using FAISS vector store
- **Agent Framework**: LangGraph-based workflow for intelligent query processing
- **Memory Support**: 3-turn conversation memory for contextual follow-ups
- **Source Attribution**: Clear citations and confidence scores
- **Follow-up Suggestions**: Smart suggestions for deeper exploration
- **Type Safety**: Pydantic models throughout for robust data handling

## 🛠️ Technical Stack

- **Frontend**: Streamlit
- **LLM**: Mistral-7B-Instruct (via OpenRouter - FREE)
- **Embeddings**: all-MiniLM-L6-v2 (Sentence Transformers)
- **Vector Store**: FAISS (local storage)
- **Agent Framework**: LangChain + LangGraph
- **Data Models**: Pydantic v2
- **Document Processing**: PyMuPDF

## 📋 Requirements

- Python 3.8+
- OpenRouter API key (free tier available)
- ~2GB RAM for embeddings and vector store

## 🔧 Installation

1. **Clone the repository**:
```bash
git clone <your-repo-url>
cd mistral-research-assistant
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Set up environment variables**:
```bash
cp .env.example .env
# Edit .env and add your OpenRouter API key
```

4. **Get OpenRouter API Key**:
   - Sign up at [OpenRouter](https://openrouter.ai/settings/keys)
   - Get a free API key
   - Add it to your `.env` file

## 🚀 Usage

### Streamlit Web App (Recommended)

```bash
streamlit run streamlit_app.py
```

Open your browser to `http://localhost:8501` and start asking questions about the Mistral paper!

### Command Line Interface

```bash
python main.py
```

Choose between demo mode or interactive mode to explore the assistant.

## 🎯 Sample Questions

Try asking questions like:

- "What is Magistral and how does it differ from other reasoning models?"
- "How does the GRPO algorithm work in this paper?"
- "What were the key performance results on AIME benchmarks?"
- "How did they implement multilingual reasoning capabilities?"
- "What infrastructure was used for large-scale RL training?"
- "Can you explain the reward shaping methodology?"

## 🏗️ Architecture

```
📁 Project Structure
├── streamlit_app.py      # Main Streamlit application
├── main.py              # CLI alternative entry point
├── config.py            # Configuration settings
├── models.py            # Pydantic data models
├── document_processor.py # PDF processing and chunking
├── vector_store.py      # FAISS vector store management
├── rag_agent.py         # LangGraph RAG agent
├── requirements.txt     # Python dependencies
├── .env.example        # Environment variables template
└── README.md           # This file
```

### Component Overview

1. **Document Processor**: Extracts and chunks the research paper
2. **Vector Store**: Manages FAISS index for semantic search
3. **RAG Agent**: LangGraph workflow for query processing
4. **Memory System**: Session-based conversation tracking
5. **UI Layer**: Streamlit interface with chat functionality

### LangGraph Workflow

```
Query Input → Document Retrieval → Context Formatting → Answer Generation → Post-processing → Response
```

## 🔍 Key Features Demonstrated

### 1. RAG Pipeline
- Document chunking with overlap
- Semantic embeddings using Sentence Transformers
- FAISS vector search for retrieval
- Context-aware answer generation

### 2. Agent Framework (LangGraph)
- State-based workflow management
- Modular node architecture
- Error handling and recovery
- Memory integration

### 3. Memory Support
- Session-based conversation tracking
- 3-turn memory window
- Context carryover for follow-ups
- Conversation history management

### 4. Type Safety (Pydantic)
- Structured data models
- Input validation
- Response formatting
- Error handling

## 🎛️ Configuration

Key settings in `config.py`:

```python
LLM_MODEL = "mistralai/mistral-7b-instruct:free"  # OpenRouter model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"              # Sentence transformer
CHUNK_SIZE = 1000                                 # Document chunk size
MEMORY_WINDOW = 3                                 # Conversation memory
```

## 🔧 Development with AI Tools

This project was developed using:
- **GitHub Copilot**: For code completion and suggestions
- **ChatGPT/Claude**: For architecture decisions and debugging
- **AI-assisted debugging**: For error resolution and optimization

## 🚨 Troubleshooting

### Common Issues

1. **OpenRouter API Key Error**:
   - Ensure your `.env` file has the correct API key
   - Verify the key is active on OpenRouter dashboard

2. **Memory Issues**:
   - Reduce `CHUNK_SIZE` in config.py
   - Use a smaller embedding model if needed

3. **Slow Performance**:
   - First run builds the vector index (one-time setup)
   - Subsequent runs load the pre-built index

### Performance Tips

- Vector store is cached locally after first build
- Use GPU if available for faster embeddings
- Adjust chunk size based on available memory

## 📊 Demo Walkthrough

The application demonstrates:

1. **RAG Query Processing**: Shows document retrieval and answer generation
2. **Agent Workflow**: LangGraph nodes processing queries step-by-step
3. **Memory Integration**: Follow-up questions with context awareness
4. **Source Attribution**: Clear citations from the research paper
5. **Interactive UI**: Clean Streamlit interface with conversation history

## 🔬 Technical Highlights

- **Zero-cost LLM**: Uses free Mistral model via OpenRouter
- **Local Vector Store**: No external database dependencies
- **Type-safe Pipeline**: Pydantic models ensure data integrity
- **Modular Architecture**: Easy to extend and modify
- **Memory Efficient**: Optimized chunking and embedding strategies

## 📈 Future Enhancements

- Support for multiple research papers
- Advanced filtering and search capabilities
- Export conversation history
- Integration with more LLM providers
- Enhanced visualization of paper structure

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve the assistant!

## 📄 License

This project is for educational and research purposes. Please respect the original research paper's copyright and Mistral AI's terms of service.