# HRPolicyRAGAssistant — Agentic RAG-Based HR Policy Assistant

An AI-powered HR Policy Assistant that answers employee questions using company HR policy documents. It uses Retrieval-Augmented Generation (RAG), hybrid search, reranking, and a LangGraph-powered agent to generate context-aware answers.

## Features

- **Document Processing:** Supports PDF, DOCX, PPTX, and TXT documents.
- **Local Embeddings:** Generates document embeddings using Hugging Face `all-MiniLM-L6-v2`.
- **Vector Database:** Uses persistent local Qdrant storage.
- **Hybrid Retrieval:** Combines dense vector search with sparse BM25 retrieval.
- **Reranking:** Uses a CrossEncoder model to improve the relevance of retrieved documents.
- **AI Agent:** Implements an agent workflow using LangGraph.
- **LLM Integration:** Uses Groq-hosted inference with `openai/gpt-oss-20b`.
- **Interactive Interface:** Provides a Streamlit application for asking HR policy questions.
- **CLI Support:** Includes a command-line interface for testing the assistant.

## Architecture

```text
HR Policy Documents
        |
        v
Document Processing
(PDF / DOCX / PPTX / TXT)
        |
        v
Text Splitting
        |
        v
Hugging Face Embeddings
        |
        v
Local Qdrant Vector Database
        |
        v
Hybrid Retrieval
(Dense + BM25)
        |
        v
CrossEncoder Reranking
        |
        v
LangGraph Agent
        |
        v
Groq LLM
        |
        v
Context-Aware Answer
```

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| LLM Framework | LangChain |
| Agent Framework | LangGraph |
| LLM Provider | Groq |
| LLM Model | openai/gpt-oss-20b |
| Embeddings | Hugging Face |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | Qdrant |
| Retrieval | Dense + Sparse BM25 |
| Reranking | Sentence Transformers CrossEncoder |
| Frontend | Streamlit |
| Dependency Management | uv |

## Project Structure

```text
HRPolicyRAGAssistant/
|
|-- data/
|   |-- hr_policies/
|   |-- noise/
|   |-- processed/
|
|-- docs/
|-- commands/
|
|-- hr_assistant/
|   |-- config.py
|   |-- document_loader.py
|   |-- processor.py
|   |-- splitter.py
|   |-- embeddings.py
|   |-- vector_store.py
|   |-- ingestion.py
|   |-- reranker.py
|   |-- tools.py
|   |-- llm.py
|   |-- agent.py
|   |-- pipeline.py
|   |-- tracing.py
|
|-- app.py
|-- main.py
|-- ingest.py
|-- langgraph.json
|-- pyproject.toml
|-- uv.lock
|-- .env.example
|-- README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/HRPolicyRAGAssistant.git
cd HRPolicyRAGAssistant
```

### 2. Install uv

Follow the official installation instructions:

https://docs.astral.sh/uv/getting-started/installation/

### 3. Install project dependencies

```bash
uv sync
```

### 4. Configure environment variables

Create your `.env` file:

```bash
cp .env.example .env
```

On Windows PowerShell, use:

```powershell
Copy-Item .env.example .env
```

Add your Groq API key to `.env`:

```env
AI_PROVIDER=groq
AI_API_KEY=your_groq_api_key
AI_MODEL=openai/gpt-oss-20b
AI_TEMPERATURE=0

LANGSMITH_PROJECT=hr-policy-assistant
LANGSMITH_TRACING=false
```

Get a Groq API key from:

https://console.groq.com/keys

### 5. Run the application

**Streamlit Web Application**

```bash
uv run streamlit run app.py
```

**Command-Line Application**

```bash
uv run python main.py
```

**Document Ingestion**

```bash
uv run python ingest.py
```

**LangGraph Development Server**

```bash
uv run langgraph dev
```

The application uses local Qdrant storage and local embedding/reranking models. The LLM inference is performed through the Groq API.

## Example Questions

- How many paid annual leave days do employees receive?
- What is the notice period during probation?
- Can employees work from home every day?
- What happens to unused annual leave?
- What is the maternity leave policy?

## Privacy and Configuration

- Keep your actual `.env` file private.
- Do not commit API keys or credentials.
- Local Qdrant storage and generated vector data are excluded from Git.
- Embedding and reranking models run locally after downloading.
- Questions and retrieved context are sent to Groq for LLM inference.
- LangSmith tracing is disabled by default.

## Future Scope

Potential improvements include evaluation, enhanced security guardrails, deployment, and monitoring.

## Author

**Abhi Ranjan Kumar**

GitHub: https://github.com/Ravi62025

LinkedIn: https://www.linkedin.com/in/abhi-ranjan-kumar-25178a290/
