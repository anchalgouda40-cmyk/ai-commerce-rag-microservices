# AI Commerce Intelligence & PDF Document Q&A Microservices

Two containerized AI microservices built with **FastAPI, Docker, LlamaIndex, FAISS, and Gradio**:

1. **`commerce_service/` — AI Commerce Intelligence API (`FastAPI + Docker`)**
   - Query intent classification (`PRICE_SENSITIVE_SEARCH`, `QUALITY_FIRST_SEARCH`, `WORK_FROM_HOME_SETUP`, `GENERAL_PRODUCT_SEARCH`)
   - Dynamic ML feature-weighted ranking (relevance, price sensitivity, ratings, popularity)
   - Contextual RAG recommendation rationale generator with OpenAPI docs (`/docs`)
2. **`pdf_qa_service/` — PDF Document Q&A Chatbot (`LlamaIndex + FAISS + Gradio`)**
   - PDF text extraction (`pypdf`), overlapping chunking, and dense/vector indexing (**FAISS** + optional OpenAI/Gemini embeddings or local fallback)
   - Grounded question answering with explicit page/chunk citations
   - Interactive **Gradio** web interface for uploading PDFs and asking questions

## Live Running Screenshots

### 1. AI Commerce Intelligence FastAPI Microservice (`/api/v1/search` Live Query)
![Commerce Intelligence API Live](screenshots/commerce_api_live.png)

### 2. PDF Document Q&A Chatbot (RAG + Page Citations in Gradio)
![PDF Document Q&A Gradio Live](screenshots/pdf_qa_gradio_live.png)

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Start the Commerce Intelligence FastAPI microservice
uvicorn commerce_service.app:app --reload --port 8000

# 2. Start the PDF Document Q&A Gradio app
python3 -m pdf_qa_service.chatbot

# 3. Run unit tests
pytest -v
```

### Docker Compose

```bash
docker compose up --build
```

## Project Structure

```text
ai-commerce-rag-microservices/
├── commerce_service/
│   ├── __init__.py
│   ├── app.py
│   └── Dockerfile
├── pdf_qa_service/
│   ├── __init__.py
│   ├── rag_engine.py
│   ├── chatbot.py
│   └── Dockerfile
├── tests/
│   └── test_microservices.py
├── docker-compose.yml
├── requirements.txt
└── README.md
```
