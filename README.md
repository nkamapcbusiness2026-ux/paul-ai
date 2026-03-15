# 🤖 Progressive AI Chatbot Framework

A production-grade, multi-stage AI chatbot system built in Python, evolving from simple rule-based logic to a full LLM-powered assistant.

---

## 🏗️ Architecture

```
ai_chatbot/
│
├── app/
│   ├── core/                  # Engine factory
│   ├── models/                # Pydantic schemas + saved models
│   ├── services/              # ChatbotService orchestrator
│   ├── chatbot_engines/       # Four engine implementations
│   │   ├── base.py            # Abstract base class
│   │   ├── rule_based.py      # Stage 1 – Regex / keyword
│   │   ├── nlp_based.py       # Stage 2 – TF-IDF + Logistic Regression
│   │   ├── ml_based.py        # Stage 3 – FAISS + Sentence Transformers
│   │   └── llm_based.py       # Stage 4 – LangChain + OpenAI / HuggingFace
│   ├── memory/                # SQLite persistent memory
│   └── utils/                 # (extensible utility helpers)
│
├── training_data/
│   ├── intents.json           # Intent patterns & responses
│   └── knowledge_base.json    # Document store for Stage 3 retrieval
│
├── api/                       # FastAPI REST API
│   ├── main.py
│   └── routes.py
│
├── ui/
│   ├── cli.py                 # Interactive terminal chatbot
│   └── web.py                 # Streamlit web dashboard
│
├── tests/                     # pytest test suite
├── configs/                   # Settings & environment config
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── main.py                    # Unified entry point
```

---

## 🚀 Quick Start

### 1. Clone & Setup Environment

```bash
git clone <your-repo-url>
cd AI-chatbot

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate         # Windows
# source .venv/bin/activate   # Linux / macOS

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
copy .env.example .env        # Windows
# cp .env.example .env        # Linux / macOS
```

Edit `.env` and add your `OPENAI_API_KEY` for Stage 4.

---

## 🎮 Running the Chatbot

### CLI (Interactive Terminal)

```bash
python main.py
```

**CLI Commands:**

| Command | Description |
|---|---|
| `/mode rule_based` | Switch to Stage 1 – Rule-Based |
| `/mode nlp` | Switch to Stage 2 – NLP |
| `/mode ml` | Switch to Stage 3 – ML Vector |
| `/mode llm` | Switch to Stage 4 – LLM |
| `/history` | View current session history |
| `/clear` | Clear session memory |
| `/quit` | Exit the chatbot |

### Web UI (Streamlit)

```bash
python main.py --ui
# or directly:
streamlit run ui/web.py
```

Opens at **http://localhost:8501**

### API Server (FastAPI)

```bash
python main.py --api
# or directly:
uvicorn api.main:app --reload
```

Swagger UI at **http://localhost:8000/docs**

---

## 🧠 Chatbot Stages

| Stage | Mode | Technology | Capability |
|---|---|---|---|
| 1 | `rule_based` | Regex + NLTK | Pattern matching, keyword lookup |
| 2 | `nlp` | TF-IDF + Scikit-learn | Intent classification with ML |
| 3 | `ml` | Sentence Transformers + FAISS | Semantic similarity search |
| 4 | `llm` | LangChain + OpenAI / HuggingFace | Full LLM reasoning + tools |

---

## 📡 API Reference

Base URL: `http://localhost:8000/api/v1`

### `GET /health`
Returns server status and active engine.

### `POST /chat`
```json
{
  "user_message": "What is machine learning?",
  "session_id": "user_123",
  "engine": "nlp"
}
```
**Response:**
```json
{
  "user_message": "What is machine learning?",
  "bot_response": "Machine Learning is...",
  "confidence": 0.92,
  "engine_used": "nlp",
  "session_id": "user_123",
  "timestamp": "2026-03-15T12:00:00Z"
}
```

### `GET /history/{session_id}?limit=50`
Returns conversation history for a session.

### `POST /train`
```json
{ "engine": "nlp" }
```
Triggers (re-)training for the specified engine.

---

## 🏋️ Training

### Train NLP Engine (Stage 2)
```bash
python main.py --train nlp
```

### Train ML/Vector Index (Stage 3)
```bash
python main.py --train ml
```

The knowledge base is loaded from `training_data/knowledge_base.json`.  
Add more documents there and retrain to extend Stage 3's retrieval scope.

---

## 🧪 Testing

```bash
pytest tests/ -v
```

Test coverage:
- Stage 1 & 2 engine `respond()` correctness
- SQLite memory save/retrieve/clear
- FastAPI `/health`, `/chat`, `/history` endpoints

---

## 🐳 Docker Deployment

```bash
# Build and start all services
docker-compose up --build
```

Services:
- **API**: http://localhost:8000
- **UI**: http://localhost:8501
- **Redis**: localhost:6379

For environment variables, create a `.env` file before running compose.

---

## ☁️ Cloud Deployment

### Render
1. Connect your GitHub repo to [render.com](https://render.com)
2. Set **Build Command**: `pip install -r requirements.txt`
3. Set **Start Command**: `python main.py --api`
4. Add environment variables in the Render dashboard

### AWS / GCP
Use the provided `Dockerfile` and `docker-compose.yml` with ECS / Cloud Run.

---

## 🔧 Extending the System

### Add a New Intent (Stage 1 & 2)
Edit `training_data/intents.json` and add a new intent object, then retrain:
```bash
python main.py --train nlp
```

### Add to the Knowledge Base (Stage 3)
Edit `training_data/knowledge_base.json` and retrain:
```bash
python main.py --train ml
```

### Add a New Tool (Stage 4)
Open `app/chatbot_engines/llm_based.py` and add your function to `_TOOLS`.

---

## 📦 Key Dependencies

| Library | Purpose |
|---|---|
| `nltk` | Tokenisation, stemming |
| `scikit-learn` | TF-IDF, Logistic Regression |
| `sentence-transformers` | Text embeddings |
| `faiss-cpu` | Vector similarity search |
| `langchain` + `langchain-openai` | LLM orchestration |
| `fastapi` + `uvicorn` | REST API |
| `streamlit` | Web UI |
| `pydantic-settings` | Config management |
| `loguru` | Structured logging |
| `sqlite3` | Built-in persistent memory |
