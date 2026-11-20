# TriDomain Meta-Agent: Adaptive and Explainable Multi-Domain Advisory Using RAG

TriDomain Meta-Agent is a full-stack advisory application that provides personalized guidance across three domains: **Career, Health, and Finance**. It combines intent-based routing, specialized domain agents, Retrieval-Augmented Generation (RAG), and persistent user context to generate structured recommendations.

The application uses a React and TypeScript frontend with a FastAPI backend. It supports authenticated conversations, profile management, long-term memory, domain assessments, document analysis, and PDF report generation.

> **Disclaimer:** The application provides general informational guidance and does not replace advice from qualified career counselors, medical professionals, or financial advisers.

## Key Features

- Automatic intent detection for career, health, finance, and multi-domain queries.
- Manual domain selection with safety, relevance, ambiguity, and uncertainty handling.
- Specialized career, health, and finance advisory pipelines.
- LangChain and LangGraph-based ReAct agents for career and health.
- RAG retrieval using Sentence Transformers and FAISS.
- Personalized recommendations using persisted user profiles.
- Long-term memory extraction and retrieval.
- Multi-turn conversations with persistent chat history.
- Career tools for skill-gap analysis, learning paths, resume optimization, salary benchmarks, and job search.
- Health and finance assessment tools.
- Resume and medical report text extraction and analysis.
- Explainability metadata, tool traces, retrieved sources, and confidence information.
- Profile-based PDF report generation.
- JWT authentication, user isolation, and password hashing.

## Application Preview

<p align="center">
  <img src="docs/images/Dashboard.png" alt="TriDomain career dashboard showing skill match, salary benchmark, and learning roadmap" width="90%">
</p>

<p align="center">
  <em>Career Dashboard – Profile-aware skill matching, salary benchmarks, and learning roadmap.</em>
</p>

<p align="center">
  <img src="docs/images/chat.png" alt="TriDomain Ask AI chat interface showing a health conversation" width="90%">
</p>

<p align="center">
  <em>Ask AI – Domain-specific advisory conversations with persistent chat history.</em>
</p>

## System Architecture

<p align="center">
  <img src="docs/images/Architecture.png" alt="TriDomain Meta-Agent system architecture showing frontend, backend, routing, domain agents, RAG, and persistence" width="95%">
</p>

The architecture consists of the following major components:

- **Frontend:** React, TypeScript, and Vite provide the user interface and communicate with the backend through REST APIs.
- **Backend:** FastAPI handles authentication, API requests, profile management, chat processing, and report generation.
- **Safety and Intent Processing:** Safety and relevance checks validate incoming requests. Automatic intent detection identifies the relevant advisory domain when automatic routing is selected.
- **Hybrid Domain Routing:** The chat endpoint supports automatic and manual domain selection. Automatically detected multi-domain queries can invoke multiple domain pipelines.
- **Domain Agents:** Career and health use LangGraph `create_react_agent` ReAct execution. Finance uses a profile-grounded tool pipeline.
- **RAG:** Sentence Transformer embeddings and FAISS retrieve relevant information from dedicated career, health, and finance knowledge indexes.
- **LLM Integration:** Groq provides model inference for supported domain and report-generation workflows.
- **Personalization and Persistence:** SQLAlchemy manages user profiles, conversations, messages, memories, assessments, and reports.
- **Explainability:** Responses can include confidence information, retrieved sources, tool traces, and decision metadata.

### Request Workflow

```mermaid
sequenceDiagram
    actor User
    participant UI as React Frontend
    participant API as FastAPI Backend
    participant Router as Safety and Intent Processing
    participant Agent as Domain Agent Pipeline
    participant RAG as FAISS Retrieval
    participant DB as Database
    participant LLM as Groq API

    User->>UI: Enter advisory query
    UI->>API: POST /chat with bearer token
    API->>DB: Load conversation and profile context
    API->>Router: Validate safety and relevance
    Router->>Router: Detect intent if domain is auto
    Router-->>API: Selected domain or clarification
    API->>Agent: Execute applicable domain pipeline
    Agent->>RAG: Retrieve relevant context when enabled
    RAG-->>Agent: Relevant knowledge context
    Agent->>LLM: Generate recommendation
    LLM-->>Agent: Model response
    Agent-->>API: Answer and explainability metadata
    API->>DB: Persist conversation and memory updates
    API-->>UI: Return structured chat response
    UI-->>User: Display advisory response
```

## Technology Stack

| Area | Technologies |
|---|---|
| Backend | Python, FastAPI, Pydantic, SQLAlchemy, Alembic |
| AI Orchestration | LangChain, LangGraph, Groq |
| Retrieval | Sentence Transformers, FAISS |
| Authentication | OAuth2 password flow, JWT, Passlib, bcrypt |
| Database | SQLAlchemy, SQLite (default), PostgreSQL support |
| Frontend | React 19, TypeScript, Vite, Tailwind CSS |
| UI and State | TanStack Query, Radix UI, Recharts, React Router, Axios |
| Document Processing | ReportLab, PDFPlumber, python-docx, Pillow |
| Testing | pytest |

## Project Structure

```text
.
├── main.py
├── core/
│   ├── config.py
│   ├── database.py
│   ├── security.py
│   ├── intent_detector.py
│   └── safety_layer.py
├── routes/
├── models/
├── schemas/
├── services/
├── agents/
├── langchain_agents/
├── tools/
│   ├── career_tools.py
│   ├── finance_tools.py
│   └── calculators.py
├── rag/
│   └── knowledge_base/
├── src/
│   ├── pages/
│   ├── services/
│   ├── contexts/
│   └── routes/
├── tests/
├── evaluation/
├── alembic/
├── scripts/
│   └── dev.mjs
├── docs/
│   └── images/
│       ├── Dashboard.png
│       ├── chat.png
│       └── Architecture.png
├── package.json
└── requirements.txt
```

*The structure above highlights the principal project components; refer to the repository for the complete file structure.*

## How It Works

### 1. Intent Detection and Safety

For `POST /chat`, automatic intent detection is performed when `domain="auto"`. The intent detector identifies career, health, and finance signals. Safety and relevance checks help prevent inappropriate or unrelated requests from proceeding to domain execution.

Manual domain selection preserves the selected domain rather than automatically detecting another one. Ambiguous queries can trigger clarification instead of an unsupported domain assumption.

### 2. Hybrid Domain Routing

The chat pipeline supports:

- **Automatic routing:** Detects the appropriate domain from the user's query.
- **Manual routing:** Uses the domain explicitly selected by the user.
- **Multi-domain routing:** Executes multiple applicable domain pipelines when an automatically detected query spans multiple domains.

The results from multi-domain execution are combined into a structured response.

### 3. Specialized Agent Execution

Career and health use LangGraph `create_react_agent` to execute tool-enabled ReAct workflows.

Finance uses a profile-grounded finance tool pipeline rather than the same ReAct agent implementation.

### 4. Retrieval-Augmented Generation

The RAG implementation uses Sentence Transformers to generate embeddings and FAISS for similarity-based retrieval.

Separate retrieval indexes are maintained for career, health, and finance knowledge sources. Retrieved context is supplied to the applicable domain workflows when RAG is enabled.

### 5. Profile Personalization and Memory

The system maintains general and domain-specific profiles. These profiles provide relevant user context for personalized recommendations.

Long-term memory extraction identifies durable user information, such as goals, preferences, skills, and domain-related facts. Retrieved memories can be included in subsequent conversations.

### 6. Conversation Persistence

User and assistant messages are stored in conversations associated with individual users. This enables conversation history retrieval and multi-turn interactions.

### 7. Assessments and Reports

The application supports:

- Career skill-match assessment.
- Health fitness assessment and BMI calculation.
- Finance savings-rate assessment.
- Profile-based PDF report generation.

Assessment results and generated report metadata are persisted for future access.

## Database Design

The application uses SQLAlchemy models to manage user-specific information and application records.

The primary entities include:

| Entity | Purpose |
|---|---|
| Users | Authentication and user identity |
| User Profiles | General user information |
| Career Profiles | Skills, target roles, and resume information |
| Health Profiles | Health-related profile information |
| Finance Profiles | Income, expenses, and financial information |
| Conversations | User conversation records |
| Messages | Individual conversation messages |
| User Memory | Extracted long-term user information |
| Reports | Generated report metadata |
| Assessment Events | Persisted assessment results |

The relationships are designed to associate profiles, conversations, memories, reports, and assessments with their respective users.

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- Node.js 18 or later
- npm
- Groq API key

Optional dependencies and services:

- PostgreSQL
- RapidAPI/JSearch access for live job search
- Hugging Face access for embedding downloads
- FAISS CPU package for RAG retrieval
- Tesseract OCR for OCR-backed document extraction

### 1. Clone the Repository

```powershell
git clone https://github.com/Priyadarshinimulloli/tri-domain-meta-agent.git
cd tri-domain-meta-agent
```

### 2. Set Up the Python Environment

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
```

### 3. Install Frontend Dependencies

```powershell
npm install
```

### 4. Configure Environment Variables

Create a local `.env` file in the project root.

```dotenv
GROQ_API_KEY=your-groq-api-key
GROQ_MODEL=openai/gpt-oss-120b

DATABASE_URL=sqlite:///./tridomain.db
JWT_SECRET_KEY=your-long-random-secret
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=60

USE_RAG=true
EMBEDDING_MODEL=all-MiniLM-L6-v2
HF_TOKEN=

RAPIDAPI_KEY=
JSEARCH_CACHE_DIR=.cache/jsearch

GOOGLE_EMAIL_DOMAINS=gmail.com,googlemail.com
REPORTS_DIR=./reports

VITE_API_URL=http://127.0.0.1:8000
```

Never commit API keys, passwords, or database credentials.

### 5. Build RAG Indexes

If the FAISS indexes need to be generated or updated, run the relevant embedding scripts:

```powershell
.venv\Scripts\python rag/embedder.py
.venv\Scripts\python rag/health_embedder.py
.venv\Scripts\python rag/finance_embedder.py
```

### 6. Initialize the Database

The application initializes database tables during startup.

For database migrations, run:

```powershell
.venv\Scripts\python -m alembic upgrade head
```

## Running the Application

### Start Both Services

```powershell
npm run dev
```

The development launcher starts the backend and frontend services.

| Service | URL |
|---|---|
| React Frontend | http://127.0.0.1:5173 |
| FastAPI Backend | http://127.0.0.1:8000 |
| Swagger UI | http://127.0.0.1:8000/docs |
| ReDoc | http://127.0.0.1:8000/redoc |
| API Status | http://127.0.0.1:8000/api-status |

### Run Services Separately

Backend:

```powershell
.venv\Scripts\python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Frontend:

```powershell
npm run dev:frontend
```

## API Documentation

FastAPI automatically generates interactive API documentation at `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api-status` | Backend status |
| GET | `/health-check` | Health check |
| GET | `/domains` | Supported domains |
| POST | `/auth/register` | User registration |
| POST | `/auth/login` | User login |
| GET | `/auth/me` | Retrieve current user |
| POST | `/chat` | Start or continue a conversation |
| GET | `/chat/history` | Retrieve conversation history |
| GET | `/chat/conversation/{conversation_id}` | Retrieve conversation messages |
| GET/POST | `/memory` | Retrieve or add memories |
| GET/PUT/POST | `/profile` | Profile management |
| POST | `/profile/resume` | Resume text extraction |
| POST | `/profile/medical-report` | Medical report extraction and analysis |
| GET/POST/DELETE | `/reports` | Report management |
| GET | `/assessments/history` | Assessment history |
| POST | `/assessments/career` | Career assessment |
| POST | `/assessments/health` | Health assessment |
| POST | `/assessments/finance` | Finance assessment |

For the complete request and response schemas, refer to the Swagger documentation.

## Testing

Run the backend test suite:

```powershell
.venv\Scripts\python -m pytest -q tests
```

Run an individual test module:

```powershell
.venv\Scripts\python -m pytest -q tests/test_chat_routing.py
```

## Frontend Validation

Build the production frontend:

```powershell
npm run build
```

Run the production preview:

```powershell
npm run preview
```

Run frontend linting:

```powershell
npm run lint
```

## Evaluation

The project includes evaluation scripts and saved benchmark reports in `evaluation/`.

Available evaluation commands:

```powershell
.venv\Scripts\python evaluation/evaluate.py
.venv\Scripts\python evaluation/compare_confidence.py
.venv\Scripts\python evaluation/validate_confidence.py
```

The saved routing benchmark reports 50/50 correct routing and safety classifications. This benchmark evaluates routing and safety behavior, not RAG factual correctness or generated-answer quality.

A separate saved comparison report records the following latency measurements:

| Domain | Baseline | LangChain | Recorded Comparison |
|---|---:|---:|---|
| Career | 8773 ms | 1442 ms | 6.1x speedup |
| Health | 1249 ms | 1700 ms | 0.7x speedup |
| Finance | 1425 ms | 2545 ms | 0.6x speedup |

These measurements are based on the recorded sample set and should not be interpreted as general performance guarantees.

The saved finance and health output-quality reports use lexical relevance and evidence-support screening. They do not establish verified factual accuracy or measured RAG faithfulness.

## Important Implementation Notes

- The primary conversational endpoint is `/chat`; `/query` is retained as a legacy endpoint.
- Career and health use LangGraph ReAct agents, while finance follows a separate tool-based pipeline.
- RAG can be disabled using `USE_RAG=false`.
- Live job search requires valid JSearch API access or an available cached result.
- Password reset is currently a placeholder and does not send reset emails.
- The two-factor endpoint stores an enabled flag but does not implement OTP or authenticator-based verification.
- Medical report extraction does not persist the extracted report contents.
- The frontend stores authentication state in `sessionStorage`; a backend refresh-token flow is not currently implemented.

## Deployment

The repository does not currently include a Dockerfile, Docker Compose configuration, CI/CD workflow, or production deployment manifest.

For a production-oriented deployment:

1. Configure a PostgreSQL-compatible database.
2. Set a strong JWT signing secret.
3. Configure Groq, JSearch, and Hugging Face credentials as deployment secrets.
4. Run database migrations.
5. Start FastAPI using a production ASGI server configuration.
6. Build the frontend using `npm run build`.
7. Host the frontend build and configure the backend API URL.

These are recommended deployment steps rather than a verified deployment configuration.

## Future Enhancements

- Implement a complete password-reset workflow with secure reset tokens.
- Add OTP or authenticator-based two-factor authentication.
- Implement backend refresh-token issuance and rotation.
- Introduce Docker Compose and CI/CD workflows.
- Add automated end-to-end frontend testing.
- Improve centralized logging and model-performance monitoring.
- Expand evaluation with answer-key-based correctness and RAG faithfulness measurements.
- Add contribution guidelines and an open-source license.

## Contributors

- Pallavi A P
- Priyadarshini M
- Deepthi
- Athmi K

## License

No license file is currently included in the repository. The project does not yet specify an open-source license.