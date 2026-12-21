# Data Analyst Agent — Enterprise Edition (React + FastAPI)

An enterprise-grade, full-stack AI data analytics and business intelligence platform that combines **deterministic statistical engines**, **interactive SQL execution**, **custom BI dashboarding**, and **safe LLM code generation**.

Powered by a **FastAPI** backend, **React 18 + Vite + TypeScript** frontend, and **Groq / Local Offline Analytic Engines**.

---

## 🏛️ System Architecture

![System Architecture](Diagrams/system_architecture1.png)

---

## 🔄 Core Workflows

### 1. Natural Language AI Query Workflow
![AI Query Workflow](Diagrams/ai_query_workflow.png)

---

### 2. Secure Code Execution Sandbox
![Safe Code Execution](Diagrams/safe_code_execution_diagram.png)

---

### 3. Document QA & Vector RAG Workflow
![Document RAG Workflow](Diagrams/document_rag_workflow.png)

---

## ✨ Feature Suite

### 1. ⚡ In-Memory SQL Studio (`/sql`)
- Run interactive, read-only SQL queries (`SELECT`, `GROUP BY`, `JOIN`, `HAVING`) directly over your active Pandas DataFrame using SQLite `:memory:`.
- Real-time schema explorer with column type badges and 1-click query template generation.
- Millisecond query latency with instant CSV export.

### 2. 📌 Custom BI Multi-Chart Dashboard Canvas (`/custom-dashboard`)
- Pin any chart across the entire platform with one click using the 📌 pin button.
- Drag, inspect, annotate, and organize charts from Visualizations, AI Query, and Explorers.
- Fullscreen drilldown view and high-resolution PNG downloads.

### 3. 🛠️ Column Engineering Studio (`/cleaning`)
- Direct column modifications:
  - **Rename Columns**
  - **Cast Data Types** (`int`, `float`, `string`, `datetime`, `bool`)
  - **String Case Normalization** (`UPPERCASE`, `lowercase`, `Title Case`, `Strip Whitespace`)
  - **Custom Math Expressions** (e.g. `col_a / col_b * 100`)
  - **Create Computed Columns**
  - **Safe Column Dropping**
- Integrated with lossless version snapshots and instant 1-click rollback history.

### 4. 🤖 Global Persistent AI Copilot Side-Drawer (`Ctrl + K` / `Cmd + K`)
- Universal slide-out drawer accessible from any page via keyboard shortcut or navbar button.
- Real-time intent routing, Python code sandbox display, and inline Plotly chart rendering.

### 5. 🎨 Dual Themes & Scaled Typography
- **Dark Midnight Slate** and **Crisp Enterprise Light** themes with local storage persistence.
- Density switcher (*Compact / Standard / Relaxed*) on all data tables.
- Floating toast notification engine for smooth non-blocking alerts.

### 6. 📈 Time Series Forecasting & Anomaly Detection
- **Forecasting**: Moving Averages, Linear Trend Regression (OLS), and Exponential Smoothing (Holt-Winters) with 95% confidence bands.
- **Anomaly Detection**: Multivariate Isolation Forest, Gaussian Z-Score, and IQR anomaly scans with PCA 2D scatter projections.

### 7. 📑 Executive Reports & Data Exports
- Standalone interactive dark-mode HTML executive reports.
- Multi-tab formatted Excel workbooks (`.xlsx`) containing Data, Summary Statistics, Missing Value Diagnostics, Column Info, and Query History.

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.10+
- Node.js 22 and npm
- Linux with Landlock ABI 3+, libseccomp2, and Python packages under /usr, or Docker Desktop running Linux containers on Windows and macOS

### 2. Setup & Installation

```bash
# Clone the repository
git clone https://github.com/Om-Suman/Data_Analyst_Agent.git
cd Data_Analyst_Agent

# Setup Python Virtual Environment
python -m venv venv
.\venv\Scripts\activate       # Windows PowerShell
# source venv/bin/activate    # Linux / macOS

# Install Python backend dependencies
pip install -r requirements.txt

# Install React frontend dependencies
cd frontend
npm ci
cd ..

# On Windows and macOS, build the local worker before uploads or AI analysis.
# Repeat after changing modules or Python dependencies.
docker build --target worker -t data-agent-worker:local .
```

---

### 3. Running the Application

You can start the platform using either of the following methods:

#### Method A: Unified Single-Terminal Dev Command (Recommended)
```bash
cd frontend
npm run dev
```
*This starts both the FastAPI backend (`http://127.0.0.1:8000`) and the React Vite frontend (`http://localhost:5173`) concurrently in your single terminal window.*

#### Method B: Two Separate Terminals
- **Terminal 1 (Backend)**:
  ```bash
  # Start FastAPI backend
  uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
  ```
- **Terminal 2 (Frontend)**:
  ```bash
  # Start React frontend
  cd frontend
  npm run dev
  ```

---

### 4. Running the Automated Test Suite

```bash
# Run all 15 integration and unit test suites
.\venv\Scripts\pytest.exe backend/tests -v
```

---

## 📂 Project Structure

```text
DataAnalystAgent/
├── backend/                      # FastAPI Backend Application
│   ├── api/                      # Modular REST API Route Handlers
│   │   ├── routes_config.py      # Groq key & hyperparameter management
│   │   ├── routes_datasets.py    # Multi-format ingestion & pinned charts
│   │   ├── routes_cleaning.py    # Quality scoring & column engineering
│   │   ├── routes_explorer.py    # Paginated browse & distribution profiler
│   │   ├── routes_query.py       # Natural language & in-memory SQL runner
│   │   ├── routes_visualizations.py # 14+ Plotly figure builder
│   │   ├── routes_forecasting.py # Time-series models
│   │   ├── routes_anomalies.py   # Isolation Forest & outlier detection
│   │   ├── routes_document.py    # LlamaIndex RAG QA
│   │   ├── routes_insights.py    # Statistical rules & AI narrative stories
│   │   └── routes_reports.py     # HTML & multi-tab Excel export
│   ├── session/                  # Thread-Safe SessionState & SessionManager
│   ├── schemas/                  # Pydantic Schemas
│   ├── services/                 # Business Logic Services
│   └── tests/                    # Pytest Suite (15/15 passed)
│
├── frontend/                     # Modern React + Vite + TypeScript Frontend
│   ├── src/
│   │   ├── api/                  # Axios Client & API Endpoints
│   │   ├── components/           # PlotlyChart, DataTable, AICopilotDrawer, Toast
│   │   ├── context/              # DatasetContext & ThemeContext
│   │   ├── layouts/              # AppLayout shell with collapsible mini-rail
│   │   ├── pages/                # 12 Feature Pages (SQL Studio, BI Canvas, etc.)
│   │   └── types/                # TypeScript Interfaces
│   ├── package.json
│   ├── tailwind.config.js
│   └── vite.config.ts
│
├── modules/                      # Core Analytics & Intelligence Engines
│   ├── ingestion.py              # File readers (CSV, Excel, JSON, SQLite, PDF, DOCX, OCR)
│   ├── cleaning.py               # Auto-cleaning & quality scoring
│   ├── executor.py               # AST sandbox validator & executor
│   ├── llm_client.py             # Groq client with quota auto-failover
│   ├── query_engine.py           # Smart fallback code generator & insights
│   ├── langchain_query.py        # LangChain Intent Routing & Code Pipeline
│   ├── document_rag.py           # LlamaIndex Document RAG
│   ├── forecasting.py            # Moving Average, Linear OLS, Holt-Winters
│   └── anomaly_detection.py      # Isolation Forest, Z-Score, IQR
│
├── Diagrams/                     # Architectural Workflow Diagrams
│   ├── system_architecture1.png
│   ├── ai_query_workflow.png
│   ├── safe_code_execution_diagram.png
│   └── document_rag_workflow.png
│
├── requirements.txt              # Python Dependencies
└── README.md
```

---

## 🔒 Security Architecture

### Local operation

Use the loopback interface for local development. Set a Groq key in Settings or inject `GROQ_API_KEY` into the backend process. The server no longer searches for dotenv files. Session reset clears the user key. A managed key, when present, remains available. API clients must preserve the cookie issued by the server. The old session ID header is ignored. In-memory sessions require a single application process and replica or sticky routing.

Each analysis and upload runs in a fresh Linux process with a clean environment, CPU and memory limits, a wall timeout, and JSON input and output. Landlock restricts filesystem access and seccomp restricts system calls, including networking. Analysis cannot launch programs. Parsing can launch Tesseract and write to a private temporary directory. Never mount the Docker socket into the production app. Windows and macOS start a disposable local Linux container for each job. Linux deployments use the kernel controls directly inside the application container. Unsupported kernels fail closed. Test the runtime on the target host before switching traffic.

Upload up to 10 files per request with a combined default limit of 100 MiB, adjustable via `MAX_UPLOAD_SIZE_MB`. Office archives have a 256 MiB expansion cap and images are limited to 25 million pixels. Worker responses above 128 MiB are rejected. DataFrames cross the process boundary as JSON, which can change extension types, precision and index metadata.

Dataset and document fields are untrusted. AI requests can send schema, aggregate statistics, document excerpts, history and result previews to Groq. Review data permissions before using AI features. Prompt instructions cannot guarantee factual answers or prevent all manipulation. The worker restrictions apply independently to initial and repaired code. Column arithmetic supports numeric columns, df["column name"], comparisons and selected NumPy functions.

### Azure production setup

Run `./deployment/Prepare-Azure.ps1 -WhatIf` from PowerShell 7 to inspect the plan. It reads existing resource names and login settings. The separate [rollout guide](deployment/README.md) covers initial provisioning, staging, and cutover. A CI run on a security branch cannot deploy.

Production checks every upload via a ClamAV sidecar on loopback before parsing. A scanner failure returns HTTP 503. Local development can opt in with `SCAN_UPLOADS=1` when a local clamd instance is available. The sidecar supports uploads up to 100 MiB. Keep its stream limit aligned with the API limit.

1. Enable Container Apps built-in authentication with Microsoft Entra ID and require authentication for all paths. Restrict access to the intended users. The backend relies on the platform to verify and inject the principal header. Prevent direct access to the backend port outside the proxy.
2. Enable the app's system-assigned identity and grant it Key Vault Secrets User access to the Groq secret and pull access to the registry. Configure the registry to use managed identity. Use a versionless Key Vault secret URI.
3. Configure a GitHub OIDC federated credential for the production environment. Give the deployment identity only the required registry push and app update permissions. Set GitHub environment variables `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `AZURE_APP_CONTAINER` and `GROQ_KEY_VAULT_SECRET_URI`. Protect the production environment and main branch. After migration, revoke obsolete credentials and remove the previous GitHub secrets.
4. The workflow scans for secrets, audits packages, checks Python code and the container, and runs tests without network access. Only a verified main image proceeds to Azure. The workflow checks authentication, configures the Key Vault reference, and sets `REQUIRE_AZURE_AUTH=1`. Verify a sample upload, a chart and session reset on a staging revision before production rollout.

---

## 📄 License
MIT License.
