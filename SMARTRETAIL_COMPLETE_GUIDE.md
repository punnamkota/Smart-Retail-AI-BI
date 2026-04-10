# SmartRetail AI Complete Beginner Guide

Last updated: 2026-04-10

This document explains your project from scratch in beginner-friendly language.
It covers:
- what the project does
- how each feature is implemented
- full tech stack (frontend, backend, voice, AI/GenAI)
- models used
- why Vanna AI is used
- end-to-end flow
- main files and important code points
- setup and testing steps
- current limitations and improvement ideas

---

## 1. What This Project Is

SmartRetail AI is a local-first shop management and business intelligence system for kirana-style retail workflows.

A user can:
- log sales in natural language
- check stock and low-stock alerts
- ask for daily/weekly historical analysis with charts
- get tomorrow sales outlook and reorder guidance
- upload CSV/Excel datasets for a new shop
- use browser voice input for chat

The system combines:
- deterministic business logic (for reliability)
- AI text polishing (for user-friendly replies)
- statistical forecasting (for trend prediction)

---

## 2. High-Level Architecture

## 2.1 Frontend Layer
- HTML/CSS/JavaScript chat UI in `templates/index.html`
- Login and signup pages in `templates/login.html` and `templates/signup.html`
- Browser features used:
  - Fetch API for backend calls
  - localStorage for chat history
  - Web Speech API for voice dictation
  - `marked` library for markdown rendering

## 2.2 Backend Layer
- Python Flask app in `app.py`
- Authentication via Flask-Login
- Business logic and intent routing in `/api/chat`
- Dataset ingestion in `/api/upload-dataset`
- SQLite persistence (`retail_bi.db`)
- CSV sync per shop (`retail_data_shop_{shop_id}.csv`)

## 2.3 AI and Analytics Layer
- Vanna agent framework from local `vanna_repo/`
- Ollama local LLM (`llama3.1`) for agent + response rewriting
- SARIMA/SARIMAX + Auto-ARIMA for forecasting
- Pandas/Numpy for data cleaning and aggregation
- Matplotlib for chart generation

---

## 3. Complete Tech Stack

## 3.1 Frontend
- HTML5
- CSS3
- Vanilla JavaScript
- Web Speech API (voice input)
- `marked` (markdown rendering in chat bubbles)

## 3.2 Backend
- Python 3.11
- Flask
- Flask-Login
- Werkzeug security (`generate_password_hash`, `check_password_hash`)
- SQLite (`sqlite3`)
- Async event loop (`asyncio`) for tool execution bridge

## 3.3 Data/ML/Visualization
- pandas
- numpy
- statsmodels (SARIMAX)
- pmdarima (auto_arima)
- scikit-learn metrics (MAE, RMSE)
- matplotlib

## 3.4 AI / GenAI
- Ollama local inference endpoint (`http://localhost:11434/api/generate`)
- Model: `llama3.1`
- Vanna 2.x framework (local source in `vanna_repo/`)

## 3.5 Voice Stack
- Browser-side speech recognition only (no server-side speech-to-text model)
- Uses `window.SpeechRecognition` / `window.webkitSpeechRecognition`

---

## 4. Why Vanna AI Is Used Here

Vanna is used as the tool orchestration bridge between natural language and structured operations.

Without Vanna:
- LLM text responses may stay generic
- tool-calling behavior can be inconsistent
- SQL/tool execution permissions are harder to standardize

With Vanna in this project:
- tool abstractions (`Tool`, `ToolArgs`, `ToolResult`) are clean
- agent fallback can still run structured operations
- conversation can return rich components (text/table/image)
- architecture stays extensible for future tools

Important note:
- your app currently uses a hybrid approach:
  - deterministic route intents in Flask first
  - Vanna agent fallback for everything else
- this hybrid design gives better reliability for critical shop operations.

---

## 5. Models Used

## 5.1 LLM Model
- `llama3.1` through Ollama
- used in two places:
  - agent reasoning and fallback responses
  - response rewriting (`GenAIEngine.rewrite_response`)

## 5.2 Statistical Forecasting Models
- Auto-ARIMA for parameter search
- SARIMAX for fitting and forecasting
- monthly aggregation for long-horizon forecast

## 5.3 Voice Model
- Browser-native speech recognition engine (depends on browser)
- not a custom Python speech model

## 5.4 Optional/Ancillary Model Tools in Repo
- `check_models.py` uses Google GenAI client to list available Gemini models
- this script is utility-only and not core runtime path

---

## 6. Database Design and Data Isolation

## 6.1 Core Tables

### users
- `id` (PK)
- `email` (unique)
- `password` (hashed)
- `shop_name`
- `google_id` (reserved column)

### sales_data
- `date`
- `product_name`
- `category`
- `quantity_sold`
- `purchase_price`
- `selling_price`
- `revenue`
- `cost`
- `profit`
- `stock_remaining`
- `shop_id`

### inventory
- `product_name`
- `total_stock`
- `reorder_threshold`
- `shop_id`
- primary key: `(product_name, shop_id)`

## 6.2 Multi-Shop Isolation
- app always scopes queries by `shop_id = current_user.id`
- each shop can also have a separate CSV mirror file:
  - `retail_data_shop_1.csv`, `retail_data_shop_2.csv`, etc.

## 6.3 Auto Schema Migration
At startup, `ensure_database_schema()`:
- creates missing tables
- adds missing columns in `sales_data`
- migrates old `inventory` schema to composite PK by shop

---

## 7. Feature-by-Feature Implementation

## 7.1 Authentication and Shop Identity
Files:
- `app.py`
- `templates/login.html`
- `templates/signup.html`

How it works:
- `/signup` stores email, hashed password, and shop name
- `/login` validates credentials and loads user session
- `/` renders dashboard with `user` object
- UI shows registered shop name in sidebar and top nav

Good idea confirmed:
- showing shop name (example: Rohith Store) is the right UX decision
- it improves trust, ownership feeling, and multi-tenant clarity

## 7.2 Chat Interface and Rendering
File:
- `templates/index.html`

Implemented behaviors:
- message input + send button
- typing-style streamed text rendering
- mixed response component rendering:
  - text
  - dataframe html
  - base64 image
- local chat history storage in browser localStorage
- reset via "CLEAR DASHBOARD"

## 7.3 Voice Input
File:
- `templates/index.html`

Implementation:
- mic button toggles browser speech recognition
- interim + final transcript appended into text input
- user edits text and sends normally
- if unsupported browser, mic is disabled gracefully

## 7.4 Dataset Upload for New Shops
Files:
- `templates/index.html`
- `app.py` (`/api/upload-dataset`)

Workflow:
1. user clicks plus button and selects CSV/XLS/XLSX
2. frontend sends multipart form to `/api/upload-dataset`
3. backend normalizes columns and validates required fields
4. backend cleans numeric text and quantity values
5. revenue/cost/profit are computed if needed
6. data inserted into `sales_data` with current shop_id
7. inventory upserted with `ON CONFLICT(product_name, shop_id)`
8. dataset rows appended to `retail_data_shop_{shop_id}.csv`

Important robustness detail:
- upload parser reads directly from request stream, avoiding Windows temp-file locking issues

## 7.5 Natural-Language Sale Logging
Files:
- `app.py`

Key internals:
- `_parse_quantity_value()` handles integers, decimals, fractions (`1/2`), words (`half`)
- `_tokenize_product_name()` normalizes product tokens and units
- `_resolve_known_product_row()` strict-ish known-product matcher to reduce wrong mappings
- `LogSaleTool.execute()` writes sales row, updates inventory, appends per-shop CSV

Unknown item flow:
- if product not known, app asks for missing fields:
  - selling price
  - purchase price
  - initial stock
- pending state is stored until all required values are collected

## 7.6 Inventory Check and Reorder Alerts
Files:
- `app.py`

Key internals:
- `CheckInventoryTool.execute()` resolves full inventory or item-specific stock
- low-stock is based on `total_stock <= reorder_threshold`
- `_build_reorder_insight()` computes demand pace from recent 30-day sales and gives actionable reorder timing

## 7.7 Historical Analysis with Graphs
Files:
- `app.py`

Implemented analysis intents:
- today report
- yesterday report
- exact date/month/year report
- last month shortcut
- this week / last week report (deterministic path)

Graph outputs:
- `historical_graph.png` generated server-side and returned as base64 image component

## 7.8 Weekly Sales/Profit Graph (Recent Fix)
Problem solved:
- weekly queries sometimes fell into fallback text and produced fabricated summary style

Fix implemented:
- dedicated weekly intent in Flask route
- real SQL aggregation by date and product
- real graph generation + factual totals/top product/best day

## 7.9 Tomorrow Outlook + Reorder Guidance
Files:
- `app.py`

Implementation:
- uses recent daily revenue window (about 90 days)
- combines:
  - last 7-day average
  - same-weekday pattern
- creates forecast range using recent volatility
- appends low-stock reorder guidance

## 7.10 SARIMA Long-Horizon Forecasting
Files:
- `app.py` (`SarimaForecastTool`)
- `genai_engine.py`

Implementation steps:
1. aggregate revenue by date and resample monthly
2. apply log transform
3. auto_arima finds best seasonal params
4. SARIMAX fit + test metrics (MAE, RMSE, MAPE)
5. refit on full history
6. forecast next 12 months
7. generate forecast graph (`forecast_graph.png`)
8. pass summary signals into GenAI for business-language guidance

## 7.11 Response Simplification Layer
File:
- `genai_engine.py`

Purpose:
- keep answers easy for non-technical/non-English-strong users

Safety behavior:
- rewriting is rejected if numbers/entities/currency changed unexpectedly
- fallback to original backend text if rewrite fails or drifts

## 7.12 Vanna Agent Fallback and Tool JSON Recovery
File:
- `app.py`

Behavior:
- when no deterministic intent matches, request goes to Vanna agent
- if model outputs tool call JSON as plain text, app tries to parse and execute that tool directly
- prevents raw JSON leaking to user

---

## 8. End-to-End Step-by-Step Flow

## 8.1 Startup
1. run `python app.py`
2. app builds Vanna agent and GenAI engine
3. schema migration runs (`ensure_database_schema`)
4. Flask server starts

## 8.2 User Login
1. user signs up with shop name/email/password
2. password stored hashed
3. user logs in and session starts
4. dashboard loads with that shop name

## 8.3 Chat Message Lifecycle
1. frontend sends message to `/api/chat`
2. backend detects intent in priority order
3. selected tool/business logic executes
4. response text is simplified by rewrite layer
5. frontend renders text/table/image components

## 8.4 Dataset Upload Lifecycle
1. plus button picks file
2. `/api/upload-dataset` receives file
3. columns mapped and cleaned
4. rows inserted with current shop_id
5. inventory updated/upserted
6. success message shown in chat

---

## 9. Main Files and Why They Matter

## 9.1 Core Runtime Files
- `app.py`
  - main backend
  - tool classes
  - intent router
  - auth routes
  - upload route
  - fallback agent bridge

- `genai_engine.py`
  - local Ollama call helper
  - forecast text generation
  - safe simple-language response rewriting

- `templates/index.html`
  - main dashboard/chat UI
  - shop branding
  - upload button
  - voice input
  - streamed-like message rendering

- `templates/login.html`
  - login UI

- `templates/signup.html`
  - registration UI with shop name capture

## 9.2 Data and Utilities
- `retail_bi.db`
  - SQLite operational database

- `retail_data_shop_1.csv` and similar
  - per-shop CSV mirror data files

- `generate_dataset.py`
  - synthetic dataset generator (2021-2023 seed data)

- `init_inventory.py`
  - older inventory init + data gap bridge helper script

- `bridge_the_gap.py`
  - older bridge script to synthesize 2024/2025 records from 2023 patterns

- `check.py`
  - quick data verification script

- `cleanup.py`
  - cleanup helper (destructive, use carefully)

- `check_models.py`
  - utility to list Google GenAI models (not core runtime)

## 9.3 Framework Source in Workspace
- `vanna_repo/`
  - local copy of Vanna framework and tests
  - gives direct control and customization capability

---

## 10. API Endpoints in Current App

- `GET/POST /signup`
  - create user account (shop name + credentials)

- `GET/POST /login`
  - sign in

- `GET /logout`
  - sign out

- `GET /`
  - main chat dashboard page

- `POST /api/chat`
  - primary chat endpoint
  - input: `{ "message": "..." }`
  - output: array of typed UI components (`text`, `dataframe`, `image`)

- `POST /api/upload-dataset`
  - multipart file upload
  - supported: csv, xlsx, xls
  - imports rows for currently logged-in shop

---

## 11. Setup From Scratch (Beginner Steps)

## 11.1 Prerequisites
- Windows machine (project currently used on Windows)
- Python 3.11
- Ollama installed locally
- Llama model available in Ollama (`llama3.1`)

## 11.2 Recommended Install Commands
Example minimal install:

```bash
pip install flask flask-login werkzeug pandas numpy matplotlib statsmodels pmdarima scikit-learn pydantic requests
```

If using local Vanna package development paths, install dependencies from `vanna_repo` as needed.

## 11.3 Start LLM Service
```bash
ollama run llama3.1
```

## 11.4 Start App
```bash
python app.py
```

Open:
- `http://localhost:5000`

## 11.5 First-Time Functional Check
1. Sign up with shop name
2. Login
3. Send: `sold 2 bread`
4. Send: `check inventory for bread`
5. Send: `generate graph and explain sales and profit of this week`
6. Try plus upload with a sample csv/xlsx
7. Try mic button and send dictated text

---

## 12. Important Implementation Notes and Caveats

## 12.1 Security Notes
- `check_models.py` contains a hardcoded API key style string; move credentials to env variables.
- frontend uses markdown-to-HTML rendering (`marked.parse`) in chat; sanitize if untrusted content can reach UI.

## 12.2 Functional Notes
- templates show a Google login button (`/login/google`) but core `app.py` currently does not define that route.
- forecasting requires sufficient historical continuity; short/noisy data can reduce forecast quality.

## 12.3 Data Script Compatibility Notes
- older helper scripts (`init_inventory.py`, `bridge_the_gap.py`) reflect legacy assumptions and may not include latest shop_id-aware schema patterns.
- use these scripts carefully in multi-shop production-like usage.

## 12.4 Documentation Drift Note
- old `README.md` references entrypoints not matching current main runtime (`app.py` is current primary app).

---

## 13. Why This Hybrid Design Works Well

Your project uses:
- deterministic rules for critical operations (sales, inventory, reports)
- AI for language quality and flexible fallback
- statistical modeling for forecasting

This gives a practical balance:
- reliable business actions
- friendly conversational UX
- explainable numerical analytics

---

## 14. Suggested Next Improvements

1. Add full OAuth route for Google login button or remove button.
2. Add output sanitization for markdown rendering in UI.
3. Add unit tests for intent routing and parser edge cases.
4. Add role-based admin settings for thresholds and pricing update workflows.
5. Add lightweight API docs and a formal `requirements.txt`/lock file.
6. Add migration scripts versioning instead of only startup auto-migration logic.
7. Add server-side chat history persistence per shop (currently browser localStorage).

---

## 15. Quick Feature Checklist

Implemented now:
- authentication with shop_name
- personalized dashboard branding and shop display
- sale logging (known and new item flows)
- inventory checks with low-stock guidance
- daily/yesterday/date/month/week analysis with chart output
- weekly deterministic graph/report fix
- tomorrow sales outlook and reorder guidance
- long-horizon SARIMA forecast
- plus-button dataset upload (csv/xlsx/xls)
- voice input using browser speech recognition
- simple-language response rewriting for beginner users
- shop-level data isolation in DB and CSV paths

---

If you want, the next version of this guide can include sequence diagrams and request/response JSON examples for each endpoint.
