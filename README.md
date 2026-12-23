# Agentic AI Invoice Extractor

An invoice-processing application that turns invoice images and PDFs into structured records using **EasyOCR, an LLM-powered LangGraph workflow, parallel validation checks, and human review**.

**Live demo:** [Open Agentic AI Invoice Extractor](https://agentic-invoice-extractor.streamlit.app/)

> **Demo note:** The deployed app runs on Streamlit Community Cloud. Free Community Cloud apps can sleep after 12 hours without traffic. The app uses a local SQLite database; Streamlit does not guarantee that runtime changes to local files persist across restarts or redeployments. Treat the live app as a demonstration, not as durable storage for real financial documents. See [Streamlit's app management docs](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app) and [data connection docs](https://docs.streamlit.io/develop/concepts/connections/connecting-to-data).

---

## Overview

Manual invoice handling is repetitive: read a document, find the vendor and invoice number, capture dates and amounts, check whether the values look sensible, and save the record. This project automates much of that workflow while keeping a person in control when the extracted data needs review.

A user uploads one or more invoice images or PDFs. EasyOCR reads the document. A LangGraph workflow uses an LLM to clean OCR text and extract structured invoice fields. Independent rule-based validators then run in parallel. Based on the combined result, the document is saved, flagged for human review, rejected, or marked as a duplicate.

## What it does

- **Image and PDF input:** Upload PNG, JPG, JPEG, or PDF documents. PDFs are rendered page by page for OCR, with a configured maximum of 20 pages per PDF.
- **OCR with evidence:** EasyOCR extracts text and retains page numbers, detected text regions, bounding boxes, and token-level OCR confidence.
- **LLM-assisted extraction:** The LLM cleans noisy OCR text and returns structured JSON for vendor, invoice number, invoice date, total, currency, and line items. Optional subtotal, tax, shipping, discount, and rounding fields are extracted when present.
- **Parallel validation:** Independent checks examine document readability, required fields, date and currency format, amounts, OCR evidence, duplicates, and suspicious totals.
- **Conditional routing:** Results follow one of four outcomes: ready to save, needs human review, rejected, or duplicate.
- **Human-in-the-loop (HITL):** A reviewer can correct extracted fields, approve and revalidate an invoice, or reject it.
- **Duplicate protection:** Detects identical file content using SHA-256 and business-level duplicates using normalized vendor name plus invoice number.
- **Batch tracking:** Multiple uploaded files are tracked as a batch. Each file has its own status, so one file's failure does not stop the remaining files.
- **Invoice history and analytics:** Browse saved invoices, inspect extraction/validation details, view evidence and review history, and see totals and charts.

## Live application

[https://agentic-invoice-extractor.streamlit.app/](https://agentic-invoice-extractor.streamlit.app/)

The application has four main areas:

1. **Upload & Process** - upload one or more invoice images/PDFs and review batch results.
2. **View Invoices** - browse saved invoice records, inspect the raw processing result and evidence, and delete a record when required.
3. **Human Review** - inspect flagged fields, edit extracted values, approve and revalidate, or reject a document.
4. **Analytics** - view validation-status counts, totals grouped by currency, top vendors, and a processing timeline.

## Architecture

![Agentic Invoice Extractor end-to-end architecture](assets/architecture/invoice-architecture.svg)

### End-to-end flow

1. **Upload and intake:** Streamlit accepts PNG/JPG/JPEG/PDF files, creates a batch, calculates a SHA-256 hash, and checks for files already stored or waiting for review.
2. **OCR:** `OCRReader` uses EasyOCR for images. For PDFs, PyMuPDF renders each page and EasyOCR reads the rendered page. OCR output includes text and, when available, page-level detections and confidence.
3. **LangGraph state workflow:** `InvoiceProcessingAgent` passes a typed `InvoiceState` through the graph. The LLM first cleans the OCR text, then extracts the invoice fields as JSON.
4. **Parallel validation:** After extraction, independent deterministic validation nodes run in the same LangGraph step. Their outputs are collected by an aggregation node.
5. **Conditional route:** The aggregate result selects `ready_to_persist`, `needs_review`, `rejected`, or `duplicate`.
6. **Human review:** A flagged invoice's state is saved in the `human_reviews` table. A reviewer can edit fields and approve/revalidate or reject it. Approval resumes the workflow at the validation stage; the validators run again before the invoice is saved.
7. **Persistence and display:** SQLite stores invoices, batch progress, human-review records, and audit events. Streamlit renders the invoice history, review queue, processing details, and analytics.

### Where parallelism is used

**The validation checks for one invoice run in parallel.** They start after LLM extraction and join at the aggregation node. The current Streamlit batch loop processes uploaded files one at a time; it does not run all invoice files concurrently.

## LangGraph workflow

The graph is built with `StateGraph(InvoiceState)` in `agents/invoice_agent.py`.

| Stage                | What it does                                                                                                                         |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| Entry                | Starts a new processing run or routes a resumed review to revalidation.                                                              |
| Clean OCR            | Uses the LLM to correct likely OCR noise while preserving factual values. If cleaning fails, it falls back to the original OCR text. |
| Extract data         | Uses the LLM to produce structured JSON. Missing information should be `null`, not guessed.                                          |
| Parallel validators  | Run independent deterministic checks against the extracted data and OCR evidence.                                                    |
| Aggregate validation | Combines checks into an overall status and decides whether review is needed.                                                         |
| Conditional routing  | Sends the document to valid, review, invalid, or duplicate handling.                                                                 |
| Format output        | Returns a consistent result structure to the Streamlit application.                                                                  |

The graph uses standard LangGraph building blocks: `StateGraph`, nodes, edges, conditional edges, `compile()`, and `invoke()`.

## Validation checks

The validation layer in `utils/validators.py` is rule-based; it does not make another LLM call.

| Check            | What it looks for                                                                                                 |
| ---------------- | ----------------------------------------------------------------------------------------------------------------- |
| Document text    | Whether OCR produced enough readable text.                                                                        |
| Vendor           | Missing or placeholder vendor names.                                                                              |
| Invoice number   | Missing, placeholder, or unusually long invoice numbers.                                                          |
| Invoice date     | Whether the date can be parsed safely.                                                                            |
| Currency         | Whether the currency is a recognised three-letter code.                                                           |
| Amounts          | Whether the total is numeric; checks subtotal + tax when both are available; checks line-item amount formats.     |
| Field evidence   | Whether extracted values can be found in OCR page text/detections; records matched OCR confidence when available. |
| Duplicate        | Exact file hash or matching vendor + invoice number.                                                              |
| Suspicious total | Flags zero or negative totals for review rather than automatically assuming they are invalid.                     |

The combined status is one of `valid`, `review`, `invalid`, or `duplicate`. A warning generally routes the invoice to human review; a hard document-text error routes it to the invalid path.

## Human-in-the-loop review

HITL is used when validation finds warnings or uncertainty that should not be silently accepted.

1. The workflow saves a review payload containing the extraction, validation results, OCR evidence, and source context.
2. The Human Review tab shows the flagged checks and supporting evidence.
3. A reviewer can edit vendor, invoice number, date, total, currency, subtotal, tax, and line items.
4. **Approve & revalidate** applies the allowed corrections and runs the validation stage again.
5. If the invoice now passes, it is saved. If checks still require review, it remains in the queue. A reviewer can also reject it.

The current implementation persists resumable review state in the application's SQLite `human_reviews` table and resumes by invoking the graph in revalidation mode. It does **not** currently use a LangGraph checkpointer.

## Technology stack

| Area                   | Technology                         | Role                                                                                           |
| ---------------------- | ---------------------------------- | ---------------------------------------------------------------------------------------------- |
| UI and deployment      | Streamlit                          | Upload interface, review screens, invoice history, analytics, hosted demo                      |
| Workflow orchestration | LangGraph                          | Stateful graph, branching, parallel validation, revalidation path                              |
| LLM integration        | LangChain + `ChatOpenAI` interface | Calls the configured EURI OpenAI-compatible endpoint for OCR cleanup and structured extraction |
| OCR                    | EasyOCR                            | Text detection and recognition, including confidence and bounding-box output                   |
| PDF handling           | PyMuPDF                            | Renders PDF pages to images before OCR                                                         |
| Validation             | Python rules + `Decimal`           | Deterministic checks for fields, dates, currency, amounts, evidence and duplicates             |
| Database               | SQLite                             | Invoice records, batches, human reviews, and audit log                                         |
| Data handling          | Pandas, NumPy, Pillow              | Tabular display, numeric/image handling                                                        |
| ML runtime             | PyTorch CPU                        | EasyOCR model runtime                                                                          |
| Configuration          | python-dotenv                      | Loads local `.env` configuration                                                               |

## Data storage

The default database file is `invoice.db`, created automatically by `InvoiceDB`.

| SQLite table         | Purpose                                                                                                       |
| -------------------- | ------------------------------------------------------------------------------------------------------------- |
| `invoices`           | Extracted fields, validation result, raw workflow JSON, file hash, evidence, confidence and document metadata |
| `processing_batches` | One row per uploaded batch and aggregate counts                                                               |
| `processing_items`   | Per-file batch status, file hash, error and linked invoice ID                                                 |
| `human_reviews`      | Pending/reviewed status, saved workflow payload, reviewer corrections and decision                            |
| `invoice_audit_log`  | Create, update, correction and delete events                                                                  |

The uploaded file is written to a temporary path for OCR and then removed. The database stores extracted information and processing metadata; it does not act as a permanent file store for the original invoice image/PDF.

## Project structure

```text
Agentic-AI-Invoice-Extractor/
├── app.py                         # Streamlit application and end-to-end UI flow
├── run.py                         # Optional local launcher with API-key check
├── requirements.txt               # Python dependencies
├── apply_invoice_fixes.py          # Maintenance/repair helper
├── repair_review_history.py        # Review-history repair helper
├── invoice_generator.ipynb         # Development notebook
├── invoice_processor.ipynb         # Processing notebook
├── invoices/                       # Sample invoice images for testing/demo
├── agents/
│   ├── __init__.py
│   └── invoice_agent.py            # LangGraph state, nodes, routes and HITL resume
├── utils/
│   ├── __init__.py
│   ├── ocr.py                     # EasyOCR + PyMuPDF image/PDF OCR
│   ├── validators.py              # Deterministic validation and duplicate checks
│   └── database.py                # SQLite schema, migrations and CRUD operations
├── tests/
│   ├── test_database.py            # SQLite, migration, batch, duplicate and review tests
│   └── test_validators.py          # Amount, date, currency, evidence and duplicate tests
├── invoices/                      # Sample invoice images
├── docs/
│   ├── ARCHITECTURE.md
│   ├── PROJECT_SUMMARY.md
│   └── QUICKSTART.md
├── assets/
│   ├── architecture/
│   │   └── invoice-architecture.png
│   └── screenshots/                # Add the screenshots listed below
└── .streamlit/
    └── config.toml                # Streamlit theme and server settings
```

## Run locally

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Agentic-AI-Invoice-Extractor
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements install the CPU PyTorch build used by EasyOCR. The first OCR run may download EasyOCR model files, so the first document can take longer.

### 4. Configure the API key

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_euri_api_key
```

The application calls the EURI-compatible endpoint configured in `agents/invoice_agent.py`. Do not commit `.env` or paste API credentials into screenshots or README files. For Streamlit Community Cloud, add `OPENAI_API_KEY` in the app's Secrets settings.

### 5. Start the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

Optional launcher:

```bash
python run.py
```

## Run tests

Install pytest if it is not already available:

```bash
python -m pip install pytest
python -m pytest -q
```

The included tests cover database migrations and CRUD behaviour, duplicate handling, batch counts, human-review persistence, amount parsing/reconciliation, date/currency validation, OCR evidence matching, and business duplicate detection.

## Important implementation notes

- **Not a vector RAG system:** duplicate context is loaded from SQLite for duplicate checks. The repository does not implement embeddings or a vector database.
- **Not a multi-agent swarm:** the main workflow is one LangGraph state graph with LLM-backed cleanup/extraction nodes and deterministic validation nodes.
- **Parallel validation vs. batch processing:** validation nodes run in parallel for a single invoice; the current upload loop processes files sequentially.
- **No LangGraph checkpointer:** human-review snapshots and decisions are stored in SQLite and the graph is invoked again in revalidation mode.
- **SQLite on Community Cloud:** local database files are not guaranteed to survive app restarts or redeployments. Use an external managed database before relying on this for real or long-lived financial records.
- **Human verification matters:** OCR and LLM extraction can make mistakes. The validation and review workflow reduces risk but does not replace accounting approval.

## Screenshots

Add real screenshots to `assets/screenshots/` using these names, then uncomment or retain the Markdown image links below.

| File name                    | What to capture                                                             |
| ---------------------------- | --------------------------------------------------------------------------- |
| `01-upload-and-batch.png`    | Upload tab with multiple sample invoice files and batch progress/results    |
| `02-extracted-invoice.png`   | Extracted vendor, invoice number, date, total, currency and line items      |
| `03-validation-evidence.png` | Validation checks, warnings, field evidence and OCR confidence              |
| `04-human-review-queue.png`  | Flagged invoice, editable fields, and approve/revalidate or reject controls |
| `05-invoice-history.png`     | Saved invoice table and selected invoice details                            |
| `06-analytics-dashboard.png` | Validation-status chart, totals by currency, top vendors and timeline       |

### Upload and batch processing

![Upload and batch processing](assets/screenshots/01-upload-and-batch.png)

### Extracted invoice fields

![Extracted invoice fields](assets/screenshots/02-extracted-invoice.png)

### Validation and OCR evidence

![Validation and OCR evidence](assets/screenshots/03-validation-evidence.png)

### Human review queue

![Human review queue](assets/screenshots/04-human-review-queue.png)

### Invoice history

![Invoice history](assets/screenshots/05-invoice-history.png)

### Analytics dashboard

![Analytics dashboard](assets/screenshots/06-analytics-dashboard.png)

---

## Future improvements

- Move invoice records and review state to a managed database for durable cloud persistence.
- Add authentication and role-based access for reviewers.
- Add encrypted object storage for original documents when retention is required.
- Add automated end-to-end tests and monitoring for extraction quality and review outcomes.
- Consider a background worker/queue for large batches and higher throughput.
