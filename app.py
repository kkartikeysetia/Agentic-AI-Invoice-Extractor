"""Streamlit UI for the Agentic Invoice Processor.

Keeps the original upload, invoice list, and analytics experience while adding
multi-file image/PDF processing, batch tracking, duplicate handling, and a
human-review queue backed by the existing InvoiceDB and InvoiceProcessingAgent.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agents.invoice_agent import InvoiceProcessingAgent
from utils.database import DuplicateInvoiceError, InvoiceDB
from utils.ocr import OCRReader

load_dotenv()

st.set_page_config(
    page_title="🤖 Agentic Invoice Processor",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Keep the original application's light, readable styling.
st.markdown(
    """
<style>
    .stApp, [data-testid="stAppViewContainer"] { background-color: #ffffff !important; }
    .main-header {
        font-size: 3rem; font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    * { color: #1f2937 !important; }
    .stText, .stMarkdown, p, div, span, label, h1, h2, h3, h4, h5, h6 {
        color: #1f2937 !important;
    }
    .main .block-container { background-color: #ffffff !important; color: #1f2937 !important; }
    .ocr-text-box, .cleaned-text-box {
        padding: 1rem; margin: 1rem 0; border-radius: 4px;
        font-family: 'Courier New', monospace; font-size: 13px;
        line-height: 1.8; white-space: pre-wrap; overflow-wrap: anywhere;
    }
    .ocr-text-box { background-color: #f9fafb; border-left: 4px solid #3b82f6; }
    .cleaned-text-box { background-color: #f0fdf4; border-left: 4px solid #10b981; }
    .stMetric {
        background-color: #ffffff; padding: 1rem; border-radius: 0.75rem;
        border: 1px solid #e5e7eb; box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .stMetric label { color: #6b7280 !important; font-weight: 500; }
    .stMetric [data-testid="stMetricValue"] { color: #111827 !important; font-weight: 700; }
    .processing-step, .data-card {
        background-color: #ffffff; border: 1px solid #e5e7eb; border-radius: 8px;
        padding: 1rem 1.25rem; margin: 0.5rem 0;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05);
    }
    [data-testid="stSidebar"] { background-color: #f9fafb !important; }
    [data-testid="stSidebar"] * { color: #1f2937 !important; }
    .stSelectbox label, .stTextInput label, .stFileUploader label,
    .stTextArea label { color: #1f2937 !important; font-weight: 600; }
    [data-testid="stMarkdownContainer"] { color: #1f2937 !important; }
    .stJson, [data-testid="stJson"] {
        background-color: #ffffff !important; color: #1f2937 !important;
        border: 1px solid #e5e7eb !important; border-radius: 8px;
    }
    code { background-color: #f9fafb !important; color: #1f2937 !important; }
    .stButton > button { font-weight: 600; border-radius: 8px; }
    .dataframe { background-color: #ffffff !important; }
    .dataframe th { background-color: #f3f4f6 !important; color: #111827 !important; }
    .dataframe td { color: #1f2937 !important; }
</style>
""",
    unsafe_allow_html=True,
)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".pdf"}
MODEL_OPTIONS = ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"]


def _init_session_state() -> None:
    if "ocr_reader" not in st.session_state:
        st.session_state.ocr_reader = OCRReader()
    if "db" not in st.session_state:
        st.session_state.db = InvoiceDB()
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = "gpt-4o-mini"
    if "agent" not in st.session_state:
        st.session_state.agent = InvoiceProcessingAgent(
            model_name=st.session_state.selected_model,
            db=st.session_state.db,
        )
    if "agent_model" not in st.session_state:
        st.session_state.agent_model = st.session_state.selected_model
    if "processing_history" not in st.session_state:
        st.session_state.processing_history = []
    if "last_batch_results" not in st.session_state:
        st.session_state.last_batch_results = []
    if "last_batch_id" not in st.session_state:
        st.session_state.last_batch_id = None


def _json_value(value: Any, fallback: Any) -> Any:
    """Decode a DB JSON field while also accepting already-decoded values."""
    if isinstance(value, (dict, list)):
        return value
    if value in (None, ""):
        return fallback
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return fallback


def _page_texts(ocr_document: Mapping[str, Any]) -> list[str]:
    pages = ocr_document.get("pages") or []
    texts: list[str] = []
    if isinstance(pages, Sequence) and not isinstance(pages, (str, bytes)):
        for page in pages:
            if isinstance(page, Mapping):
                text = page.get("text") or page.get("full_text") or ""
                if text:
                    texts.append(str(text))
            elif isinstance(page, str) and page.strip():
                texts.append(page)
    return texts


def _normalize_ocr_result(raw_result: Any, reader: OCRReader, file_path: str) -> tuple[str, Optional[dict]]:
    """Normalize detailed OCR output without assuming one exact return shape.

    The validators use ``pages[].page_number``, ``pages[].text`` and optional
    ``pages[].detections[]``. Keep the detailed document intact when available.
    """
    ocr_document: Optional[dict] = None
    ocr_text = ""

    if isinstance(raw_result, Mapping):
        ocr_document = dict(raw_result)
        ocr_text = str(
            raw_result.get("full_text")
            or raw_result.get("text")
            or raw_result.get("ocr_text")
            or ""
        ).strip()
        if not ocr_text:
            ocr_text = "\n\n".join(_page_texts(raw_result)).strip()
    elif isinstance(raw_result, str):
        ocr_text = raw_result.strip()
    elif isinstance(raw_result, Sequence) and not isinstance(raw_result, (str, bytes)):
        # Accommodate readers that return a list of page records.
        page_records = [item for item in raw_result if isinstance(item, Mapping)]
        if page_records:
            ocr_document = {"pages": [dict(item) for item in page_records]}
            ocr_text = "\n\n".join(_page_texts(ocr_document)).strip()
        else:
            ocr_text = "\n".join(str(item) for item in raw_result).strip()

    if not ocr_text:
        # The legacy read_text method remains a supported fallback.
        ocr_text = reader.read_text(file_path) or ""

    if ocr_document is not None:
        ocr_document.setdefault("full_text", ocr_text)
        pages = ocr_document.get("pages")
        if isinstance(pages, list):
            for index, page in enumerate(pages, start=1):
                if isinstance(page, dict):
                    page.setdefault("page_number", index)
                    page.setdefault("text", "")

    return ocr_text, ocr_document


def _run_ocr(file_bytes: bytes, file_name: str) -> tuple[str, Optional[dict], int, str]:
    """Write one upload to a safe temporary path and run image/PDF OCR."""
    extension = Path(file_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension or '(no extension)'}")

    temp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=extension, prefix="invoice_", delete=False
        ) as temp_file:
            temp_file.write(file_bytes)
            temp_path = temp_file.name

        reader = st.session_state.ocr_reader
        detailed_method = getattr(reader, "read_text_detailed", None)
        if callable(detailed_method):
            raw_result = detailed_method(temp_path)
        else:
            raw_result = reader.read_text(temp_path)

        ocr_text, ocr_document = _normalize_ocr_result(raw_result, reader, temp_path)
        pages = (ocr_document or {}).get("pages") or []
        declared_page_count = (ocr_document or {}).get("page_count")
        if isinstance(pages, list) and pages:
            page_count = len(pages)
        elif isinstance(declared_page_count, int) and declared_page_count > 0:
            page_count = declared_page_count
        else:
            page_count = 1 if ocr_text else 0
        return ocr_text, ocr_document, page_count, extension.lstrip(".")
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def _pending_review_context(db: InvoiceDB) -> tuple[list[dict], set[str]]:
    """Include pending review documents in duplicate checks, not just invoices."""
    existing_invoices = db.get_all_invoices(limit=10000)
    existing_hashes = set(db.get_existing_file_hashes())
    for review in db.get_pending_reviews(limit=10000):
        payload = review.get("review_payload") or {}
        saved_state = payload.get("state") or {}
        file_hash = saved_state.get("file_hash")
        if file_hash:
            existing_hashes.add(str(file_hash))
        extracted = saved_state.get("extracted_data") or {}
        if isinstance(extracted, Mapping):
            existing_invoices.append(
                {
                    "id": f"review-{review.get('id')}",
                    "file_name": saved_state.get("file_name") or review.get("file_name"),
                    "vendor": extracted.get("vendor"),
                    "number": extracted.get("number"),
                }
            )
    return existing_invoices, existing_hashes


def _persist_result(
    file_name: str,
    file_hash: str,
    result: dict,
    document_type: str,
    page_count: int,
    batch_id: str,
) -> Optional[int]:
    """Persist non-duplicate, non-pending-review outcomes for traceability.

    Pending-review documents live in human_reviews until approved. This avoids
    matching a document against its own invoice row during review revalidation.
    """
    db = st.session_state.db
    route = result.get("processing_route")
    if route == "needs_review" or route == "duplicate":
        return None

    validation_status = result.get("validation_status", "invalid")
    review_status = "not_required"
    try:
        return db.insert_invoice(
            file_name=file_name,
            data=result.get("extracted_data") or {},
            raw_json=result,
            validation_status=validation_status,
            errors=result.get("errors") or [],
            file_hash=file_hash,
            original_file_name=file_name,
            confidence=result.get("confidence") or {},
            evidence=result.get("evidence") or {},
            document_type=document_type,
            page_count=page_count,
            thread_id=result.get("thread_id"),
            review_status=review_status,
            batch_id=batch_id,
        )
    except DuplicateInvoiceError:
        result["processing_route"] = "duplicate"
        result["overall_status"] = "duplicate"
        result["validation_status"] = "warning"
        result.setdefault("warnings", []).append(
            "This exact file content was stored while the current file was processing."
        )
        return None


def process_invoice(uploaded_file: Any, batch_id: str) -> dict:
    """Process a single upload. Exceptions are returned per file, not raised."""
    file_name = str(uploaded_file.name)
    extension = Path(file_name).suffix.lower()
    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    db = st.session_state.db

    result_summary = {
        "file_name": file_name,
        "file_hash": file_hash,
        "processing_route": "failed",
        "validation_status": "invalid",
        "errors": [],
        "warnings": [],
        "db_id": None,
        "batch_id": batch_id,
    }

    batch_item_id: Optional[int] = None
    try:
        batch_item_id = db.add_batch_item(
            batch_id=batch_id,
            file_name=file_name,
            file_hash=file_hash,
            status="processing",
        )
        result_summary["batch_item_id"] = batch_item_id

        if extension not in SUPPORTED_EXTENSIONS:
            message = f"Unsupported file type: {extension or '(no extension)'}"
            db.update_batch_item(batch_item_id, "rejected", error=message)
            result_summary["processing_route"] = "rejected"
            result_summary["errors"] = [message]
            return result_summary
        if not file_bytes:
            message = "The uploaded file is empty."
            db.update_batch_item(batch_item_id, "rejected", error=message)
            result_summary["processing_route"] = "rejected"
            result_summary["errors"] = [message]
            return result_summary

        existing_invoice = db.get_invoice_by_hash(file_hash)
        pending_reviews = db.get_pending_reviews(limit=10000)
        already_pending = False
        for review in pending_reviews:
            saved_state = (review.get("review_payload") or {}).get("state") or {}
            if saved_state.get("file_hash") == file_hash:
                already_pending = True
                result_summary["existing_review_thread"] = review.get("thread_id")
                break

        if existing_invoice or already_pending:
            db.update_batch_item(batch_item_id, "duplicate")
            result_summary.update(
                {
                    "processing_route": "duplicate",
                    "overall_status": "duplicate",
                    "validation_status": "warning",
                    "warnings": [
                        "This file has already been processed or is waiting for human review."
                    ],
                    "existing_invoice_id": existing_invoice.get("id") if existing_invoice else None,
                }
            )
            return result_summary

        is_pdf = extension == ".pdf"
        ocr_msg = (
            f"🔍 Running OCR on PDF: {file_name} "
            "(first run may download EasyOCR models; PDFs are slower on CPU)"
            if is_pdf
            else f"🔍 Running OCR: {file_name}"
        )
        with st.spinner(f"🔍 Running OCR: {file_name}"):
            ocr_text, ocr_document, page_count, document_type = _run_ocr(file_bytes, file_name)

        duplicate_context, existing_hashes = _pending_review_context(db)
        with st.spinner(f"🤖 Extracting and validating: {file_name}"):
            result = st.session_state.agent.process(
                file_name=file_name,
                ocr_text=ocr_text,
                ocr_document=ocr_document,
                file_hash=file_hash,
                file_bytes=file_bytes,
                existing_invoices=duplicate_context,
                existing_file_hashes=existing_hashes,
                db=db,
                document_type=document_type,
                page_count=page_count,
                batch_id=batch_id,
            )

        route = result.get("processing_route", "rejected")
        row_id = _persist_result(
            file_name, file_hash, result, document_type, page_count, batch_id
        )
        result["db_id"] = row_id
        result["file_hash"] = file_hash
        result["ocr_text"] = ocr_text
        result["ocr_document"] = ocr_document
        result["document_type"] = document_type
        result["page_count"] = page_count
        result["batch_id"] = batch_id

        if route == "ready_to_persist" and row_id is not None:
            db.update_batch_item(batch_item_id, "completed", invoice_id=row_id)
        elif route == "needs_review":
            # The agent has already created a durable human_reviews row.
            db.update_batch_item(batch_item_id, "needs_review")
        elif route == "duplicate" or result.get("processing_route") == "duplicate":
            db.update_batch_item(batch_item_id, "duplicate")
        else:
            db.update_batch_item(batch_item_id, "rejected", invoice_id=row_id)

        result_summary.update(result)
        result_summary["db_id"] = row_id
        return result_summary

    except DuplicateInvoiceError as exc:
        if batch_item_id is not None:
            try:
                db.update_batch_item(batch_item_id, "duplicate", error=str(exc))
            except Exception:
                pass
        result_summary.update(
            {
                "processing_route": "duplicate",
                "overall_status": "duplicate",
                "validation_status": "warning",
                "warnings": [str(exc)],
            }
        )
        return result_summary
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        if batch_item_id is not None:
            try:
                db.update_batch_item(batch_item_id, "failed", error=message)
            except Exception:
                pass
        result_summary.update(
            {
                "processing_route": "failed",
                "overall_status": "invalid",
                "validation_status": "invalid",
                "errors": [message],
            }
        )
        return result_summary


def _display_processing_result(result: Mapping[str, Any]) -> None:
    route = result.get("processing_route", "failed")
    labels = {
        "ready_to_persist": ("✅ Saved", "success"),
        "needs_review": ("🟡 Awaiting human review", "warning"),
        "duplicate": ("♻️ Duplicate", "info"),
        "rejected": ("⛔ Rejected", "error"),
        "rejected_by_reviewer": ("⛔ Rejected by reviewer", "error"),
        "failed": ("❌ Processing failed", "error"),
    }
    label, level = labels.get(route, (route.replace("_", " ").title(), "info"))
    with st.expander(f"{label} — {result.get('file_name', 'Invoice')}", expanded=route in {"needs_review", "failed"}):
        st.write(f"**Workflow route:** `{route}`")
        if result.get("db_id"):
            st.write(f"**Database ID:** {result['db_id']}")
        if result.get("thread_id"):
            st.write(f"**Review thread:** `{result['thread_id']}`")
        if result.get("existing_review_thread"):
            st.write(f"**Existing review thread:** `{result['existing_review_thread']}`")
        data = result.get("extracted_data") or {}
        if data:
            columns = st.columns(4)
            columns[0].metric("Vendor", str(data.get("vendor") or "N/A")[:28])
            columns[1].metric("Invoice #", str(data.get("number") or "N/A")[:28])
            columns[2].metric("Date", str(data.get("date") or "N/A"))
            total = data.get("total")
            currency = data.get("currency") or ""
            columns[3].metric("Total", f"{currency} {total}" if total not in (None, "") else "N/A")
            if data.get("line_items"):
                st.markdown("**Line items**")
                st.dataframe(pd.DataFrame(data["line_items"]), width="stretch", hide_index=True)
        errors = result.get("errors") or []
        warnings = result.get("warnings") or []
        if errors:
            st.error("\n".join(str(item) for item in errors))
        if warnings:
            st.warning("\n".join(str(item) for item in warnings))
        if result.get("validation_result"):
            with st.expander("Validation checks", expanded=False):
                st.json(result["validation_result"])
        if result.get("confidence"):
            st.markdown("**Evidence-backed OCR confidence**")
            st.json(result["confidence"])
        if result.get("evidence"):
            with st.expander("Field evidence", expanded=False):
                st.json(result["evidence"])
        if result.get("ocr_text"):
            with st.expander("OCR text", expanded=False):
                st.code(str(result["ocr_text"]), language="text")
        if result.get("clean_text"):
            with st.expander("AI-cleaned text", expanded=False):
                st.code(str(result["clean_text"]), language="text")
        if result.get("extracted_data"):
            with st.expander("Extracted JSON", expanded=False):
                st.json(result["extracted_data"])


def _render_sidebar() -> None:
    with st.sidebar:
        st.header("⚙️ Configuration")
        model = st.selectbox("AI Model", MODEL_OPTIONS, key="selected_model")
        if model != st.session_state.agent_model:
            st.session_state.agent = InvoiceProcessingAgent(
                model_name=model,
                db=st.session_state.db,
            )
            st.session_state.agent_model = model

        st.divider()
        st.subheader("📊 Statistics")
        stats = st.session_state.db.get_stats()
        metric_cols = st.columns(2)
        metric_cols[0].metric("Total invoices", stats["total_invoices"])
        metric_cols[1].metric("Valid invoices", stats["valid_invoices"])
        st.metric("Pending reviews", stats.get("pending_reviews", 0))
        if stats["total_amount"]:
            st.metric("Total amount (all currencies)", f"{stats['total_amount']:,.2f}")
            st.metric("Average amount", f"{stats['average_amount']:,.2f}")


def _render_upload_tab() -> None:
    st.header("📤 Upload & Process Invoices")
    st.markdown(
        "Upload multiple invoice images or PDFs. Each file is processed independently; "
        "a failure in one file will not stop the remaining files."
    )
    uploaded_files = st.file_uploader(
        "Choose invoice images or PDFs",
        type=["png", "jpg", "jpeg", "pdf"],
        accept_multiple_files=True,
        help="Supported formats: PNG, JPG, JPEG and PDF. PDFs are processed page by page by the OCR reader.",
    )

    if uploaded_files:
        total_size = sum(getattr(item, "size", 0) for item in uploaded_files)
        st.info(f"📄 **{len(uploaded_files)} file(s) selected** · {total_size / 1024:.1f} KB total")
        preview_cols = st.columns(min(3, len(uploaded_files)))
        for index, uploaded_file in enumerate(uploaded_files):
            with preview_cols[index % len(preview_cols)]:
                st.write(f"**{uploaded_file.name}**")
                if Path(uploaded_file.name).suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    try:
                        st.image(uploaded_file, width="stretch")
                    except Exception:
                        st.caption("Image preview unavailable")
                else:
                    st.caption("PDF document")

        if st.button("🚀 Process selected files", type="primary", width="stretch"):
            batch_id = st.session_state.db.create_batch()
            st.session_state.last_batch_id = batch_id
            batch_results: list[dict] = []
            seen_hashes: set[str] = set()
            progress = st.progress(0.0, text="Starting batch processing...")
            for index, uploaded_file in enumerate(uploaded_files, start=1):
                content_hash = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
                if content_hash in seen_hashes:
                    batch_results.append(
                        {
                            "file_name": uploaded_file.name,
                            "file_hash": content_hash,
                            "processing_route": "duplicate",
                            "validation_status": "warning",
                            "warnings": ["The same file appears more than once in this upload batch; it was not processed twice."],
                            "errors": [],
                        }
                    )
                else:
                    seen_hashes.add(content_hash)
                    batch_results.append(process_invoice(uploaded_file, batch_id))
                progress.progress(index / len(uploaded_files), text=f"Processed {index} of {len(uploaded_files)} files")
            st.session_state.last_batch_results = batch_results
            st.session_state.processing_history.extend(batch_results)
            st.success(f"Batch finished. Batch ID: {batch_id}")

    if st.session_state.last_batch_results:
        st.subheader("Latest batch results")
        for result in st.session_state.last_batch_results:
            _display_processing_result(result)
        if st.session_state.last_batch_id:
            batch = st.session_state.db.get_batch(st.session_state.last_batch_id)
            if batch:
                cols = st.columns(4)
                cols[0].metric("Files", batch.get("total_files", 0))
                cols[1].metric("Completed", batch.get("completed_files", 0))
                cols[2].metric("Failed", batch.get("failed_files", 0))
                cols[3].metric("Batch status", batch.get("status", "unknown").title())


def _update_batch_after_review(saved_state: Mapping[str, Any], status: str, invoice_id: Optional[int] = None) -> None:
    """Keep the originating batch item status in sync with a review decision."""
    batch_id = saved_state.get("batch_id")
    file_hash = saved_state.get("file_hash")
    if not batch_id or not file_hash:
        return
    for item in st.session_state.db.get_batch_items(str(batch_id)):
        if item.get("file_hash") == file_hash:
            st.session_state.db.update_batch_item(
                int(item["id"]), status, invoice_id=invoice_id
            )
            return


def _render_review_history(db: InvoiceDB) -> None:
    st.markdown("---")
    st.subheader("Review History")
    st.caption("Completed human-review decisions, including rejected invoices.")

    history = db.get_review_history(limit=200)
    if not history:
        st.info("No completed review decisions yet.")
        return

    rows = []
    for item in history:
        status = str(item.get("status") or "unknown")
        decision = str(item.get("decision") or status).lower()
        if decision in {"reject", "rejected", "rejected_by_reviewer"} or status.startswith("reject"):
            decision_label = "Rejected"
        elif decision in {"approve", "approved", "completed"} or status == "completed":
            decision_label = "Approved"
        else:
            decision_label = decision.replace("_", " ").title()
        reviewed_at = item.get("resumed_at") or item.get("updated_at") or item.get("created_at")
        rows.append(
            {
                "File": item.get("file_name") or "Unknown document",
                "Vendor": item.get("vendor") or "—",
                "Invoice #": item.get("number") or "—",
                "Date": item.get("date") or "—",
                "Total": item.get("total") if item.get("total") is not None else "—",
                "Currency": item.get("currency") or "—",
                "Decision": decision_label,
                "Review status": status.replace("_", " ").title(),
                "Reviewed at": reviewed_at or "—",
            }
        )

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    for item in history:
        status = str(item.get("status") or "unknown")
        raw_decision = str(item.get("decision") or status).lower()
        if raw_decision in {"reject", "rejected", "rejected_by_reviewer"} or status.startswith("reject"):
            decision = "Rejected"
        elif raw_decision in {"approve", "approved", "completed"} or status == "completed":
            decision = "Approved"
        else:
            decision = raw_decision.replace("_", " ").title()
        file_name = item.get("file_name") or "Unknown document"
        reviewed_at = item.get("resumed_at") or item.get("updated_at") or item.get("created_at")
        with st.expander(f"{decision} — {file_name} · {reviewed_at or 'date unavailable'}"):
            st.write(f"**Review status:** {status.replace('_', ' ').title()}")
            st.write(f"**Review thread:** `{item.get('thread_id') or '—'}`")
            if item.get("vendor") or item.get("number") or item.get("total") is not None:
                st.write(
                    {
                        "Vendor": item.get("vendor"),
                        "Invoice number": item.get("number"),
                        "Date": item.get("date"),
                        "Total": item.get("total"),
                        "Currency": item.get("currency"),
                    }
                )
            reviewer_payload = item.get("reviewer_payload")
            if reviewer_payload:
                st.markdown("**Saved reviewer decision / corrections**")
                st.json(reviewer_payload)


def _render_review_tab() -> None:
    st.header("🧑‍⚖️ Human Review Queue")
    st.caption("Review flagged fields, correct extracted values, then approve and revalidate or reject the document.")
    db = st.session_state.db
    pending_reviews = db.get_pending_reviews(limit=200)

    if not pending_reviews:
        st.success("There are no pending invoices to review.")
        _render_review_history(db)
        return

    st.write(f"**{len(pending_reviews)} invoice(s) awaiting review**")
    for review in pending_reviews:
        review_payload = review.get("review_payload") or {}
        saved_state = review_payload.get("state") or {}
        data = saved_state.get("extracted_data") or {}
        file_name = saved_state.get("file_name") or review.get("file_name") or "Invoice"
        thread_id = review.get("thread_id")
        validation = saved_state.get("validation_result") or review_payload.get("validation_result") or {}

        with st.expander(f"🟡 {file_name} · Review #{review.get('id')}", expanded=True):
            st.write(f"**Review thread:** `{thread_id}`")
            if validation.get("warnings"):
                st.warning("\n".join(str(item) for item in validation["warnings"]))
            if validation.get("errors"):
                st.error("\n".join(str(item) for item in validation["errors"]))
            checks = validation.get("checks") or []
            if checks:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Check": item.get("name"),
                                "Status": item.get("status"),
                                "Message": item.get("message"),
                            }
                            for item in checks
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )

            evidence = saved_state.get("evidence") or {}
            if evidence:
                with st.expander("Field evidence and OCR confidence", expanded=False):
                    st.json(evidence)

            with st.form(key=f"review_form_{review.get('id')}"):
                st.markdown("**Review or correct extracted fields**")
                col1, col2 = st.columns(2)
                with col1:
                    vendor = st.text_input("Vendor", value=str(data.get("vendor") or ""))
                    invoice_number = st.text_input("Invoice number", value=str(data.get("number") or ""))
                    invoice_date = st.text_input("Invoice date", value=str(data.get("date") or ""), help="Use YYYY-MM-DD where possible.")
                with col2:
                    total = st.text_input("Total amount", value="" if data.get("total") is None else str(data.get("total")))
                    currency = st.text_input("Currency code", value=str(data.get("currency") or ""))
                    subtotal = st.text_input("Subtotal (optional)", value="" if data.get("subtotal") is None else str(data.get("subtotal")))
                    tax = st.text_input("Tax (optional)", value="" if data.get("tax") is None else str(data.get("tax")))
                line_items_text = st.text_area(
                    "Line items JSON",
                    value=json.dumps(data.get("line_items") or [], ensure_ascii=False, indent=2),
                    height=140,
                    help="Keep this as a JSON list. Leave it unchanged if no correction is needed.",
                )
                approve_clicked = st.form_submit_button("✅ Approve & revalidate", type="primary")
                reject_clicked = st.form_submit_button("⛔ Reject invoice")

            if approve_clicked or reject_clicked:
                corrections: dict[str, Any] = {
                    "vendor": vendor.strip() or None,
                    "number": invoice_number.strip() or None,
                    "date": invoice_date.strip() or None,
                    "total": total.strip() or None,
                    "currency": currency.strip() or None,
                    "subtotal": subtotal.strip() or None,
                    "tax": tax.strip() or None,
                }
                try:
                    parsed_items = json.loads(line_items_text or "[]")
                    if not isinstance(parsed_items, list):
                        raise ValueError("Line items must be a JSON list.")
                    corrections["line_items"] = parsed_items
                except (json.JSONDecodeError, ValueError) as exc:
                    st.error(f"Line items JSON is invalid: {exc}")
                    continue

                try:
                    with st.spinner("Revalidating reviewed invoice..."):
                        reviewed_result = st.session_state.agent.resume_after_review(
                            thread_id=thread_id,
                            corrections=corrections if approve_clicked else None,
                            decision="approve" if approve_clicked else "reject",
                            db=db,
                        )

                    route = reviewed_result.get("processing_route")
                    if approve_clicked and route == "ready_to_persist":
                        # Pending invoices are deliberately not inserted before review;
                        # this prevents the invoice from matching itself as a duplicate.
                        try:
                            row_id = db.insert_invoice(
                                file_name=file_name,
                                data=reviewed_result.get("extracted_data") or {},
                                raw_json=reviewed_result,
                                validation_status=reviewed_result.get("validation_status", "valid"),
                                errors=reviewed_result.get("errors") or [],
                                file_hash=saved_state.get("file_hash"),
                                original_file_name=file_name,
                                confidence=reviewed_result.get("confidence") or {},
                                evidence=reviewed_result.get("evidence") or {},
                                document_type=saved_state.get("document_type"),
                                page_count=saved_state.get("page_count"),
                                thread_id=thread_id,
                                review_status="completed",
                                batch_id=saved_state.get("batch_id"),
                            )
                            _update_batch_after_review(saved_state, "completed", invoice_id=row_id)
                            st.success(f"Invoice approved, revalidated and saved. Database ID: {row_id}")
                        except DuplicateInvoiceError:
                            _update_batch_after_review(saved_state, "duplicate")
                            st.warning("The invoice was approved, but an identical file was already saved. It was not inserted again.")
                    elif not approve_clicked:
                        _update_batch_after_review(saved_state, "rejected")
                        st.success("Invoice rejected. The review decision has been recorded.")
                    elif route == "needs_review":
                        _update_batch_after_review(saved_state, "needs_review")
                        st.warning("Some checks still need review. The updated invoice remains in the review queue.")
                    elif route == "duplicate":
                        _update_batch_after_review(saved_state, "duplicate")
                        st.warning("Revalidation identified this invoice as a duplicate. It was not saved again.")
                    else:
                        _update_batch_after_review(saved_state, "rejected")
                        st.error("The reviewed invoice did not pass revalidation and was rejected.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not complete the review action: {type(exc).__name__}: {exc}")

            clean_text = saved_state.get("clean_text") or saved_state.get("ocr_text")
            if clean_text:
                with st.expander("Source text", expanded=False):
                    st.code(str(clean_text), language="text")

    _render_review_history(db)


def _render_invoices_tab() -> None:
    st.header("📋 Processed Invoices")
    if st.button("🔄 Refresh invoice list", width="content"):
        st.rerun()

    invoices = st.session_state.db.get_all_invoices(limit=1000)
    if not invoices:
        st.info("No saved invoices yet. Valid and rejected documents appear here; pending-review documents are shown in the Human Review tab.")
        _render_review_history(st.session_state.db)
        return

    df = pd.DataFrame(invoices)
    expected_columns = [
        "id", "file_name", "vendor", "number", "date", "total",
        "currency", "validation_status", "review_status", "created_at",
    ]
    for column in expected_columns:
        if column not in df.columns:
            df[column] = None
    display_df = df[expected_columns].copy()
    display_df.columns = [
        "ID", "File", "Vendor", "Invoice #", "Date", "Total",
        "Currency", "Status", "Review", "Created",
    ]
    display_df["Created"] = pd.to_datetime(display_df["Created"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M")
    def format_invoice_total(row: pd.Series) -> str:
        value = row["Total"]
        currency = str(row["Currency"] or "").strip()
        if pd.isna(value):
            return "N/A"
        numeric_value = pd.to_numeric(str(value).replace(",", ""), errors="coerce")
        if pd.notna(numeric_value):
            return f"{currency} {numeric_value:,.2f}".strip()
        return f"{currency} {value}".strip()

    display_df["Total"] = display_df.apply(format_invoice_total, axis=1)
    st.dataframe(display_df, width="stretch", hide_index=True)

    st.subheader("📄 Invoice Details")
    selected_id = st.selectbox(
        "Select invoice ID to view details",
        options=df["id"].astype(int).tolist(),
        format_func=lambda value: f"Invoice #{value}",
    )
    invoice = st.session_state.db.get_invoice_by_id(int(selected_id)) if selected_id else None
    if invoice:
        left, right = st.columns(2)
        with left:
            st.markdown("**Invoice information**")
            st.json(
                {
                    "Vendor": invoice.get("vendor"),
                    "Invoice number": invoice.get("number"),
                    "Date": invoice.get("date"),
                    "Total": invoice.get("total"),
                    "Currency": invoice.get("currency"),
                    "Validation status": invoice.get("validation_status"),
                    "Review status": invoice.get("review_status"),
                    "Document type": invoice.get("document_type"),
                    "Page count": invoice.get("page_count"),
                }
            )
        with right:
            issues = _json_value(invoice.get("errors"), [])
            if issues:
                st.warning("\n".join(str(item) for item in issues))
            else:
                st.success("No stored validation issues.")
            confidence = _json_value(invoice.get("confidence_json"), {})
            if confidence:
                st.markdown("**OCR confidence**")
                st.json(confidence)

        raw_result = _json_value(invoice.get("raw_json"), {})
        with st.expander("🔧 Full processing result", expanded=False):
            st.json(raw_result)
        with st.expander("📝 Extracted text", expanded=False):
            text_value = raw_result.get("clean_text") or raw_result.get("ocr_text") or "No text stored."
            st.code(str(text_value), language="text")
        with st.expander("🔎 Evidence", expanded=False):
            st.json(_json_value(invoice.get("evidence_json"), {}))

        if st.button("🗑️ Delete invoice", key=f"delete_invoice_{selected_id}"):
            if st.session_state.db.delete_invoice(int(selected_id)):
                st.success("Invoice deleted. Its deletion event remains in the audit log.")
                st.rerun()

    _render_review_history(st.session_state.db)


def _render_analytics_tab() -> None:
    st.header("📊 Analytics Dashboard")
    invoices = st.session_state.db.get_all_invoices(limit=10000)
    if not invoices:
        st.info("No saved invoice data available yet. Process some invoices to see analytics.")
        return

    df = pd.DataFrame(invoices)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total saved documents", len(df))
    valid_count = int((df.get("validation_status") == "valid").sum()) if "validation_status" in df else 0
    col2.metric("Valid invoices", valid_count)
    total_amount = pd.to_numeric(df.get("total"), errors="coerce").sum() if "total" in df else 0
    col3.metric("Total amount*", f"{total_amount:,.2f}" if total_amount else "N/A")
    average_amount = pd.to_numeric(df.get("total"), errors="coerce").mean() if "total" in df else 0
    col4.metric("Average amount*", f"{average_amount:,.2f}" if pd.notna(average_amount) and average_amount else "N/A")
    st.caption("*Totals combine currencies and should not be interpreted as a single-currency financial total.")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("📈 Documents by validation status")
        st.bar_chart(df["validation_status"].fillna("unknown").value_counts())
    with right:
        st.subheader("💰 Total by currency")
        if "currency" in df.columns and "total" in df.columns:
            currency_totals = df.assign(total_numeric=pd.to_numeric(df["total"], errors="coerce"))
            currency_totals = currency_totals.dropna(subset=["currency", "total_numeric"])
            if not currency_totals.empty:
                st.bar_chart(currency_totals.groupby("currency")["total_numeric"].sum())
            else:
                st.info("No numeric totals available.")

    st.subheader("🏢 Top vendors")
    if "vendor" in df.columns:
        vendors = df["vendor"].dropna().value_counts().head(10)
        if not vendors.empty:
            st.bar_chart(vendors)
        else:
            st.info("No vendor names available.")

    st.subheader("📅 Processing timeline")
    if "created_at" in df.columns:
        timeline = df.copy()
        timeline["created_at"] = pd.to_datetime(timeline["created_at"], errors="coerce")
        timeline = timeline.dropna(subset=["created_at"])
        if not timeline.empty:
            timeline["date"] = timeline["created_at"].dt.date
            st.line_chart(timeline.groupby("date").size())


def _get_openai_api_key() -> Optional[str]:
    """Streamlit Cloud uses secrets; local uses .env / environment."""
    try:
        if "OPENAI_API_KEY" in st.secrets:
            return str(st.secrets["OPENAI_API_KEY"])
    except Exception:
        pass
    return os.getenv("OPENAI_API_KEY")


def main() -> None:
    api_key = _get_openai_api_key()
    if not api_key:
        st.error(
            "⚠️ OPENAI_API_KEY not found.\n\n"
            "- **Streamlit Cloud:** App settings → Secrets → add:\n"
            "  `OPENAI_API_KEY = \"your-key\"`\n"
            "- **Local:** put it in a `.env` file or export it."
        )
        st.stop()

    # So InvoiceProcessingAgent (os.getenv) also sees the key
    os.environ["OPENAI_API_KEY"] = api_key

    _init_session_state()
    st.markdown('<h1 class="main-header">🤖 Agentic Invoice Processor</h1>', unsafe_allow_html=True)
    st.markdown("**AI-powered invoice extraction with parallel validation and human review**")
    st.markdown("---")
    _render_sidebar()
     # ---------------------------------------------------------
    # LangGraph Workflow Architecture
    # ---------------------------------------------------------
    with st.expander("🧠 View Invoice Processing Workflow"):
        try:
            if "workflow_graph_png" not in st.session_state:
                st.session_state.workflow_graph_png = (
                    st.session_state.agent.graph
                    .get_graph()
                    .draw_mermaid_png()
                )

            st.image(
                st.session_state.workflow_graph_png,
                caption="Invoice Processing Agent — LangGraph Architecture",
                use_container_width=True,
            )

        except Exception as exc:
            st.warning("PNG rendering is unavailable. Showing Mermaid diagram instead.")

            try:
                mermaid_code = (
                    st.session_state.agent.graph
                    .get_graph()
                    .draw_mermaid()
                )
                st.code(mermaid_code, language="text")
            except Exception as graph_exc:
                st.error(f"Could not generate workflow diagram: {graph_exc}")
    tab_upload, tab_invoices, tab_review, tab_analytics = st.tabs(
        ["📤 Upload & Process", "📋 View Invoices", "🧑‍⚖️ Human Review", "📊 Analytics"]
    )
    with tab_upload:
        _render_upload_tab()
    with tab_invoices:
        _render_invoices_tab()
    with tab_review:
        _render_review_tab()
    with tab_analytics:
        _render_analytics_tab()


if __name__ == "__main__":
    main()
