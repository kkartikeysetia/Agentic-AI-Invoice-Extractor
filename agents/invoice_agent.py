"""LangGraph-based agentic invoice processing system.

Backward-compatible with the original API:
    agent = InvoiceProcessingAgent(model_name="gpt-4o-mini")
    result = agent.process(file_name, ocr_text)

Optional advanced inputs enable detailed OCR evidence, hash/business duplicate
checks, and database-backed human-review requests without requiring the legacy
Streamlit caller to change immediately.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from utils.database import InvoiceDB
from utils.validators import (
    aggregate_validation_results,
    detect_duplicate,
    parse_amount,
    validate_amounts,
    validate_currency,
    validate_document_text,
    validate_field_evidence,
    validate_invoice_date,
    validate_invoice_number,
    validate_vendor,
)


class InvoiceState(TypedDict, total=False):
    """Data carried through the LangGraph workflow."""
    file_name: str
    ocr_text: str
    ocr_document: Optional[dict]
    clean_text: str
    extracted_data: dict

    # Legacy output fields
    validation_status: str
    errors: list[str]
    step: str

    # Validation and evidence
    document_check: dict
    vendor_check: dict
    invoice_number_check: dict
    date_check: dict
    currency_check: dict
    amounts_check: dict
    evidence_check: dict
    duplicate_check: dict
    suspicious_total_check: dict
    validation_result: dict
    warnings: list[str]
    confidence: dict
    evidence: dict
    overall_status: str
    requires_human_review: bool
    is_duplicate: bool

    # Workflow routing / review state
    processing_route: str
    thread_id: str
    review_payload: dict
    review_persisted: bool
    resume_mode: bool
    pipeline_errors: list[str]

    # Optional caller-supplied context
    file_hash: Optional[str]
    existing_invoices: list[dict]
    existing_file_hashes: list[str]
    document_type: Optional[str]
    page_count: Optional[int]
    batch_id: Optional[str]


class InvoiceProcessingAgent:
    """Invoice processing workflow using LLM extraction + parallel validators.

    The agent does not insert normal invoices into SQLite. This preserves the
    original app's responsibility for saving the returned result. It uses the
    project default InvoiceDB() unless a database instance is supplied, allowing
    existing invoice rows to support duplicate checks and pending review records.
    """

    _CORRECTABLE_FIELDS = {
        "vendor", "number", "date", "total", "currency", "line_items",
        "subtotal", "tax", "shipping", "discount", "rounding_adjustment",
    }

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        temperature: float = 0.1,
        db: Any = None,
    ) -> None:
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url="https://api.euron.one/api/v1/euri",
        )
        # Use the project default database unless the caller supplies its own.
        # This matches the legacy app, which also opens InvoiceDB() at invoice.db.
        self.db = db if db is not None else InvoiceDB()
        self.graph = self._build_graph()

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------
    def _build_graph(self):
        workflow = StateGraph(InvoiceState)

        workflow.add_node("entry", self._entry_node)
        workflow.add_node("revalidation_start", self._revalidation_start_node)
        workflow.add_node("clean_ocr", self._clean_ocr_node)
        workflow.add_node("extract_data", self._extract_data_node)

        # Independent deterministic checks run in parallel after extraction.
        workflow.add_node("validate_document", self._validate_document_node)
        workflow.add_node("validate_vendor", self._validate_vendor_node)
        workflow.add_node("validate_invoice_number", self._validate_invoice_number_node)
        workflow.add_node("validate_invoice_date", self._validate_invoice_date_node)
        workflow.add_node("validate_currency", self._validate_currency_node)
        workflow.add_node("validate_amounts", self._validate_amounts_node)
        workflow.add_node("validate_evidence", self._validate_evidence_node)
        workflow.add_node("detect_duplicate", self._detect_duplicate_node)
        workflow.add_node("validate_suspicious_total", self._validate_suspicious_total_node)
        workflow.add_node("aggregate_validation", self._aggregate_validation_node)

        workflow.add_node("finalize_valid", self._finalize_valid_node)
        workflow.add_node("request_human_review", self._request_human_review_node)
        workflow.add_node("finalize_invalid", self._finalize_invalid_node)
        workflow.add_node("finalize_duplicate", self._finalize_duplicate_node)
        workflow.add_node("format_output", self._format_output_node)

        workflow.set_entry_point("entry")
        workflow.add_conditional_edges(
            "entry",
            self._entry_router,
            {"process": "clean_ocr", "revalidate": "revalidation_start"},
        )
        workflow.add_edge("clean_ocr", "extract_data")

        # Fan out: LangGraph executes these independent nodes in the same step.
        validation_nodes = [
            "validate_document",
            "validate_vendor",
            "validate_invoice_number",
            "validate_invoice_date",
            "validate_currency",
            "validate_amounts",
            "validate_evidence",
            "detect_duplicate",
            "validate_suspicious_total",
        ]
        for validation_node in validation_nodes:
            workflow.add_edge("extract_data", validation_node)
            workflow.add_edge("revalidation_start", validation_node)
        workflow.add_edge(validation_nodes, "aggregate_validation")

        workflow.add_conditional_edges(
            "aggregate_validation",
            self._validation_router,
            {
                "valid": "finalize_valid",
                "review": "request_human_review",
                "invalid": "finalize_invalid",
                "duplicate": "finalize_duplicate",
            },
        )
        workflow.add_edge("finalize_valid", "format_output")
        workflow.add_edge("request_human_review", "format_output")
        workflow.add_edge("finalize_invalid", "format_output")
        workflow.add_edge("finalize_duplicate", "format_output")
        workflow.add_edge("format_output", END)

        return workflow.compile()

    @staticmethod
    def _entry_node(state: InvoiceState) -> dict:
        return {"step": "revalidating" if state.get("resume_mode") else "started"}

    @staticmethod
    def _entry_router(state: InvoiceState) -> str:
        return "revalidate" if state.get("resume_mode") else "process"

    @staticmethod
    def _revalidation_start_node(state: InvoiceState) -> dict:
        return {"step": "revalidating"}

    @staticmethod
    def _validation_router(state: InvoiceState) -> str:
        status = (state.get("validation_result") or {}).get("overall_status", "review")
        return status if status in {"valid", "review", "invalid", "duplicate"} else "review"

    # ------------------------------------------------------------------
    # LLM nodes: original cleaning and extraction behaviour retained
    # ------------------------------------------------------------------
    @staticmethod
    def _message_text(content: Any) -> str:
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, Mapping) and item.get("text"):
                    parts.append(str(item["text"]))
                elif isinstance(item, str):
                    parts.append(item)
            return "\n".join(parts).strip()
        return str(content or "").strip()

    def _clean_ocr_node(self, state: InvoiceState) -> dict:
        """Clean OCR text; on model/API failure, continue with original text."""
        source_text = state.get("ocr_text", "") or ""
        try:
            messages = [
                SystemMessage(
                    content=(
                        "You clean noisy OCR text from invoices. Fix likely OCR character "
                        "errors, preserve every factual value, date, number and amount, "
                        "retain line-item/table structure, and do not invent missing data. "
                        "Return only the cleaned text."
                    )
                ),
                HumanMessage(content=f"Clean this OCR text:\n\n{source_text}"),
            ]
            response = self.llm.invoke(messages)
            clean_text = self._message_text(response.content) or source_text
            return {"clean_text": clean_text, "step": "cleaned"}
        except Exception as exc:
            errors = list(state.get("pipeline_errors", []))
            errors.append(f"Clean error: {exc}")
            return {
                "clean_text": source_text,
                "pipeline_errors": errors,
                "step": "clean_failed",
            }

    @staticmethod
    def _parse_json_object(content: str) -> dict:
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*```$", "", text)
        try:
            value = json.loads(text)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass

        start = text.find("{")
        end = text.rfind("}") + 1
        if start < 0 or end <= start:
            raise ValueError("No valid JSON object found in the extraction response.")
        value = json.loads(text[start:end])
        if not isinstance(value, dict):
            raise ValueError("The extraction response must be a JSON object.")
        return value

    def _extract_data_node(self, state: InvoiceState) -> dict:
        """Extract the legacy fields plus optional amount-breakdown fields."""
        try:
            messages = [
                SystemMessage(
                    content=(
                        "You extract structured data from invoice text. Return only valid JSON. "
                        "Required keys: vendor, number, date, total, currency, line_items. "
                        "Also return subtotal, tax, shipping, discount and rounding_adjustment "
                        "when explicitly present; otherwise use null. Use null for information "
                        "that is not present. Do not calculate or guess values. Dates should be "
                        "YYYY-MM-DD when the source makes the date unambiguous. Currency should "
                        "be a three-letter code only when it is clear from the invoice. "
                        "Each line_items entry should contain description, quantity, unit_price "
                        "and amount; use null for unavailable values."
                    )
                ),
                HumanMessage(
                    content=f"Extract invoice data from this text:\n\n{state.get('clean_text', '')}"
                ),
            ]
            response = self.llm.invoke(messages)
            data = self._parse_json_object(self._message_text(response.content))

            # Keep the original output schema stable for existing app.py callers.
            for key in ("vendor", "number", "date", "total", "currency"):
                data.setdefault(key, None)
            line_items = data.get("line_items")
            if not isinstance(line_items, list):
                data["line_items"] = []

            return {"extracted_data": data, "step": "extracted"}
        except Exception as exc:
            errors = list(state.get("pipeline_errors", []))
            errors.append(f"Extract error: {exc}")
            return {
                "extracted_data": {},
                "pipeline_errors": errors,
                "step": "extract_failed",
            }

    # ------------------------------------------------------------------
    # Deterministic validation nodes (no LLM calls)
    # ------------------------------------------------------------------
    @staticmethod
    def _safe_check(key: str, function, *args, **kwargs) -> dict:
        try:
            return {key: function(*args, **kwargs)}
        except Exception as exc:
            return {
                key: {
                    "name": key,
                    "status": "warning",
                    "message": f"This validation check could not complete: {exc}",
                    "details": {"exception_type": type(exc).__name__},
                }
            }

    def _validate_document_node(self, state: InvoiceState) -> dict:
        return self._safe_check(
            "document_check",
            validate_document_text,
            ocr_document=state.get("ocr_document"),
            ocr_text=state.get("ocr_text", ""),
        )

    def _validate_vendor_node(self, state: InvoiceState) -> dict:
        return self._safe_check("vendor_check", validate_vendor, state.get("extracted_data", {}))

    def _validate_invoice_number_node(self, state: InvoiceState) -> dict:
        return self._safe_check(
            "invoice_number_check", validate_invoice_number, state.get("extracted_data", {})
        )

    def _validate_invoice_date_node(self, state: InvoiceState) -> dict:
        return self._safe_check("date_check", validate_invoice_date, state.get("extracted_data", {}))

    def _validate_currency_node(self, state: InvoiceState) -> dict:
        return self._safe_check("currency_check", validate_currency, state.get("extracted_data", {}))

    def _validate_amounts_node(self, state: InvoiceState) -> dict:
        return self._safe_check("amounts_check", validate_amounts, state.get("extracted_data", {}))

    def _validate_evidence_node(self, state: InvoiceState) -> dict:
        return self._safe_check(
            "evidence_check",
            validate_field_evidence,
            state.get("extracted_data", {}),
            state.get("ocr_document"),
        )

    def _detect_duplicate_node(self, state: InvoiceState) -> dict:
        return self._safe_check(
            "duplicate_check",
            detect_duplicate,
            state.get("extracted_data", {}),
            state.get("existing_invoices", []),
            file_hash=state.get("file_hash"),
            existing_file_hashes=set(state.get("existing_file_hashes", [])),
        )

    def _validate_suspicious_total_node(self, state: InvoiceState) -> dict:
        """Flag non-positive totals for review without assuming they are invalid."""
        try:
            total = parse_amount((state.get("extracted_data") or {}).get("total"))
            if total is None:
                check = {
                    "name": "suspicious_total",
                    "status": "not_run",
                    "message": "No parseable total is available for anomaly review.",
                    "details": {},
                }
            elif total <= 0:
                check = {
                    "name": "suspicious_total",
                    "status": "warning",
                    "message": "The invoice total is zero or negative; verify whether this is a credit note or adjustment.",
                    "details": {"total": str(total)},
                }
            else:
                check = {
                    "name": "suspicious_total",
                    "status": "pass",
                    "message": "The invoice total is positive.",
                    "details": {"total": str(total)},
                }
            return {"suspicious_total_check": check}
        except Exception as exc:
            return {
                "suspicious_total_check": {
                    "name": "suspicious_total",
                    "status": "warning",
                    "message": f"Total anomaly check could not complete: {exc}",
                    "details": {},
                }
            }

    def _aggregate_validation_node(self, state: InvoiceState) -> dict:
        checks = [
            state.get("document_check", {}),
            state.get("vendor_check", {}),
            state.get("invoice_number_check", {}),
            state.get("date_check", {}),
            state.get("currency_check", {}),
            state.get("amounts_check", {}),
            state.get("evidence_check", {}),
            state.get("duplicate_check", {}),
            state.get("suspicious_total_check", {}),
        ]
        result = aggregate_validation_results(checks)

        evidence_details = (state.get("evidence_check") or {}).get("details", {})
        field_evidence = evidence_details.get("fields", {})
        field_confidence = {
            field: details["ocr_confidence"]
            for field, details in field_evidence.items()
            if isinstance(details, Mapping)
            and isinstance(details.get("ocr_confidence"), (int, float))
        }

        pipeline_errors = list(state.get("pipeline_errors", []))
        combined_errors = list(dict.fromkeys(
            pipeline_errors + result.get("errors", []) + result.get("warnings", [])
        ))
        return {
            "validation_result": result,
            "validation_status": result["validation_status"],
            "overall_status": result["overall_status"],
            "requires_human_review": result["requires_human_review"],
            "is_duplicate": result["is_duplicate"],
            "errors": combined_errors,
            "warnings": result.get("warnings", []),
            "evidence": field_evidence,
            "confidence": field_confidence,
            "step": "validated",
        }

    # ------------------------------------------------------------------
    # Conditional workflow outcomes
    # ------------------------------------------------------------------
    @staticmethod
    def _finalize_valid_node(state: InvoiceState) -> dict:
        return {"processing_route": "ready_to_persist", "step": "ready_to_persist"}

    def _build_review_payload(self, state: InvoiceState) -> dict:
        """Create a JSON-friendly snapshot sufficient to resume validation."""
        snapshot_keys = (
            "file_name", "ocr_text", "ocr_document", "clean_text", "extracted_data",
            "validation_status", "errors", "warnings", "pipeline_errors", "validation_result",
            "evidence", "confidence", "file_hash", "existing_invoices",
            "existing_file_hashes", "document_type", "page_count", "batch_id", "thread_id",
        )
        snapshot = {key: state.get(key) for key in snapshot_keys}
        return {
            "state": snapshot,
            "suggested_action": "Verify the flagged fields, make corrections if needed, then approve or reject.",
            "validation_result": state.get("validation_result", {}),
        }

    def _request_human_review_node(self, state: InvoiceState) -> dict:
        return {
            "processing_route": "needs_review",
            "review_payload": self._build_review_payload(state),
            "thread_id": state.get("thread_id") or str(uuid.uuid4()),
            "step": "awaiting_human_review",
        }

    @staticmethod
    def _finalize_invalid_node(state: InvoiceState) -> dict:
        return {
            "processing_route": "rejected",
            "validation_status": "invalid",
            "step": "rejected",
        }

    @staticmethod
    def _finalize_duplicate_node(state: InvoiceState) -> dict:
        return {
            "processing_route": "duplicate",
            "validation_status": "warning",
            "step": "duplicate_detected",
        }

    @staticmethod
    def _format_output_node(state: InvoiceState) -> dict:
        """Keep legacy fields and expose the new workflow metadata."""
        return {"step": "completed"}

    # ------------------------------------------------------------------
    # Public processing API
    # ------------------------------------------------------------------
    def process(
        self,
        file_name: str,
        ocr_text: str,
        *,
        ocr_document: Optional[Mapping[str, Any]] = None,
        file_hash: Optional[str] = None,
        file_bytes: Optional[bytes] = None,
        existing_invoices: Optional[Sequence[Mapping[str, Any]]] = None,
        existing_file_hashes: Optional[set[str]] = None,
        db: Any = None,
        document_type: Optional[str] = None,
        page_count: Optional[int] = None,
        batch_id: Optional[str] = None,
    ) -> dict:
        """Process one document. The original two positional args still work.

        Pass OCRReader.read_text_detailed(...) as ``ocr_document`` to enable
        field evidence and token-confidence checks. Pass ``db`` (or configure
        ``db=`` in the constructor) to enable database-backed duplicate checks
        and persistence of pending review requests.
        """
        if not isinstance(file_name, str) or not file_name.strip():
            raise ValueError("file_name must be a non-empty string")
        if ocr_text is None:
            ocr_text = ""
        if not isinstance(ocr_text, str):
            raise TypeError("ocr_text must be a string")

        active_db = db or self.db
        if file_hash is None and file_bytes is not None:
            file_hash = hashlib.sha256(file_bytes).hexdigest()
        if existing_invoices is None:
            existing_invoices = (
                active_db.get_all_invoices(limit=10000) if active_db is not None else []
            )
        if existing_file_hashes is None:
            existing_file_hashes = (
                active_db.get_existing_file_hashes() if active_db is not None else set()
            )

        pages = (ocr_document or {}).get("pages", []) if isinstance(ocr_document, Mapping) else []
        if page_count is None and isinstance(pages, list) and pages:
            page_count = len(pages)
        if document_type is None:
            extension = os.path.splitext(file_name)[1].lower()
            document_type = extension.lstrip(".") or None

        initial_state: InvoiceState = {
            "file_name": file_name,
            "ocr_text": ocr_text,
            "ocr_document": dict(ocr_document) if isinstance(ocr_document, Mapping) else None,
            "clean_text": "",
            "extracted_data": {},
            "validation_status": "pending",
            "errors": [],
            "warnings": [],
            "pipeline_errors": [],
            "step": "started",
            "thread_id": str(uuid.uuid4()),
            "resume_mode": False,
            "file_hash": file_hash,
            "existing_invoices": [dict(row) for row in existing_invoices or []],
            "existing_file_hashes": sorted(existing_file_hashes or set()),
            "document_type": document_type,
            "page_count": page_count,
            "batch_id": batch_id,
        }

        result = self.graph.invoke(initial_state)

        # The original UI still saves invoices after process() returns. Only
        # review metadata is written here, and only when a DB was supplied.
        if result.get("processing_route") == "needs_review" and active_db is not None:
            active_db.create_review_request(
                invoice_id=None,
                thread_id=result["thread_id"],
                review_payload=result.get("review_payload", {}),
            )
            result["review_persisted"] = True
        else:
            result["review_persisted"] = False

        # Do not return the full database lookup context to the UI.
        result.pop("existing_invoices", None)
        result.pop("existing_file_hashes", None)
        result.pop("resume_mode", None)
        return result

    def resume_after_review(
        self,
        thread_id: str,
        corrections: Optional[Mapping[str, Any]] = None,
        decision: str = "approve",
        *,
        db: Any = None,
    ) -> dict:
        """Resume a saved review by applying corrections and rerunning validators.

        ``decision`` must be ``approve`` or ``reject``. Corrections may contain
        only the extracted invoice fields; unknown keys are rejected to avoid
        silently changing unrelated workflow state.
        """
        active_db = db or self.db
        if active_db is None:
            raise ValueError("A database instance is required to resume a saved review.")
        if not thread_id:
            raise ValueError("thread_id is required")

        normalized_decision = str(decision).strip().lower()
        if normalized_decision in {"approved", "accept"}:
            normalized_decision = "approve"
        if normalized_decision in {"rejected", "decline"}:
            normalized_decision = "reject"
        if normalized_decision not in {"approve", "reject"}:
            raise ValueError("decision must be 'approve' or 'reject'")

        review = active_db.get_review_by_thread_id(thread_id)
        if not review:
            raise KeyError(f"No saved review was found for thread_id: {thread_id}")
        review_payload = review.get("review_payload") or {}
        saved_state = review_payload.get("state")
        if not isinstance(saved_state, Mapping):
            raise ValueError("The saved review does not contain a resumable workflow state.")

        reviewer_payload = {
            "decision": normalized_decision,
            "corrections": dict(corrections or {}),
        }
        if normalized_decision == "reject":
            active_db.update_review_request(
                thread_id,
                "rejected",
                reviewer_payload=reviewer_payload,
                decision="rejected_by_reviewer",
            )
            return {
                "file_name": saved_state.get("file_name"),
                "thread_id": thread_id,
                "processing_route": "rejected_by_reviewer",
                "validation_status": "invalid",
                "overall_status": "invalid",
                "step": "completed",
                "errors": list(saved_state.get("errors") or []),
                "review_persisted": True,
            }

        corrected_data = dict(saved_state.get("extracted_data") or {})
        supplied_corrections = dict(corrections or {})
        if "extracted_data" in supplied_corrections:
            nested = supplied_corrections.pop("extracted_data")
            if not isinstance(nested, Mapping):
                raise TypeError("corrections['extracted_data'] must be a mapping")
            supplied_corrections.update(dict(nested))
        unknown_fields = set(supplied_corrections) - self._CORRECTABLE_FIELDS
        if unknown_fields:
            raise ValueError(f"Unsupported correction fields: {sorted(unknown_fields)}")
        corrected_data.update(supplied_corrections)

        state: InvoiceState = dict(saved_state)  # type: ignore[assignment]
        state["extracted_data"] = corrected_data
        state["thread_id"] = thread_id
        state["resume_mode"] = True
        state["step"] = "review_resumed"

        # Refresh duplicate context in case another invoice was saved meanwhile.
        state["existing_invoices"] = active_db.get_all_invoices(limit=10000)
        state["existing_file_hashes"] = sorted(active_db.get_existing_file_hashes())

        active_db.update_review_request(
            thread_id,
            "resumed",
            reviewer_payload=reviewer_payload,
            decision="approved_for_revalidation",
        )
        result = self.graph.invoke(state)

        invoice_id = review.get("invoice_id")
        # The legacy Streamlit app saves the invoice after process() returns and
        # does not yet pass invoice_id into the review request. Link that saved
        # row by its original filename when resuming the review.
        if invoice_id is None:
            saved_file_name = saved_state.get("file_name")
            if saved_file_name:
                for candidate in active_db.get_all_invoices(limit=10000):
                    if saved_file_name in {
                        candidate.get("file_name"), candidate.get("original_file_name")
                    }:
                        invoice_id = candidate.get("id")
                        break
                if invoice_id is not None:
                    active_db.create_review_request(
                        invoice_id=invoice_id,
                        thread_id=thread_id,
                        review_payload=review_payload,
                    )

        if result.get("processing_route") == "needs_review":
            active_db.create_review_request(
                invoice_id=invoice_id,
                thread_id=thread_id,
                review_payload=result.get("review_payload", {}),
            )
            result["review_persisted"] = True
        else:
            final_status = "completed" if result.get("processing_route") == "ready_to_persist" else "rejected"
            final_decision = "approved" if final_status == "completed" else result.get("processing_route")
            active_db.update_review_request(
                thread_id,
                final_status,
                reviewer_payload=reviewer_payload,
                decision=final_decision,
            )
            result["review_persisted"] = True

            if invoice_id is not None:
                active_db.update_invoice(
                    invoice_id,
                    result.get("extracted_data", {}),
                    validation_status=result.get("validation_status"),
                    errors=result.get("errors", []),
                    raw_json=result,
                    confidence=result.get("confidence", {}),
                    evidence=result.get("evidence", {}),
                    review_status=final_status,
                )

        result.pop("existing_invoices", None)
        result.pop("existing_file_hashes", None)
        result.pop("resume_mode", None)
        return result
