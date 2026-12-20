"""Deterministic invoice validation helpers for Invoice Agentic Processor.

These functions contain no LLM calls. They are independent so that the
LangGraph workflow can execute them in parallel and aggregate their results.
The supported base schema matches the current project: vendor, number, date,
total, currency, and line_items. subtotal/tax are optional future fields.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Optional, Sequence

KNOWN_CURRENCY_CODES = {
    "AED", "AFN", "ALL", "AMD", "ANG", "AOA", "ARS", "AUD", "AWG",
    "AZN", "BAM", "BBD", "BDT", "BGN", "BHD", "BIF", "BMD", "BND",
    "BOB", "BOV", "BRL", "BSD", "BTN", "BWP", "BYN", "BZD", "CAD",
    "CDF", "CHE", "CHF", "CHW", "CLF", "CLP", "CNY", "COP", "COU",
    "CRC", "CUC", "CUP", "CVE", "CZK", "DJF", "DKK", "DOP", "DZD",
    "EGP", "ERN", "ETB", "EUR", "FJD", "FKP", "GBP", "GEL", "GHS",
    "GIP", "GMD", "GNF", "GTQ", "GYD", "HKD", "HNL", "HTG", "HUF",
    "IDR", "ILS", "INR", "IQD", "IRR", "ISK", "JMD", "JOD", "JPY",
    "KES", "KGS", "KHR", "KMF", "KPW", "KRW", "KWD", "KYD", "KZT",
    "LAK", "LBP", "LKR", "LRD", "LSL", "LYD", "MAD", "MDL", "MGA",
    "MKD", "MMK", "MNT", "MOP", "MRU", "MUR", "MVR", "MWK", "MXN",
    "MXV", "MYR", "MZN", "NAD", "NGN", "NIO", "NOK", "NPR", "NZD",
    "OMR", "PAB", "PEN", "PGK", "PHP", "PKR", "PLN", "PYG", "QAR",
    "RON", "RSD", "RUB", "RWF", "SAR", "SBD", "SCR", "SDG", "SEK",
    "SGD", "SHP", "SLE", "SLL", "SOS", "SRD", "SSP", "STN", "SVC",
    "SYP", "SZL", "THB", "TJS", "TMT", "TND", "TOP", "TRY", "TTD",
    "TWD", "TZS", "UAH", "UGX", "USD", "USN", "UYI", "UYU", "UYW",
    "UZS", "VED", "VES", "VND", "VUV", "WST", "XAF", "XAG", "XAU",
    "XBA", "XBB", "XBC", "XBD", "XCD", "XDR", "XOF", "XPD", "XPF",
    "XPT", "XSU", "XTS", "XUA", "XXX", "YER", "ZAR", "ZMW", "ZWL",
}

CURRENCY_SYMBOLS = {"₹": "INR", "€": "EUR", "£": "GBP", "$": None, "¥": None}
FIELD_TO_DATA_KEY = {
    "vendor": "vendor",
    "invoice_number": "number",
    "invoice_date": "date",
    "total": "total",
    "currency": "currency",
}


def _check(name: str, status: str, message: str, **details: Any) -> dict[str, Any]:
    return {"name": name, "status": status, "message": message, "details": details}


def normalize_text(value: Any) -> str:
    """Lowercase and remove punctuation/spacing for conservative matching."""
    if value is None:
        return ""
    normalized = unicodedata.normalize("NFKD", str(value)).casefold()
    return "".join(ch for ch in normalized if ch.isalnum())


def parse_amount(value: Any) -> Optional[Decimal]:
    """Parse common decimal/grouping formats without binary-float arithmetic."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value if value.is_finite() else None
    if isinstance(value, (int, float)):
        try:
            amount = Decimal(str(value))
            return amount if amount.is_finite() else None
        except InvalidOperation:
            return None

    raw = str(value).strip()
    if not raw:
        return None
    negative = raw.startswith("(") and raw.endswith(")")
    raw = raw.strip("()")
    raw = re.sub(r"[A-Za-z\s₹€£$¥]", "", raw).replace("'", "")
    if not raw or not re.search(r"\d", raw):
        return None

    if "," in raw and "." in raw:
        decimal_sep = "," if raw.rfind(",") > raw.rfind(".") else "."
        group_sep = "." if decimal_sep == "," else ","
        raw = raw.replace(group_sep, "").replace(decimal_sep, ".")
    elif "," in raw:
        parts = raw.split(",")
        if len(parts) == 2 and len(parts[-1]) != 3:
            raw = ".".join(parts)
        else:
            raw = "".join(parts)
    elif raw.count(".") > 1:
        parts = raw.split(".")
        raw = "".join(parts[:-1]) + "." + parts[-1]

    try:
        amount = Decimal(raw)
        if negative:
            amount = -amount
        return amount if amount.is_finite() else None
    except InvalidOperation:
        return None


def _parse_date(value: Any) -> Optional[date]:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        pass
    for fmt in (
        "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%m-%d-%Y",
        "%d.%m.%Y", "%Y/%m/%d", "%d %b %Y", "%d %B %Y",
        "%b %d, %Y", "%B %d, %Y",
    ):
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    return None


def validate_document_text(
    ocr_document: Optional[Mapping[str, Any]] = None,
    ocr_text: Optional[str] = None,
) -> dict[str, Any]:
    """Check OCR readability only; invoice classification is a separate step."""
    text = ocr_text
    if text is None and ocr_document:
        text = ocr_document.get("full_text", "")
    text = str(text or "").strip()
    if not text:
        return _check("document_text", "error", "No readable text was extracted.")
    compact_length = len(re.sub(r"\s+", "", text))
    if compact_length < 8:
        return _check(
            "document_text", "warning",
            "Very little text was extracted; human review may be needed.",
            character_count=len(text),
        )
    return _check("document_text", "pass", "OCR returned readable text.", character_count=len(text))


def validate_vendor(data: Mapping[str, Any]) -> dict[str, Any]:
    vendor = str(data.get("vendor") or "").strip()
    if not vendor:
        return _check("vendor", "warning", "Vendor name is missing.")
    if normalize_text(vendor) in {"unknown", "none", "null", "na", "vendor"}:
        return _check("vendor", "warning", "Vendor name looks like a placeholder.", value=vendor)
    if len(vendor) < 2:
        return _check("vendor", "warning", "Vendor name is unusually short.", value=vendor)
    return _check("vendor", "pass", "Vendor name is present.", value=vendor)


def validate_invoice_number(data: Mapping[str, Any]) -> dict[str, Any]:
    number = str(data.get("number") or "").strip()
    if not number:
        return _check("invoice_number", "warning", "Invoice number is missing.")
    if normalize_text(number) in {"unknown", "none", "null", "na", "invoice", "invoicenumber"}:
        return _check("invoice_number", "warning", "Invoice number looks like a placeholder.", value=number)
    if len(number) > 100:
        return _check("invoice_number", "warning", "Invoice number is unusually long.", value=number)
    return _check("invoice_number", "pass", "Invoice number is present.", value=number)


def validate_invoice_date(data: Mapping[str, Any]) -> dict[str, Any]:
    raw_date = data.get("date")
    if raw_date is None or not str(raw_date).strip():
        return _check("invoice_date", "warning", "Invoice date is missing.")
    parsed = _parse_date(raw_date)
    if parsed is None:
        return _check("invoice_date", "warning", "Invoice date could not be parsed safely.", value=str(raw_date))
    return _check("invoice_date", "pass", "Invoice date is parseable.", value=str(raw_date), iso_date=parsed.isoformat())


def validate_currency(data: Mapping[str, Any]) -> dict[str, Any]:
    raw_currency = str(data.get("currency") or "").strip()
    if not raw_currency:
        return _check("currency", "warning", "Currency is missing.")
    if raw_currency in CURRENCY_SYMBOLS:
        suggested = CURRENCY_SYMBOLS[raw_currency]
        message = "Currency symbol is ambiguous; verify the currency code." if suggested is None else "Use a three-letter currency code rather than a symbol."
        return _check("currency", "warning", message, value=raw_currency, suggested_code=suggested)
    code = raw_currency.upper()
    if not re.fullmatch(r"[A-Z]{3}", code):
        return _check("currency", "warning", "Currency must be a three-letter ISO-style code.", value=raw_currency)
    if code not in KNOWN_CURRENCY_CODES:
        return _check("currency", "warning", "Currency code is not in the local reference set; verify it.", value=code)
    return _check("currency", "pass", "Currency code is recognised.", value=code)


def validate_amounts(
    data: Mapping[str, Any], tolerance: Decimal = Decimal("0.02")
) -> dict[str, Any]:
    """Check amount parsing and arithmetic only when components are available.

    The current extractor supplies ``total`` and ``line_items``. The optional
    subtotal/tax reconciliation is activated only after those fields are added
    to the extraction schema. Line-item sums are not compared to total because
    tax, freight and discounts may be represented separately.
    """
    total_raw = data.get("total")
    total = parse_amount(total_raw)
    issues: list[str] = []
    details: dict[str, Any] = {"tolerance": str(tolerance)}
    if total_raw is None or str(total_raw).strip() == "":
        issues.append("Total amount is missing.")
    elif total is None:
        issues.append("Total amount is not a parseable numeric value.")
    else:
        details["total"] = str(total)

    subtotal_raw, tax_raw = data.get("subtotal"), data.get("tax")
    if subtotal_raw not in (None, "") and tax_raw not in (None, "") and total is not None:
        subtotal, tax = parse_amount(subtotal_raw), parse_amount(tax_raw)
        if subtotal is None or tax is None:
            issues.append("Subtotal or tax is not a parseable numeric value.")
        else:
            expected = subtotal + tax
            difference = abs(total - expected)
            details.update({
                "subtotal": str(subtotal), "tax": str(tax),
                "subtotal_plus_tax": str(expected),
                "absolute_difference": str(difference),
            })
            has_adjustments = any(
                data.get(key) not in (None, "")
                for key in ("shipping", "discount", "rounding_adjustment")
            )
            if difference > tolerance and not has_adjustments:
                issues.append(
                    f"Total does not reconcile with subtotal plus tax (difference {difference})."
                )

    line_items = data.get("line_items") or []
    if not isinstance(line_items, list):
        issues.append("Line items must be a list.")
    else:
        malformed_items = []
        for index, item in enumerate(line_items):
            if not isinstance(item, Mapping):
                malformed_items.append(index)
                continue
            amount_value = item.get("amount")
            if amount_value not in (None, "") and parse_amount(amount_value) is None:
                malformed_items.append(index)
        if malformed_items:
            issues.append(f"Line-item amounts are not numeric at indexes: {malformed_items}.")

    if issues:
        return _check("amounts", "warning", "Amount validation needs review.", issues=issues, **details)
    return _check("amounts", "pass", "Available amount fields passed deterministic checks.", **details)


def validate_field_evidence(
    data: Mapping[str, Any],
    ocr_document: Optional[Mapping[str, Any]],
    low_ocr_confidence_threshold: float = 0.60,
) -> dict[str, Any]:
    """Match extracted invoice fields against OCR text and retain source evidence.

    ``ocr_confidence`` is populated only when one or more OCR detections can
    be matched to the field. No score is fabricated if a match has no token
    confidence or no match exists.
    """
    if not ocr_document:
        return _check("field_evidence", "not_run", "Detailed OCR evidence was not provided.")

    pages = ocr_document.get("pages") or []
    field_evidence: dict[str, Any] = {}
    warnings: list[str] = []

    for evidence_key, data_key in FIELD_TO_DATA_KEY.items():
        value = data.get(data_key)
        if value is None or not str(value).strip():
            continue
        target = normalize_text(value)
        if not target:
            continue

        matched_pages: list[int] = []
        snippets: list[str] = []
        matched_scores: list[float] = []
        matched_detection_texts: list[str] = []
        page_text_match = False

        for page in pages:
            page_number = page.get("page_number")
            detections = page.get("detections") or []
            normalized_page = normalize_text(page.get("text", ""))
            if target in normalized_page:
                page_text_match = True
                if page_number is not None and page_number not in matched_pages:
                    matched_pages.append(page_number)

            for detection in detections:
                detection_text = str(detection.get("text") or "")
                if target in normalize_text(detection_text):
                    if page_number is not None and page_number not in matched_pages:
                        matched_pages.append(page_number)
                    snippets.append(detection_text)
                    matched_detection_texts.append(detection_text)
                    score = detection.get("confidence")
                    if isinstance(score, (int, float)):
                        matched_scores.append(float(score))

        matched = page_text_match or bool(matched_detection_texts)
        ocr_confidence = (
            sum(matched_scores) / len(matched_scores) if matched_scores else None
        )
        field_evidence[evidence_key] = {
            "value": value,
            "matched": matched,
            "match_method": "detection_text" if matched_detection_texts else (
                "page_text" if page_text_match else None
            ),
            "page_numbers": matched_pages,
            "snippets": snippets[:5],
            "ocr_confidence": ocr_confidence,
            "confidence_basis": "mean confidence of matching EasyOCR detections" if matched_scores else None,
        }

        if not matched:
            warnings.append(f"{FIELD_TO_DATA_KEY[evidence_key]} value was not found in OCR text.")
        elif ocr_confidence is not None and ocr_confidence < low_ocr_confidence_threshold:
            warnings.append(f"{FIELD_TO_DATA_KEY[evidence_key]} has low matched OCR confidence ({ocr_confidence:.3f}).")

    if warnings:
        return _check(
            "field_evidence", "warning", "One or more extracted fields need evidence review.",
            fields=field_evidence, warnings=warnings,
        )
    return _check("field_evidence", "pass", "Available extracted fields have matching OCR evidence.", fields=field_evidence)


def detect_duplicate(
    data: Mapping[str, Any],
    existing_invoices: Optional[Sequence[Mapping[str, Any]]] = None,
    file_hash: Optional[str] = None,
    existing_file_hashes: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Detect exact file duplicates or matching vendor + invoice number.

    Filename alone is not considered a duplicate because different documents
    can legitimately share a filename. Existing DB rows may use the current
    columns (vendor, number, file_name); file hashes are optional until the DB
    migration adds them.
    """
    if file_hash and existing_file_hashes and file_hash in existing_file_hashes:
        return _check("duplicate", "duplicate", "An identical file has already been processed.", match_type="file_hash")

    vendor = normalize_text(data.get("vendor"))
    number = normalize_text(data.get("number"))
    if not vendor or not number:
        return _check("duplicate", "not_run", "Vendor and invoice number are required for business-level duplicate matching.")

    for existing in existing_invoices or []:
        existing_vendor = normalize_text(existing.get("vendor"))
        existing_number = normalize_text(existing.get("number"))
        if vendor == existing_vendor and number == existing_number:
            return _check(
                "duplicate", "duplicate",
                "An invoice with the same vendor and invoice number already exists.",
                existing_id=existing.get("id"),
                existing_file_name=existing.get("file_name"),
                vendor=data.get("vendor"),
                invoice_number=data.get("number"),
            )

    return _check("duplicate", "pass", "No matching duplicate was found.")


def aggregate_validation_results(checks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Combine independent checks into a workflow-friendly status."""
    check_list = [dict(check) for check in checks]
    statuses = [check.get("status") for check in check_list]
    duplicate = "duplicate" in statuses
    hard_error = "error" in statuses
    needs_review = any(status in {"warning", "duplicate"} for status in statuses)

    if duplicate:
        overall_status = "duplicate"
        db_validation_status = "warning"
    elif hard_error:
        overall_status = "invalid"
        db_validation_status = "invalid"
    elif needs_review:
        overall_status = "review"
        db_validation_status = "warning"
    else:
        overall_status = "valid"
        db_validation_status = "valid"

    errors = [c["message"] for c in check_list if c.get("status") == "error"]
    warnings = [c["message"] for c in check_list if c.get("status") in {"warning", "duplicate"}]
    return {
        "overall_status": overall_status,
        "validation_status": db_validation_status,
        "is_valid": overall_status == "valid",
        "is_invalid": hard_error,
        "is_duplicate": duplicate,
        "requires_human_review": needs_review,
        "checks": check_list,
        "errors": errors,
        "warnings": warnings,
    }


def run_validation_suite(
    data: Mapping[str, Any],
    ocr_document: Optional[Mapping[str, Any]] = None,
    ocr_text: Optional[str] = None,
    existing_invoices: Optional[Sequence[Mapping[str, Any]]] = None,
    file_hash: Optional[str] = None,
    existing_file_hashes: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Run all deterministic checks and return one aggregated result.

    The graph can instead call the individual functions as parallel nodes;
    this helper is convenient for local tests and non-graph callers.
    """
    checks = [
        validate_document_text(ocr_document=ocr_document, ocr_text=ocr_text),
        validate_vendor(data),
        validate_invoice_number(data),
        validate_invoice_date(data),
        validate_currency(data),
        validate_amounts(data),
        validate_field_evidence(data, ocr_document),
        detect_duplicate(data, existing_invoices, file_hash, existing_file_hashes),
    ]
    return aggregate_validation_results(checks)
