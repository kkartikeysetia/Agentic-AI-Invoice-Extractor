from decimal import Decimal

from utils.validators import (
    detect_duplicate,
    parse_amount,
    validate_amounts,
    validate_currency,
    validate_field_evidence,
    validate_invoice_date,
)


def test_parse_amount_common_formats():
    assert parse_amount("1,234.56") == Decimal("1234.56")
    assert parse_amount("1.234,56") == Decimal("1234.56")
    assert parse_amount("(123.45)") == Decimal("-123.45")
    assert parse_amount("not an amount") is None


def test_amount_reconciliation_detects_mismatch():
    result = validate_amounts({"subtotal": 100, "tax": 18, "total": 125, "line_items": []})
    assert result["status"] == "warning"
    assert any("reconcile" in item for item in result["details"]["issues"])


def test_amount_reconciliation_accepts_matching_values():
    result = validate_amounts({"subtotal": 100, "tax": 18, "total": 118, "line_items": []})
    assert result["status"] == "pass"


def test_date_and_currency_validation():
    assert validate_invoice_date({"date": "2025-09-10"})["status"] == "pass"
    assert validate_invoice_date({"date": "not-a-date"})["status"] == "warning"
    assert validate_currency({"currency": "INR"})["status"] == "pass"
    assert validate_currency({"currency": "$"})["status"] == "warning"


def test_ocr_evidence_and_confidence_are_source_based():
    invoice = {
        "vendor": "Bright Future Co.",
        "number": "INV-1001",
        "date": "2025-09-10",
        "total": 553.88,
        "currency": "EUR",
    }
    ocr = {
        "pages": [{
            "page_number": 1,
            "text": "Vendor: Bright Future Co.\nInvoice Number: INV-1001\nInvoice Date: 2025-09-10\nTotal: 553.88 EUR",
            "detections": [
                {"text": "Vendor: Bright Future Co.", "confidence": 0.91},
                {"text": "Invoice Number: INV-1001", "confidence": 0.93},
                {"text": "Invoice Date: 2025-09-10", "confidence": 0.90},
                {"text": "Total: 553.88 EUR", "confidence": 0.95},
            ],
        }]
    }
    result = validate_field_evidence(invoice, ocr)
    assert result["status"] == "pass"
    assert result["details"]["fields"]["total"]["ocr_confidence"] == 0.95


def test_duplicate_detection_uses_vendor_and_invoice_number():
    invoice = {"vendor": "Bright Future Co.", "number": "INV-1001"}
    existing = [{"id": 7, "file_name": "old.png", "vendor": "Bright Future Co.", "number": "INV-1001"}]
    result = detect_duplicate(invoice, existing)
    assert result["status"] == "duplicate"
    assert result["details"]["existing_id"] == 7
