import json
import sqlite3

import pytest

from utils.database import DuplicateInvoiceError, InvoiceDB


def make_legacy_database(path):
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE invoices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name TEXT NOT NULL,
            vendor TEXT,
            number TEXT,
            date TEXT,
            total REAL,
            currency TEXT,
            raw_json TEXT,
            validation_status TEXT,
            errors TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(file_name)
        )
        """
    )
    for index in range(1, 4):
        conn.execute(
            "INSERT INTO invoices(file_name, vendor, number, total, currency, raw_json, validation_status, errors) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (f"invoice_{index}.png", f"Vendor {index}", f"INV-{index}", 100.0 + index,
             "INR", "{}", "valid", "[]"),
        )
    conn.commit()
    conn.close()


def test_migration_preserves_legacy_invoice_rows_and_adds_columns(tmp_path):
    db_path = tmp_path / "invoice.db"
    make_legacy_database(db_path)

    db = InvoiceDB(db_path)
    invoices = db.get_all_invoices()

    assert len(invoices) == 3
    assert {row["file_name"] for row in invoices} == {
        "invoice_1.png", "invoice_2.png", "invoice_3.png"
    }
    assert all("file_hash" in row and "review_status" in row for row in invoices)
    assert all(row["review_status"] == "not_required" for row in invoices)


def test_legacy_insert_signature_still_works_and_updates_in_place(tmp_path):
    db = InvoiceDB(tmp_path / "invoice.db")
    first_id = db.insert_invoice(
        "sample.png", {"vendor": "A", "number": "1", "total": 10}, {}, "valid", []
    )
    second_id = db.insert_invoice(
        "sample.png", {"vendor": "B", "number": "2", "total": 20}, {}, "warning", ["review"]
    )

    assert first_id == second_id
    row = db.get_invoice_by_id(first_id)
    assert row["vendor"] == "B"
    assert row["validation_status"] == "warning"


def test_file_hash_duplicate_is_rejected_without_overwriting(tmp_path):
    db = InvoiceDB(tmp_path / "invoice.db")
    file_hash = db.calculate_file_hash(b"invoice bytes")
    invoice_id = db.insert_invoice(
        "invoice.png", {"vendor": "A", "number": "1"}, {},
        file_hash=file_hash, original_file_name="invoice.png"
    )

    with pytest.raises(DuplicateInvoiceError):
        db.insert_invoice(
            "another-name.png", {"vendor": "A", "number": "1"}, {},
            file_hash=file_hash
        )

    assert db.get_invoice_by_id(invoice_id) is not None
    assert len(db.get_all_invoices()) == 1


def test_same_filename_different_hash_creates_separate_storage_record(tmp_path):
    db = InvoiceDB(tmp_path / "invoice.db")
    first_id = db.insert_invoice("invoice.png", {"vendor": "A"}, {}, file_hash="a" * 64)
    second_id = db.insert_invoice("invoice.png", {"vendor": "B"}, {}, file_hash="b" * 64)

    assert first_id != second_id
    rows = db.get_all_invoices()
    assert len(rows) == 2
    assert {row["original_file_name"] for row in rows} == {"invoice.png"}
    assert len({row["file_name"] for row in rows}) == 2


def test_batch_items_update_status_and_counts(tmp_path):
    db = InvoiceDB(tmp_path / "invoice.db")
    batch_id = db.create_batch()
    item1 = db.add_batch_item(batch_id, "one.png", "1" * 64)
    item2 = db.add_batch_item(batch_id, "two.png", "2" * 64)

    assert db.update_batch_item(item1, "completed")
    assert db.update_batch_item(item2, "failed", error="OCR failed")

    batch = db.get_batch(batch_id)
    assert batch["total_files"] == 2
    assert batch["completed_files"] == 1
    assert batch["failed_files"] == 1
    assert batch["status"] == "completed"
    assert len(db.get_batch_items(batch_id)) == 2


def test_review_request_and_audit_persist(tmp_path):
    db = InvoiceDB(tmp_path / "invoice.db")
    invoice_id = db.insert_invoice(
        "pending.png", {"vendor": "A", "number": "INV-1"}, {}, "warning", ["missing evidence"]
    )
    db.create_review_request(invoice_id, "thread-001", {"fields": {"total": 100}})

    pending = db.get_pending_reviews()
    assert len(pending) == 1
    assert pending[0]["thread_id"] == "thread-001"
    assert pending[0]["review_payload"] == {"fields": {"total": 100}}
    assert db.get_invoice_by_id(invoice_id)["review_status"] == "pending"

    assert db.update_review_request(
        "thread-001", "approved", reviewer_payload={"total": 100}, decision="approve"
    )
    review = db.get_review_by_thread_id("thread-001")
    assert review["status"] == "approved"
    assert review["reviewer_payload"] == {"total": 100}
    assert any(event["event_type"] == "human_review_updated" for event in db.get_audit_events(invoice_id))


def test_corrected_invoice_update_keeps_record_and_stores_review_status(tmp_path):
    db = InvoiceDB(tmp_path / "invoice.db")
    invoice_id = db.insert_invoice("edit.png", {"vendor": "A", "total": 10}, {}, "warning")

    updated = db.update_invoice(
        invoice_id,
        {"vendor": "A", "number": "INV-2", "date": "2026-01-01", "total": 12, "currency": "INR"},
        validation_status="valid",
        errors=[],
        review_status="completed",
    )

    assert updated is True
    row = db.get_invoice_by_id(invoice_id)
    assert row["total"] == 12
    assert row["review_status"] == "completed"


def test_delete_keeps_audit_history(tmp_path):
    db = InvoiceDB(tmp_path / "invoice.db")
    invoice_id = db.insert_invoice("delete.png", {"vendor": "A"}, {})
    assert db.delete_invoice(invoice_id) is True
    assert db.get_invoice_by_id(invoice_id) is None
    assert any(event["event_type"] == "invoice_deleted" for event in db.get_audit_events())
