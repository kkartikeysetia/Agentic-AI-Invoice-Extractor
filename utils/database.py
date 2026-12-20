"""SQLite storage for the Invoice Agentic Processor.

This module preserves the original InvoiceDB public methods and original
invoices table data, while adding additive migrations for batch processing,
content-hash duplicate detection, human-review metadata, and audit events.

LangGraph checkpoint data is intentionally NOT stored here. The graph will
use LangGraph's SQLite checkpointer in a separate integration step.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Union


PathLike = Union[str, os.PathLike[str], Path]


class DuplicateInvoiceError(Exception):
    """Raised when an invoice with the same SHA-256 content hash exists."""

    def __init__(self, message: str, existing_invoice: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.existing_invoice = existing_invoice or {}


class InvoiceDB:
    """SQLite database for invoice records, batch jobs, reviews and audit history.

    The original constructor and methods remain supported:
        InvoiceDB(db_path="invoice.db")
        insert_invoice(file_name, data, raw_json, validation_status, errors)
        get_all_invoices(limit=100)
        get_invoice_by_id(invoice_id)
        delete_invoice(invoice_id)
        get_stats()

    New arguments to insert_invoice are optional, so existing callers do not
    need to change until the UI and LangGraph integration steps.
    """

    _INVOICE_COLUMNS: Dict[str, str] = {
        "file_hash": "TEXT",
        "original_file_name": "TEXT",
        "document_type": "TEXT",
        "page_count": "INTEGER",
        "confidence_json": "TEXT",
        "evidence_json": "TEXT",
        "thread_id": "TEXT",
        "review_status": "TEXT NOT NULL DEFAULT 'not_required'",
        "batch_id": "TEXT",
        "updated_at": "TEXT",
    }

    _REVIEW_STATUSES = {
        "pending", "approved", "rejected", "resumed", "completed", "failed", "cancelled"
    }
    _BATCH_ITEM_STATUSES = {
        "queued", "processing", "completed", "needs_review", "duplicate", "failed", "rejected"
    }

    def __init__(self, db_path: PathLike = "invoice.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            parent = Path(self.db_path).expanduser().resolve().parent
            parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Open a connection with consistent SQLite safety settings."""
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _json_dumps(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, default=str)

    @staticmethod
    def _json_loads(value: Optional[str], fallback: Any) -> Any:
        if value in (None, ""):
            return fallback
        try:
            return json.loads(value)
        except (TypeError, json.JSONDecodeError):
            return fallback

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def calculate_file_hash(source: Union[bytes, bytearray, PathLike]) -> str:
        """Return SHA-256 for bytes or a file path, reading files in chunks."""
        digest = hashlib.sha256()
        if isinstance(source, (bytes, bytearray)):
            digest.update(bytes(source))
            return digest.hexdigest()

        path = Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Cannot calculate file hash; file not found: {path}")
        with path.open("rb") as file_handle:
            for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _ensure_schema(self) -> None:
        """Create the legacy schema and apply additive, non-destructive migrations."""
        with self._connection() as conn:
            # Keep the original invoices columns and UNIQUE(file_name) constraint.
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS invoices (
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

            existing_columns = {
                row["name"] for row in conn.execute("PRAGMA table_info(invoices)").fetchall()
            }
            for column_name, column_definition in self._INVOICE_COLUMNS.items():
                if column_name not in existing_columns:
                    conn.execute(
                        f"ALTER TABLE invoices ADD COLUMN {column_name} {column_definition}"
                    )

            # Backfill the display filename and updated timestamp for old records.
            conn.execute(
                "UPDATE invoices SET original_file_name = file_name "
                "WHERE original_file_name IS NULL"
            )
            conn.execute(
                "UPDATE invoices SET updated_at = COALESCE(updated_at, created_at, CURRENT_TIMESTAMP)"
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS processing_batches (
                    batch_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'processing',
                    total_files INTEGER NOT NULL DEFAULT 0,
                    completed_files INTEGER NOT NULL DEFAULT 0,
                    failed_files INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS processing_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    file_hash TEXT,
                    status TEXT NOT NULL DEFAULT 'queued',
                    invoice_id INTEGER,
                    error TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(batch_id) REFERENCES processing_batches(batch_id) ON DELETE CASCADE,
                    FOREIGN KEY(invoice_id) REFERENCES invoices(id) ON DELETE SET NULL,
                    UNIQUE(batch_id, file_hash)
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS human_reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    invoice_id INTEGER,
                    thread_id TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL DEFAULT 'pending',
                    review_payload_json TEXT NOT NULL DEFAULT '{}',
                    reviewer_payload_json TEXT,
                    decision TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    resumed_at TEXT,
                    FOREIGN KEY(invoice_id) REFERENCES invoices(id) ON DELETE SET NULL
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS invoice_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    invoice_id INTEGER,
                    file_name TEXT,
                    event_type TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(invoice_id) REFERENCES invoices(id) ON DELETE SET NULL
                )
                """
            )

            # A partial unique index permits legacy rows with NULL hashes while
            # preventing two records from claiming the same non-empty file hash.
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_invoices_file_hash_unique "
                "ON invoices(file_hash) WHERE file_hash IS NOT NULL AND file_hash <> ''"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_invoices_vendor_number "
                "ON invoices(vendor, number)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_reviews_status "
                "ON human_reviews(status, created_at)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_batch_items_batch "
                "ON processing_items(batch_id, id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_invoice "
                "ON invoice_audit_log(invoice_id, created_at)"
            )

    # ------------------------------------------------------------------
    # Invoice records (legacy API preserved)
    # ------------------------------------------------------------------
    def insert_invoice(
        self,
        file_name: str,
        data: Dict[str, Any],
        raw_json: Dict[str, Any],
        validation_status: str = "valid",
        errors: Optional[List[str]] = None,
        *,
        file_hash: Optional[str] = None,
        original_file_name: Optional[str] = None,
        confidence: Optional[Dict[str, Any]] = None,
        evidence: Optional[Dict[str, Any]] = None,
        document_type: Optional[str] = None,
        page_count: Optional[int] = None,
        thread_id: Optional[str] = None,
        review_status: str = "not_required",
        batch_id: Optional[str] = None,
    ) -> int:
        """Insert/update an invoice without deleting an existing row.

        Legacy calls (without file_hash) retain the old same-file-name update
        behaviour, but UPDATE the row in place instead of SQLite REPLACE.
        Calls with file_hash reject identical file content. If a different
        document has the same filename, a hash suffix is used for the unique
        storage filename and original_file_name retains the uploaded name.
        """
        if not file_name or not str(file_name).strip():
            raise ValueError("file_name must be a non-empty string")
        data = data or {}
        raw_json = raw_json or {}
        errors = errors or []
        original_name = original_file_name or file_name
        now = self._utc_now()

        with self._connection() as conn:
            if file_hash:
                existing = conn.execute(
                    "SELECT * FROM invoices WHERE file_hash = ? LIMIT 1", (file_hash,)
                ).fetchone()
                if existing:
                    raise DuplicateInvoiceError(
                        "An invoice with identical file content has already been stored.",
                        dict(existing),
                    )

            storage_name = file_name
            name_conflict = conn.execute(
                "SELECT id FROM invoices WHERE file_name = ?", (storage_name,)
            ).fetchone()
            if name_conflict and file_hash:
                path = Path(file_name)
                suffix = path.suffix
                stem = path.stem
                storage_name = f"{stem}__{file_hash[:10]}{suffix}"
                counter = 1
                while conn.execute(
                    "SELECT 1 FROM invoices WHERE file_name = ?", (storage_name,)
                ).fetchone():
                    storage_name = f"{stem}__{file_hash[:10]}_{counter}{suffix}"
                    counter += 1

            values = (
                storage_name,
                data.get("vendor"),
                data.get("number"),
                data.get("date"),
                data.get("total"),
                data.get("currency"),
                self._json_dumps(raw_json),
                validation_status,
                self._json_dumps(errors),
                file_hash,
                original_name,
                document_type,
                page_count,
                self._json_dumps(confidence) if confidence is not None else None,
                self._json_dumps(evidence) if evidence is not None else None,
                thread_id,
                review_status,
                batch_id,
                now,
            )

            if name_conflict and not file_hash:
                # Backwards-compatible behaviour for the original app: update
                # the existing filename's row without deleting/recreating it.
                conn.execute(
                    """
                    UPDATE invoices SET
                        vendor=?, number=?, date=?, total=?, currency=?, raw_json=?,
                        validation_status=?, errors=?, original_file_name=?,
                        document_type=?, page_count=?, confidence_json=?, evidence_json=?,
                        thread_id=?, review_status=?, batch_id=?, updated_at=?
                    WHERE file_name=?
                    """,
                    (
                        data.get("vendor"), data.get("number"), data.get("date"),
                        data.get("total"), data.get("currency"), self._json_dumps(raw_json),
                        validation_status, self._json_dumps(errors), original_name,
                        document_type, page_count,
                        self._json_dumps(confidence) if confidence is not None else None,
                        self._json_dumps(evidence) if evidence is not None else None,
                        thread_id, review_status, batch_id, now, storage_name,
                    ),
                )
                row = conn.execute(
                    "SELECT id FROM invoices WHERE file_name=?", (storage_name,)
                ).fetchone()
                invoice_id = int(row["id"])
                event_type = "invoice_updated"
            else:
                try:
                    cursor = conn.execute(
                        """
                        INSERT INTO invoices (
                            file_name, vendor, number, date, total, currency, raw_json,
                            validation_status, errors, file_hash, original_file_name,
                            document_type, page_count, confidence_json, evidence_json,
                            thread_id, review_status, batch_id, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        values,
                    )
                    invoice_id = int(cursor.lastrowid)
                except sqlite3.IntegrityError as exc:
                    if file_hash:
                        existing = conn.execute(
                            "SELECT * FROM invoices WHERE file_hash=?", (file_hash,)
                        ).fetchone()
                        if existing:
                            raise DuplicateInvoiceError(
                                "An invoice with identical file content has already been stored.",
                                dict(existing),
                            ) from exc
                    raise
                event_type = "invoice_created"

            self._insert_audit_row(
                conn,
                invoice_id=invoice_id,
                file_name=original_name,
                event_type=event_type,
                details={
                    "validation_status": validation_status,
                    "review_status": review_status,
                    "file_hash": file_hash,
                    "batch_id": batch_id,
                },
            )
            return invoice_id

    def update_invoice(
        self,
        invoice_id: int,
        data: Dict[str, Any],
        *,
        validation_status: Optional[str] = None,
        errors: Optional[Sequence[str]] = None,
        raw_json: Optional[Dict[str, Any]] = None,
        confidence: Optional[Dict[str, Any]] = None,
        evidence: Optional[Dict[str, Any]] = None,
        review_status: Optional[str] = None,
    ) -> bool:
        """Update extracted/corrected values after review and revalidation."""
        current = self.get_invoice_by_id(invoice_id)
        if not current:
            return False

        with self._connection() as conn:
            conn.execute(
                """
                UPDATE invoices SET
                    vendor=?, number=?, date=?, total=?, currency=?,
                    validation_status=?, errors=?, raw_json=?, confidence_json=?,
                    evidence_json=?, review_status=?, updated_at=?
                WHERE id=?
                """,
                (
                    data.get("vendor"), data.get("number"), data.get("date"),
                    data.get("total"), data.get("currency"),
                    validation_status if validation_status is not None else current.get("validation_status"),
                    self._json_dumps(list(errors)) if errors is not None else current.get("errors", "[]"),
                    self._json_dumps(raw_json) if raw_json is not None else current.get("raw_json", "{}"),
                    self._json_dumps(confidence) if confidence is not None else current.get("confidence_json"),
                    self._json_dumps(evidence) if evidence is not None else current.get("evidence_json"),
                    review_status if review_status is not None else current.get("review_status", "not_required"),
                    self._utc_now(),
                    invoice_id,
                ),
            )
            self._insert_audit_row(
                conn, invoice_id, current.get("original_file_name") or current.get("file_name"),
                "invoice_corrected", {"review_status": review_status, "validation_status": validation_status}
            )
        return True

    def get_all_invoices(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get invoice records, newest first (original API preserved)."""
        if limit < 1:
            raise ValueError("limit must be >= 1")
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM invoices ORDER BY created_at DESC, id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]

    def get_invoice_by_id(self, invoice_id: int) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
            return dict(row) if row else None

    def get_invoice_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM invoices WHERE file_hash = ? LIMIT 1", (file_hash,)
            ).fetchone()
            return dict(row) if row else None

    def get_existing_file_hashes(self) -> set[str]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT file_hash FROM invoices WHERE file_hash IS NOT NULL AND file_hash <> ''"
            ).fetchall()
            return {str(row["file_hash"]) for row in rows}

    def find_business_duplicate(self, vendor: str, number: str) -> Optional[Dict[str, Any]]:
        """Find an existing invoice by normalized vendor + invoice number."""
        vendor_key = " ".join(str(vendor or "").casefold().split())
        number_key = " ".join(str(number or "").casefold().split())
        if not vendor_key or not number_key:
            return None
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM invoices WHERE vendor IS NOT NULL AND number IS NOT NULL"
            ).fetchall()
            for row in rows:
                existing_vendor = " ".join(str(row["vendor"] or "").casefold().split())
                existing_number = " ".join(str(row["number"] or "").casefold().split())
                if vendor_key == existing_vendor and number_key == existing_number:
                    return dict(row)
        return None

    def delete_invoice(self, invoice_id: int) -> bool:
        """Delete an invoice while retaining its audit history."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT file_name, original_file_name FROM invoices WHERE id=?", (invoice_id,)
            ).fetchone()
            if not row:
                return False
            self._insert_audit_row(
                conn, invoice_id, row["original_file_name"] or row["file_name"],
                "invoice_deleted", {"invoice_id": invoice_id}
            )
            cursor = conn.execute("DELETE FROM invoices WHERE id = ?", (invoice_id,))
            return cursor.rowcount > 0

    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics (original keys preserved)."""
        with self._connection() as conn:
            total = conn.execute("SELECT COUNT(*) FROM invoices").fetchone()[0]
            total_amount = conn.execute(
                "SELECT SUM(total) FROM invoices WHERE total IS NOT NULL"
            ).fetchone()[0] or 0
            valid_count = conn.execute(
                "SELECT COUNT(*) FROM invoices WHERE validation_status = 'valid'"
            ).fetchone()[0]
            pending_reviews = conn.execute(
                "SELECT COUNT(*) FROM human_reviews WHERE status='pending'"
            ).fetchone()[0]
        return {
            "total_invoices": total,
            "valid_invoices": valid_count,
            "total_amount": total_amount,
            "average_amount": total_amount / total if total > 0 else 0,
            "pending_reviews": pending_reviews,
        }

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------
    def create_batch(self, batch_id: Optional[str] = None) -> str:
        batch_id = batch_id or str(uuid.uuid4())
        now = self._utc_now()
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO processing_batches(batch_id, status, created_at, updated_at) "
                "VALUES (?, 'processing', ?, ?)", (batch_id, now, now)
            )
            self._insert_audit_row(
                conn, None, None, "batch_created", {"batch_id": batch_id}
            )
        return batch_id

    def add_batch_item(
        self,
        batch_id: str,
        file_name: str,
        file_hash: Optional[str] = None,
        status: str = "queued",
    ) -> int:
        if status not in self._BATCH_ITEM_STATUSES:
            raise ValueError(f"Unsupported batch item status: {status}")
        with self._connection() as conn:
            batch = conn.execute(
                "SELECT 1 FROM processing_batches WHERE batch_id=?", (batch_id,)
            ).fetchone()
            if not batch:
                raise ValueError(f"Unknown batch_id: {batch_id}")
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO processing_items(batch_id, file_name, file_hash, status, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (batch_id, file_name, file_hash, status, self._utc_now()),
                )
                item_id = int(cursor.lastrowid)
            except sqlite3.IntegrityError:
                if file_hash:
                    existing = conn.execute(
                        "SELECT id FROM processing_items WHERE batch_id=? AND file_hash=?",
                        (batch_id, file_hash),
                    ).fetchone()
                    if existing:
                        return int(existing["id"])
                raise
            conn.execute(
                "UPDATE processing_batches SET total_files=total_files+1, updated_at=? WHERE batch_id=?",
                (self._utc_now(), batch_id),
            )
            return item_id

    def update_batch_item(
        self,
        item_id: int,
        status: str,
        *,
        invoice_id: Optional[int] = None,
        error: Optional[str] = None,
    ) -> bool:
        if status not in self._BATCH_ITEM_STATUSES:
            raise ValueError(f"Unsupported batch item status: {status}")
        with self._connection() as conn:
            item = conn.execute(
                "SELECT batch_id, status FROM processing_items WHERE id=?", (item_id,)
            ).fetchone()
            if not item:
                return False
            conn.execute(
                """
                UPDATE processing_items SET status=?, invoice_id=COALESCE(?, invoice_id),
                    error=?, updated_at=? WHERE id=?
                """,
                (status, invoice_id, error, self._utc_now(), item_id),
            )
            self._refresh_batch_counts(conn, item["batch_id"])
            return True

    def get_batch_items(self, batch_id: str) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM processing_items WHERE batch_id=? ORDER BY id", (batch_id,)
            ).fetchall()
            return [dict(row) for row in rows]

    def get_batch(self, batch_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM processing_batches WHERE batch_id=?", (batch_id,)
            ).fetchone()
            return dict(row) if row else None

    def _refresh_batch_counts(self, conn: sqlite3.Connection, batch_id: str) -> None:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status IN ('completed','needs_review','duplicate','rejected') THEN 1 ELSE 0 END) AS completed,
                SUM(CASE WHEN status='failed' THEN 1 ELSE 0 END) AS failed,
                SUM(CASE WHEN status IN ('queued','processing') THEN 1 ELSE 0 END) AS active
            FROM processing_items WHERE batch_id=?
            """,
            (batch_id,),
        ).fetchone()
        status = "processing" if (row["active"] or 0) else "completed"
        conn.execute(
            """
            UPDATE processing_batches SET status=?, total_files=?, completed_files=?,
                failed_files=?, updated_at=? WHERE batch_id=?
            """,
            (status, row["total"] or 0, row["completed"] or 0, row["failed"] or 0,
             self._utc_now(), batch_id),
        )

    # ------------------------------------------------------------------
    # Human review metadata (actual LangGraph pause/resume is integrated later)
    # ------------------------------------------------------------------
    def create_review_request(
        self,
        invoice_id: Optional[int],
        thread_id: str,
        review_payload: Dict[str, Any],
    ) -> int:
        if not thread_id:
            raise ValueError("thread_id is required for a review request")
        now = self._utc_now()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO human_reviews(
                    invoice_id, thread_id, status, review_payload_json, created_at, updated_at
                ) VALUES (?, ?, 'pending', ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    invoice_id=excluded.invoice_id,
                    status='pending',
                    review_payload_json=excluded.review_payload_json,
                    updated_at=excluded.updated_at
                """,
                (invoice_id, thread_id, self._json_dumps(review_payload), now, now),
            )
            row = conn.execute(
                "SELECT id FROM human_reviews WHERE thread_id=?", (thread_id,)
            ).fetchone()
            if invoice_id is not None:
                conn.execute(
                    "UPDATE invoices SET review_status='pending', thread_id=?, updated_at=? WHERE id=?",
                    (thread_id, now, invoice_id),
                )
            self._insert_audit_row(
                conn, invoice_id, None, "human_review_requested",
                {"thread_id": thread_id, "review_payload": review_payload}
            )
            return int(row["id"])

    def get_pending_reviews(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT r.*, i.file_name, i.original_file_name, i.vendor, i.number,
                       i.date, i.total, i.currency, i.validation_status
                FROM human_reviews r
                LEFT JOIN invoices i ON i.id = r.invoice_id
                WHERE r.status='pending'
                ORDER BY r.created_at ASC LIMIT ?
                """,
                (limit,),
            ).fetchall()
            results = []
            for row in rows:
                item = dict(row)
                item["review_payload"] = self._json_loads(item.pop("review_payload_json", None), {})
                item["reviewer_payload"] = self._json_loads(item.pop("reviewer_payload_json", None), None)
                results.append(item)
            return results

    def get_review_by_thread_id(self, thread_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM human_reviews WHERE thread_id=?", (thread_id,)
            ).fetchone()
            if not row:
                return None
            item = dict(row)
            item["review_payload"] = self._json_loads(item.pop("review_payload_json", None), {})
            item["reviewer_payload"] = self._json_loads(item.pop("reviewer_payload_json", None), None)
            return item

    def get_review_history(self, limit: int = 200) -> List[Dict[str, Any]]:
        """Return every non-pending human-review decision, newest first."""
        if limit < 1:
            return []

        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    r.*,
                    i.file_name AS invoice_file_name,
                    i.original_file_name AS invoice_original_file_name,
                    i.vendor AS invoice_vendor,
                    i.number AS invoice_number,
                    i.date AS invoice_date,
                    i.total AS invoice_total,
                    i.currency AS invoice_currency,
                    i.validation_status AS invoice_validation_status
                FROM human_reviews r
                LEFT JOIN invoices i ON i.id = r.invoice_id
                WHERE LOWER(COALESCE(r.status, '')) <> 'pending'
                ORDER BY COALESCE(r.resumed_at, r.updated_at, r.created_at) DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        results: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["review_payload"] = self._json_loads(
                item.pop("review_payload_json", None), {}
            )
            item["reviewer_payload"] = self._json_loads(
                item.pop("reviewer_payload_json", None), None
            )

            payload = item.get("review_payload") or {}
            state = payload.get("state") or {} if isinstance(payload, dict) else {}
            if not isinstance(state, dict):
                state = {}
            extracted = state.get("extracted_data") or {}
            if not isinstance(extracted, dict):
                extracted = {}

            # Pending-review invoices may have invoice_id=None. Recover their
            # visible fields from the saved LangGraph state in review_payload.
            item["file_name"] = (
                item.pop("invoice_file_name", None)
                or state.get("file_name")
                or state.get("original_file_name")
                or "Unknown document"
            )
            item["original_file_name"] = (
                item.pop("invoice_original_file_name", None)
                or state.get("original_file_name")
                or item["file_name"]
            )
            for field, alias in (
                ("vendor", "invoice_vendor"),
                ("number", "invoice_number"),
                ("date", "invoice_date"),
                ("total", "invoice_total"),
                ("currency", "invoice_currency"),
                ("validation_status", "invoice_validation_status"),
            ):
                value = item.pop(alias, None)
                item[field] = value if value is not None else extracted.get(field)

            results.append(item)

        return results

    def update_review_request(
        self,
        thread_id: str,
        status: str,
        *,
        reviewer_payload: Optional[Dict[str, Any]] = None,
        decision: Optional[str] = None,
    ) -> bool:
        if status not in self._REVIEW_STATUSES:
            raise ValueError(f"Unsupported review status: {status}")
        now = self._utc_now()
        with self._connection() as conn:
            review = conn.execute(
                "SELECT id, invoice_id FROM human_reviews WHERE thread_id=?", (thread_id,)
            ).fetchone()
            if not review:
                return False
            conn.execute(
                """
                UPDATE human_reviews SET status=?,
                    reviewer_payload_json=COALESCE(?, reviewer_payload_json),
                    decision=COALESCE(?, decision), updated_at=?,
                    resumed_at=CASE WHEN ? IN ('resumed','completed') THEN ? ELSE resumed_at END
                WHERE thread_id=?
                """,
                (
                    status,
                    self._json_dumps(reviewer_payload) if reviewer_payload is not None else None,
                    decision, now, status, now, thread_id,
                ),
            )
            if review["invoice_id"] is not None:
                conn.execute(
                    "UPDATE invoices SET review_status=?, updated_at=? WHERE id=?",
                    (status, now, review["invoice_id"]),
                )
            self._insert_audit_row(
                conn, review["invoice_id"], None, "human_review_updated",
                {"thread_id": thread_id, "status": status, "decision": decision}
            )
            return True

    # ------------------------------------------------------------------
    # Audit history
    # ------------------------------------------------------------------
    @staticmethod
    def _insert_audit_row(
        conn: sqlite3.Connection,
        invoice_id: Optional[int],
        file_name: Optional[str],
        event_type: str,
        details: Mapping[str, Any],
    ) -> None:
        conn.execute(
            """
            INSERT INTO invoice_audit_log(invoice_id, file_name, event_type, details_json)
            VALUES (?, ?, ?, ?)
            """,
            (invoice_id, file_name, event_type, json.dumps(details, ensure_ascii=False, default=str)),
        )

    def add_audit_event(
        self,
        event_type: str,
        details: Dict[str, Any],
        *,
        invoice_id: Optional[int] = None,
        file_name: Optional[str] = None,
    ) -> int:
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO invoice_audit_log(invoice_id, file_name, event_type, details_json)
                VALUES (?, ?, ?, ?)
                """,
                (invoice_id, file_name, event_type, self._json_dumps(details)),
            )
            return int(cursor.lastrowid)

    def get_audit_events(
        self, invoice_id: Optional[int] = None, limit: int = 200
    ) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            if invoice_id is None:
                rows = conn.execute(
                    "SELECT * FROM invoice_audit_log ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM invoice_audit_log WHERE invoice_id=? ORDER BY id DESC LIMIT ?",
                    (invoice_id, limit),
                ).fetchall()
            results = []
            for row in rows:
                item = dict(row)
                item["details"] = self._json_loads(item.pop("details_json", None), {})
                results.append(item)
            return results
