from __future__ import annotations

import ast
import importlib
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path.cwd()
DB_PATH = ROOT / "utils" / "database.py"

if not DB_PATH.is_file():
    raise SystemExit(
        "ERROR: Run this script from E:\\invoiceagenticprocessor (the project root). "
        f"Could not find: {DB_PATH}"
    )

source = DB_PATH.read_text(encoding="utf-8-sig")

METHOD = '''    def get_review_history(self, limit: int = 200) -> List[Dict[str, Any]]:
        """Return completed human-review decisions, including rejected documents."""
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
                FROM human_reviews AS r
                LEFT JOIN invoices AS i ON i.id = r.invoice_id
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

            # Reviews without an invoice row (especially rejected invoices) keep
            # their original fields in the serialized LangGraph review payload.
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

'''

if "def get_review_history(" not in source:
    anchor = "    def update_review_request("
    if source.count(anchor) != 1:
        raise SystemExit(
            "ERROR: Could not uniquely locate InvoiceDB.update_review_request(). "
            "No file was changed."
        )

    # Ensure the target anchor is inside InvoiceDB, not another class.
    class_pos = source.find("class InvoiceDB")
    if class_pos < 0 or source.find(anchor) < class_pos:
        raise SystemExit("ERROR: InvoiceDB class/anchor not found. No file was changed.")

    backup = DB_PATH.with_name(
        DB_PATH.name + f".before_review_history_repair_{datetime.now():%Y%m%d_%H%M%S}.bak"
    )
    shutil.copy2(DB_PATH, backup)
    source = source.replace(anchor, METHOD + anchor, 1)
    DB_PATH.write_text(source, encoding="utf-8")
    print(f"Added InvoiceDB.get_review_history(). Backup: {backup.name}")
else:
    print("InvoiceDB.get_review_history() already exists in the source file.")

# Syntax-check the edited module and verify that a fresh Python import exposes it.
ast.parse(DB_PATH.read_text(encoding="utf-8"))
importlib.invalidate_caches()
import utils.database as database_module
importlib.reload(database_module)

if not hasattr(database_module.InvoiceDB, "get_review_history"):
    raise SystemExit(
        "ERROR: The source was updated, but the imported InvoiceDB class still "
        "does not expose get_review_history(). Check for a duplicate InvoiceDB class."
    )

print("SUCCESS: InvoiceDB.get_review_history() is available.")
print("NEXT: Stop the old Streamlit process with Ctrl+C, then start a fresh process:")
print("python -m streamlit run app.py")
