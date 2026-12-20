from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil
import sys

ROOT = Path.cwd()
DB_PATH = ROOT / "utils" / "database.py"
APP_PATH = ROOT / "app.py"
REQ_PATH = ROOT / "requirements.txt"

if not all(p.is_file() for p in (DB_PATH, APP_PATH, REQ_PATH)):
    print("ERROR: Run this script from the invoiceagenticprocessor project root.")
    print(f"Expected: {DB_PATH}, {APP_PATH}, and {REQ_PATH}")
    sys.exit(1)

# The added history method reads final review decisions from human_reviews,
# including documents that were never inserted into the invoices table.
DB_METHOD = '''    def get_review_history(self, limit: int = 200) -> List[Dict[str, Any]]:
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

'''

# This UI renders the audit trail of completed decisions without putting rejected
# documents into the approved invoices table.
APP_HELPER = '''def _render_review_history(db: InvoiceDB) -> None:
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


'''

CLOUD_REQUIREMENTS = '''# Core application versions aligned to the locally tested environment.
streamlit==1.58.0
langgraph==1.2.7
langchain==1.3.11
langchain-core==1.4.8
langchain-openai==1.3.3

# OCR and document handling. Cloud runs CPU-only; no CUDA packages are needed.
easyocr==1.7.2
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.16.0+cpu
torchvision==0.29.2+cpu
PyMuPDF==1.28.2

# Supporting libraries
pillow>=10.0.0,<14
pandas>=2.0.0,<4
openai>=1.109.1,<3
numpy>=1.24.0,<3
python-dotenv==1.2.2
'''

# Read every file before changing anything. Validate every required insertion
# point first so a mismatch does not leave a half-patched project.
db_text = DB_PATH.read_text(encoding="utf-8-sig")
app_text = APP_PATH.read_text(encoding="utf-8-sig")

if "def get_review_history(" not in db_text:
    db_anchor = "    def update_review_request("
    if db_text.count(db_anchor) != 1:
        raise SystemExit("ERROR: Could not uniquely locate update_review_request() in utils/database.py. No files changed.")
else:
    db_anchor = None

if "def _render_review_history(" not in app_text:
    review_anchor = "def _render_review_tab() -> None:"
    invoices_anchor = "\n\ndef _render_invoices_tab() -> None:"
    early_return = '''    if not pending_reviews:
        st.success("There are no pending invoices to review.")
        return
'''
    invoices_early_return = '''    if not invoices:
        st.info("No saved invoices yet. Valid and rejected documents appear here; pending-review documents are shown in the Human Review tab.")
        return
'''
    analytics_anchor = "\n\ndef _render_analytics_tab() -> None:"
    if (
        app_text.count(review_anchor) != 1
        or app_text.count(invoices_anchor) != 1
        or app_text.count(early_return) != 1
        or app_text.count(invoices_early_return) != 1
        or app_text.count(analytics_anchor) != 1
    ):
        raise SystemExit("ERROR: Could not uniquely locate the Human Review / View Invoices insertion points in app.py. No files changed.")
else:
    review_anchor = None
    invoices_anchor = None
    early_return = None
    invoices_early_return = None
    analytics_anchor = None

# Replace requirements exactly; this avoids installing the massive CUDA wheels
# on a CPU-only hosted Streamlit instance.

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backups = []
for path in (DB_PATH, APP_PATH, REQ_PATH):
    backup = path.with_name(path.name + f".before_cloud_review_fix_{stamp}.bak")
    shutil.copy2(path, backup)
    backups.append(backup)

if db_anchor:
    db_text = db_text.replace(db_anchor, DB_METHOD + db_anchor, 1)

if review_anchor:
    app_text = app_text.replace(review_anchor, APP_HELPER + review_anchor, 1)
    app_text = app_text.replace(
        early_return,
        '''    if not pending_reviews:
        st.success("There are no pending invoices to review.")
        _render_review_history(db)
        return
''',
        1,
    )
    app_text = app_text.replace(
        invoices_anchor,
        "\n    _render_review_history(db)\n" + invoices_anchor,
        1,
    )
    app_text = app_text.replace(
        invoices_early_return,
        invoices_early_return.replace("        return\n", "        _render_review_history(st.session_state.db)\n        return\n"),
        1,
    )
    app_text = app_text.replace(
        analytics_anchor,
        "\n    _render_review_history(st.session_state.db)\n" + analytics_anchor,
        1,
    )

DB_PATH.write_text(db_text, encoding="utf-8")
APP_PATH.write_text(app_text, encoding="utf-8")
REQ_PATH.write_text(CLOUD_REQUIREMENTS, encoding="utf-8")

print("PATCH APPLIED")
print("- Added InvoiceDB.get_review_history() for every non-pending review decision.")
print("- Added Review History table and expandable decision details to the Human Review and View Invoices tabs.")
print("- Updated requirements.txt to use CPU-only PyTorch and align core versions.")
print("\nBackups created:")
for path in backups:
    print(f"- {path}")
print("\nNext checks:")
print("1. python -m py_compile app.py utils\\database.py")
print("2. python -m pytest -p no:cacheprovider -q")
print("3. Commit and push app.py, utils/database.py, and requirements.txt to GitHub.")
