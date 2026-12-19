"""OCR utilities for image and multi-page PDF invoice documents.

The legacy ``read_text`` and ``read_text_detailed`` methods are preserved.
New workflows should use ``read_document_detailed`` to retain page-level
OCR evidence and EasyOCR confidence scores.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Optional

import easyocr
import fitz  # PyMuPDF
import numpy as np
from PIL import Image

warnings.filterwarnings("ignore")


class DocumentProcessingError(ValueError):
    """Raised when an uploaded document cannot be read or processed."""


class OCRReader:
    """EasyOCR wrapper supporting common images and multi-page PDFs.

    Args:
        languages: EasyOCR language codes. Defaults to English.
        gpu: Whether EasyOCR should use a GPU.
        pdf_dpi: Rendering resolution used for PDF pages.
        max_pdf_pages: Maximum number of pages accepted per PDF. Set to None
            to disable the limit. Files over the limit are rejected, never
            silently truncated.
    """

    SUPPORTED_IMAGE_EXTENSIONS = {
        ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"
    }
    SUPPORTED_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | {".pdf"}

    def __init__(
        self,
        languages: Optional[list[str]] = None,
        gpu: bool = False,
        pdf_dpi: int = 200,
        max_pdf_pages: Optional[int] = 100,
    ) -> None:
        if pdf_dpi < 72:
            raise ValueError("pdf_dpi must be at least 72.")
        if max_pdf_pages is not None and max_pdf_pages < 1:
            raise ValueError("max_pdf_pages must be a positive integer or None.")

        self.reader = None
        self.languages = languages or ["en"]
        self.gpu = gpu
        self.pdf_dpi = pdf_dpi
        self.max_pdf_pages = max_pdf_pages
        self._initialized = False

    def _ensure_initialized(self) -> None:
        """Initialize EasyOCR only when OCR is first requested."""
        if not self._initialized:
            try:
                self.reader = easyocr.Reader(self.languages, gpu=self.gpu)
                self._initialized = True
            except Exception as exc:
                raise RuntimeError(f"Unable to initialize EasyOCR: {exc}") from exc

    @staticmethod
    def _validate_path(file_path: str | Path) -> Path:
        path = Path(file_path).expanduser()
        if not path.exists():
            raise DocumentProcessingError(f"Document does not exist: {path}")
        if not path.is_file():
            raise DocumentProcessingError(f"Document path is not a file: {path}")
        if path.suffix.lower() not in OCRReader.SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(OCRReader.SUPPORTED_EXTENSIONS))
            raise DocumentProcessingError(
                f"Unsupported file extension '{path.suffix}'. Supported: {supported}"
            )
        return path

    @staticmethod
    def _normalise_detections(results: list[Any]) -> list[dict[str, Any]]:
        """Convert EasyOCR's [bbox, text, confidence] rows to JSON-friendly data."""
        detections: list[dict[str, Any]] = []
        for result in results:
            if not isinstance(result, (list, tuple)) or len(result) < 3:
                continue

            bbox, text, confidence = result[0], result[1], result[2]
            try:
                confidence_value = float(confidence)
            except (TypeError, ValueError):
                confidence_value = None

            try:
                bbox_value = np.asarray(bbox).tolist()
            except Exception:
                bbox_value = bbox

            detections.append(
                {
                    "text": str(text),
                    "confidence": confidence_value,
                    "bbox": bbox_value,
                }
            )
        return detections

    def _ocr_image(self, image_path: Path) -> list[dict[str, Any]]:
        """OCR one image and return token-level evidence."""
        self._ensure_initialized()
        try:
            # Verify the image before passing its path to EasyOCR. This catches
            # truncated or corrupt files with a clearer error message.
            with Image.open(image_path) as image:
                image.verify()
            results = self.reader.readtext(str(image_path), detail=1, paragraph=False)
            return self._normalise_detections(results)
        except Exception as exc:
            raise DocumentProcessingError(
                f"OCR failed for image '{image_path.name}': {exc}"
            ) from exc

    def _ocr_pdf_page(self, page: fitz.Page, page_number: int) -> list[dict[str, Any]]:
        """Render one PDF page and OCR its RGB pixel data."""
        self._ensure_initialized()
        try:
            pixmap = page.get_pixmap(dpi=self.pdf_dpi, colorspace=fitz.csRGB, alpha=False)
            image_array = np.frombuffer(pixmap.samples, dtype=np.uint8)
            image_array = image_array.reshape(pixmap.height, pixmap.width, pixmap.n)
            image_array = np.ascontiguousarray(image_array)
            results = self.reader.readtext(image_array, detail=1, paragraph=False)
            return self._normalise_detections(results)
        except Exception as exc:
            raise DocumentProcessingError(
                f"OCR failed on PDF page {page_number}: {exc}"
            ) from exc

    @staticmethod
    def _build_page_result(
        page_number: int, detections: list[dict[str, Any]]
    ) -> dict[str, Any]:
        text = "\n".join(item["text"] for item in detections if item["text"])
        scores = [
            item["confidence"]
            for item in detections
            if isinstance(item.get("confidence"), (int, float))
        ]
        return {
            "page_number": page_number,
            "text": text,
            "detections": detections,
            # This is an OCR-token mean, not a field-level extraction score.
            "mean_ocr_confidence": (sum(scores) / len(scores)) if scores else None,
        }

    def read_document_detailed(self, file_path: str | Path) -> dict[str, Any]:
        """Read an image or every page of a PDF, preserving OCR evidence.

        Returns a JSON-serializable dictionary with file metadata, page-level
        text, each OCR token's bounding box/confidence, and combined text.
        """
        path = self._validate_path(file_path)
        suffix = path.suffix.lower()
        pages: list[dict[str, Any]] = []

        if suffix == ".pdf":
            try:
                with fitz.open(path) as document:
                    if document.needs_pass:
                        raise DocumentProcessingError(
                            f"PDF is password-protected: {path.name}"
                        )
                    page_count = document.page_count
                    if page_count == 0:
                        raise DocumentProcessingError(f"PDF has no pages: {path.name}")
                    if (
                        self.max_pdf_pages is not None
                        and page_count > self.max_pdf_pages
                    ):
                        raise DocumentProcessingError(
                            f"PDF contains {page_count} pages; configured limit is "
                            f"{self.max_pdf_pages}. No pages were skipped."
                        )

                    for index in range(page_count):
                        page_number = index + 1
                        detections = self._ocr_pdf_page(document.load_page(index), page_number)
                        pages.append(self._build_page_result(page_number, detections))
            except DocumentProcessingError:
                raise
            except Exception as exc:
                raise DocumentProcessingError(
                    f"Unable to open or render PDF '{path.name}': {exc}"
                ) from exc
            full_text = "\n\n".join(
                f"[Page {page['page_number']}]\n{page['text']}" for page in pages
            )
            file_type = "pdf"
        else:
            detections = self._ocr_image(path)
            pages.append(self._build_page_result(1, detections))
            # Preserve the old image read_text() format: no page header.
            full_text = pages[0]["text"]
            file_type = "image"

        return {
            "file_name": path.name,
            "file_type": file_type,
            "page_count": len(pages),
            "full_text": full_text,
            "pages": pages,
        }

    def read_text(self, image_path: str | Path) -> str:
        """Legacy-compatible plain-text API; now also accepts PDF documents."""
        return self.read_document_detailed(image_path)["full_text"]

    def read_text_detailed(self, image_path: str | Path) -> list:
        """Legacy-compatible EasyOCR rows: ``[bbox, text, confidence]``.

        For PDFs, rows from all pages are flattened for backward compatibility.
        Use read_document_detailed() when page numbers are required.
        """
        document = self.read_document_detailed(image_path)
        legacy_rows = []
        for page in document["pages"]:
            for detection in page["detections"]:
                legacy_rows.append(
                    [
                        detection["bbox"],
                        detection["text"],
                        detection["confidence"],
                    ]
                )
        return legacy_rows
