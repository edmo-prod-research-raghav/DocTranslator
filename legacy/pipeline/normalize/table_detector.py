import abc
import io
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from app.pipeline.normalize.ocr import OcrTable


class TableDetector(abc.ABC):
    """Abstract interface for detecting tables from document images."""

    @abc.abstractmethod
    def extract_tables(self, pil_image: Image.Image, lang: str) -> list["OcrTable"]:
        """Extract tables from the given image."""
        pass


class Img2TableDetector(TableDetector):
    """Table detector implementation using img2table and Tesseract."""

    def extract_tables(self, pil_image: Image.Image, lang: str) -> list["OcrTable"]:
        from img2table.document import Image as I2TImage
        from img2table.ocr import TesseractOCR
        from app.pipeline.normalize.ocr import OcrTableCell, OcrTable

        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        doc = I2TImage(src=buf.getvalue())
        ocr = TesseractOCR(n_threads=1, lang=lang)
        
        try:
            # We explicitly use borderless=False and implicit=False
            # so that it strictly looks for line-based tables.
            extracted = doc.extract_tables(
                ocr=ocr, implicit_rows=False, borderless_tables=False, min_confidence=30
            )
        except Exception:
            return []

        tables = []
        for table in extracted:
            col_edges = sorted(
                {round(cell.bbox.x1, 1) for row in table.content.values() for cell in row}
                | {round(cell.bbox.x2, 1) for row in table.content.values() for cell in row}
            )

            def _col_index(x: float) -> int:
                return min(range(len(col_edges)), key=lambda i: abs(col_edges[i] - x))

            cells = []
            seen_cells = set()
            for row_idx, row in table.content.items():
                for cell in row:
                    cell_id = (cell.bbox.x1, cell.bbox.y1, cell.bbox.x2, cell.bbox.y2)
                    if cell.value is None or cell_id in seen_cells:
                        continue
                    seen_cells.add(cell_id)
                    col_start = _col_index(cell.bbox.x1)
                    col_end = _col_index(cell.bbox.x2)
                    col_span = max(1, col_end - col_start)
                    cells.append(
                        OcrTableCell(
                            row=row_idx,
                            col=col_start,
                            col_span=col_span,
                            text=cell.value.strip(),
                            bbox=(cell.bbox.x1, cell.bbox.y1, cell.bbox.x2, cell.bbox.y2),
                        )
                    )
            tables.append(
                OcrTable(bbox=(table.bbox.x1, table.bbox.y1, table.bbox.x2, table.bbox.y2), cells=cells)
            )
        return tables
