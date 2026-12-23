from pathlib import Path
from time import perf_counter

from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption
)
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions


def extract(ocr):
    options = PdfPipelineOptions()
    options.do_ocr = ocr
    options.do_table_structure = True

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=options
            )
        }
    )

    start = perf_counter()

    doc = converter.convert("complex_support.pdf").document

    markdown = doc.export_to_markdown()
    page2 = doc.export_to_markdown(page_no=2)

    name = "ocr_on" if ocr else "ocr_off"

    Path(f"{name}.md").write_text(markdown)

    print(f"\nOCR: {ocr}")
    print("Page 2:", repr(page2))
    print("Latency:", round(perf_counter() - start, 2))

    if ocr:
        for i, table in enumerate(doc.tables):
            Path(f"table_{i}.md").write_text(
                table.export_to_markdown(doc=doc)
            )


extract(False)
extract(True)