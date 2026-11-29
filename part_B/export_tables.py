from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = PROJECT_ROOT / "output"


def csv_to_markdown(csv_path: Path, md_path: Path):
    """Converts a CSV file into a formatted Markdown table."""
    df = pd.read_csv(csv_path)
    # Format floating point numbers cleanly for display
    df_formatted = df.copy()
    for col in df_formatted.select_dtypes(include=["float"]).columns:
        df_formatted[col] = df_formatted[col].round(4)

    md_content = f"# {csv_path.stem.replace('_', ' ').title()}\n\n"
    md_content += df_formatted.to_markdown(index=False)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)


def csv_to_pdf(csv_path: Path, pdf_path: Path):
    """Converts a CSV file into a clean, styled PDF document."""
    df = pd.read_csv(csv_path)

    # Use landscape orientation for wide statistical tables
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=landscape(A4),
        rightMargin=30,
        leftMargin=30,
        topMargin=30,
        bottomMargin=30,
    )

    elements = []
    styles = getSampleStyleSheet()

    # Title
    title_style = ParagraphStyle(
        "TableTitle",
        parent=styles["Heading1"],
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#1A2B4C"),
        spaceAfter=15,
    )
    title_text = csv_path.stem.replace("_", " ").title()
    elements.append(Paragraph(title_text, title_style))

    # Convert DataFrame cells into Paragraph objects for word wrapping
    cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontSize=9,
        leading=11,
        textColor=colors.HexColor("#2C3E50"),
    )
    header_style = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=12,
        fontName="Helvetica-Bold",
        textColor=colors.white,
    )

    headers = [Paragraph(str(col), header_style) for col in df.columns]
    table_data = [headers]

    for _, row in df.iterrows():
        formatted_row = []
        for val in row:
            if isinstance(val, float):
                val_str = f"{val:.4f}"
            elif pd.isna(val) or val is None:
                val_str = "—"
            else:
                val_str = str(val)
            formatted_row.append(Paragraph(val_str, cell_style))
        table_data.append(formatted_row)

    # Style the PDF Table
    pdf_table = Table(table_data, repeatRows=1)
    pdf_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A2B4C")),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
                ("TOPPADDING", (0, 0), (-1, 0), 8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8F9FA")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("TOPPADDING", (0, 1), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 6),
            ]
        )
    )

    elements.append(pdf_table)
    doc.build(elements)


def convert_all_tables():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    csv_files = list(TABLES_DIR.glob("*.csv"))
    if not csv_files:
        print(f"No CSV files found in {TABLES_DIR}")
        return

    print(f"Found {len(csv_files)} CSV table(s) to convert...\n")

    for csv_file in csv_files:
        md_file = TABLES_DIR / f"{csv_file.stem}.md"
        pdf_file = TABLES_DIR / f"{csv_file.stem}.pdf"

        # 1. Convert to Markdown
        csv_to_markdown(csv_file, md_file)
        print(f"✓ Saved Markdown: {md_file.name}")

        # 2. Convert to PDF
        csv_to_pdf(csv_file, pdf_file)
        print(f"✓ Saved PDF:      {pdf_file.name}")

    print("\nAll tables exported successfully!")


if __name__ == "__main__":
    convert_all_tables()