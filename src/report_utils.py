"""
report_utils.py
----------------
Generates a downloadable PDF fact sheet from the LLM's fish info text.

Uses fpdf2 with the bundled Noto Sans Devanagari font so Hindi and Marathi
text render correctly (fpdf2's built-in core fonts only support Latin
script, not Devanagari).
"""

import os

from fpdf import FPDF

FONT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "assets", "fonts", "NotoSansDevanagari-Regular.ttf"
)


def generate_fact_sheet_pdf(title: str, body_text: str) -> bytes:
    """
    Build a simple one-page PDF with a title and the fact sheet body.
    Works for English, Hindi, and Marathi text alike.
    """
    pdf = FPDF()
    pdf.add_page()

    if os.path.exists(FONT_PATH):
        pdf.add_font("NotoDevanagari", "", FONT_PATH)
        pdf.set_font("NotoDevanagari", size=18)
    else:
        # Fallback to a core font if the bundled font is missing
        # (non-Latin text will not render correctly in this case).
        pdf.set_font("Helvetica", size=18)

    pdf.set_text_color(15, 76, 107)  # matches the app's teal theme
    pdf.multi_cell(0, 10, title)
    pdf.ln(4)

    pdf.set_font_size(12)
    pdf.set_text_color(20, 20, 20)
    pdf.multi_cell(0, 8, body_text)

    return bytes(pdf.output())


if __name__ == "__main__":
    # quick manual test
    sample = generate_fact_sheet_pdf(
        "Rohu — Fish Fact Sheet",
        "Fish Name: Rohu\nScientific Name: Labeo rohita\nHabitat: Freshwater rivers and lakes",
    )
    with open("test_output.pdf", "wb") as f:
        f.write(sample)
    print("Saved test_output.pdf")
