import pdfplumber
from docx import Document


def parse_resume(file_path):
    if file_path.endswith(".pdf"):
        text = ""

        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""

        return text

    elif file_path.endswith(".docx"):
        doc = Document(file_path)
        return "\n".join(
            paragraph.text for paragraph in doc.paragraphs
        )

    elif file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as file:
            return file.read()

    else:
        return "Unsupported file format"