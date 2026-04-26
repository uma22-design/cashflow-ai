"""
data_loader.py
Handles file ingestion: CSV, Excel, and PDF uploads.
"""

import pandas as pd
import io
from typing import Optional


def load_csv(file) -> pd.DataFrame:
    """Load a CSV file into a DataFrame."""
    try:
        df = pd.read_csv(file)
        return df
    except Exception as e:
        raise ValueError(f"Could not read CSV file: {e}")


def load_excel(file) -> pd.DataFrame:
    """Load an Excel file into a DataFrame."""
    try:
        df = pd.read_excel(file, engine="openpyxl")
        return df
    except Exception as e:
        raise ValueError(f"Could not read Excel file: {e}")


def load_pdf_text(file) -> str:
    """
    Extract raw text from a PDF file.
    Returns text string (used for display or NLP extraction).
    NOTE: For structured cash flow data, CSV/Excel is strongly preferred.
    """
    try:
        import pdfplumber
        text = ""
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
        return text
    except ImportError:
        return "pdfplumber not installed. Install it with: pip install pdfplumber"
    except Exception as e:
        raise ValueError(f"Could not read PDF file: {e}")


def load_file(file, file_type: str) -> pd.DataFrame:
    """
    Main dispatcher: load file based on type.
    Returns a DataFrame for CSV/Excel, raises for PDF (not structured).
    """
    file_type = file_type.lower()

    if file_type in ["csv", "text/csv"]:
        return load_csv(file)
    elif file_type in ["xlsx", "xls",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       "application/vnd.ms-excel"]:
        return load_excel(file)
    elif file_type == "pdf":
        raise ValueError(
            "PDF upload detected. Please extract cash flow data to CSV/Excel for analysis. "
            "PDF text extraction is available as a bonus feature."
        )
    else:
        raise ValueError(f"Unsupported file type: {file_type}. Please upload CSV or Excel.")


def get_file_extension(filename: str) -> str:
    """Extract file extension from filename."""
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""