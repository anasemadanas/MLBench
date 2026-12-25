from pathlib import Path


SUPPORTED_DATASET_EXTENSIONS = frozenset({".csv", ".json", ".txt", ".xlsx"})
SUPPORTED_DATASET_FORMATS = "CSV, JSON, TXT, and XLSX"


def dataset_extension(filename):
    extension = Path(filename or "").suffix.lower()
    if extension not in SUPPORTED_DATASET_EXTENSIONS:
        raise ValueError(f"Supported dataset formats are {SUPPORTED_DATASET_FORMATS}.")
    return extension
