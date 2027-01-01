import io
import json
import csv
import logging
import re
import pandas as pd
from core.common.data_formats import dataset_extension

logger = logging.getLogger(__name__)


def _read_error(format_name, exc):
    logger.exception("Dataset parser rejected a %s upload", format_name)
    raise ValueError(f"Unable to read {format_name} dataset. Check that the file is valid and contains supported tabular data.") from exc


def load_dataset(file_object, filename):
    extension = dataset_extension(filename)

    if extension == ".xlsx":
        try:
            if hasattr(file_object, "seek"):
                file_object.seek(0)
            frame = pd.read_excel(file_object, engine="openpyxl")
        except Exception as exc:
            _read_error("Excel workbook", exc)
        if frame.empty:
            raise ValueError("The Excel workbook contains no data rows. Add a header row and at least one data row.")
    else:
        raw = file_object.read()
        if not raw:
            raise ValueError("The selected dataset is empty.")
        text = raw.decode("utf-8-sig", errors="replace")

    if extension == ".json":
        try:
            payload = json.loads(text)
            if isinstance(payload, list):
                frame = pd.json_normalize(payload)
            elif isinstance(payload, dict):
                records = payload.get("data") if isinstance(payload.get("data"), list) else None
                frame = pd.json_normalize(records if records is not None else payload)
            else:
                raise ValueError("JSON must contain an object or an array of records.")
        except json.JSONDecodeError:
            try:
                frame = pd.read_json(io.StringIO(text), lines=True)
            except ValueError as exc:
                _read_error("JSON", exc)
    elif extension == ".txt":
        # Detect common delimited text formats such as tab, comma, semicolon, or pipe.
        try:
            delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|").delimiter
            frame = pd.read_csv(io.StringIO(text), sep=re.escape(delimiter), engine="python")
        except (csv.Error, ValueError):
            try:
                frame = pd.read_fwf(io.StringIO(text))
            except Exception as exc:
                _read_error("text", exc)
    elif extension == ".csv":
        try:
            frame = pd.read_csv(io.StringIO(text))
        except Exception as exc:
            _read_error("CSV", exc)

    if frame.empty or len(frame.columns) < 2:
        raise ValueError("The dataset must contain at least one feature column and one target column.")
    frame.columns = [str(column).strip() for column in frame.columns]
    if any(not column for column in frame.columns):
        raise ValueError("Column names cannot be empty.")
    if frame.columns.duplicated().any():
        raise ValueError("Column names must be unique after trimming surrounding whitespace.")
    return frame
