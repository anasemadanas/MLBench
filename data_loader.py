import io
import json
import csv
import re
import pandas as pd
from core.common.data_formats import dataset_extension


def load_dataset(file_object, filename):
    extension = dataset_extension(filename)

    if extension == ".xlsx":
        try:
            if hasattr(file_object, "seek"):
                file_object.seek(0)
            frame = pd.read_excel(file_object, engine="openpyxl")
        except Exception as exc:
            raise ValueError(f"Unable to read Excel workbook. Check that the .xlsx file is valid and contains a worksheet: {exc}") from exc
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
                raise ValueError(f"Unable to parse JSON dataset: {exc}") from exc
    elif extension == ".txt":
        # Detect common delimited text formats such as tab, comma, semicolon, or pipe.
        try:
            delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|").delimiter
            frame = pd.read_csv(io.StringIO(text), sep=re.escape(delimiter), engine="python")
        except (csv.Error, ValueError):
            frame = pd.read_fwf(io.StringIO(text))
    elif extension == ".csv":
        frame = pd.read_csv(io.StringIO(text))

    if frame.empty or len(frame.columns) < 2:
        raise ValueError("The dataset must contain at least one feature column and one target column.")
    frame.columns = [str(column).strip() for column in frame.columns]
    if any(not column for column in frame.columns):
        raise ValueError("Column names cannot be empty.")
    if frame.columns.duplicated().any():
        raise ValueError("Column names must be unique after trimming surrounding whitespace.")
    return frame
