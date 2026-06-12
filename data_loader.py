import pandas as pd

# Default column names for the Telegram export format (no header in CSV)
DEFAULT_COLUMNS = ["date", "channel_id", "channel_name", "message_id", "text"]


def _looks_like_header(columns):
    """
    Heuristic: if the first column looks like an ISO timestamp,
    the CSV probably has NO header — pandas grabbed a data row instead.
    """
    first = str(columns[0]).strip()
    # ISO-ish timestamp pattern: starts with 4 digits and a dash
    if len(first) > 10 and first[:4].isdigit() and first[4] == '-':
        return False
    # If the column name is purely numeric, probably not a real header either
    if first.replace('-', '').replace('.', '').isdigit():
        return False
    return True


def load_csv_in_chunks(file_obj, chunk_size=1000):
    """
    Yield chunks of a CSV file using pandas.
    Auto-detects whether the CSV has headers or not.
    """
    file_obj.seek(0)
    # Peek at the first row to decide about headers
    peek = pd.read_csv(file_obj, nrows=1)
    file_obj.seek(0)

    if _looks_like_header(peek.columns):
        # Normal CSV with headers
        for chunk in pd.read_csv(file_obj, chunksize=chunk_size):
            yield chunk
    else:
        # No header row — supply our own column names
        for chunk in pd.read_csv(file_obj, header=None, names=DEFAULT_COLUMNS, chunksize=chunk_size):
            yield chunk


def detect_text_column(file_obj):
    """
    Read a small sample of the CSV and return a list of column names
    so the user can pick which one contains the ad text.
    """
    file_obj.seek(0)
    peek = pd.read_csv(file_obj, nrows=1)
    file_obj.seek(0)

    if _looks_like_header(peek.columns):
        sample = pd.read_csv(file_obj, nrows=5)
    else:
        sample = pd.read_csv(file_obj, header=None, names=DEFAULT_COLUMNS, nrows=5)

    file_obj.seek(0)
    return sample.columns.tolist(), sample
