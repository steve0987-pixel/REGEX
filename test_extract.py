import sys
from data_loader import load_csv_in_chunks
from extractor import process_message
from classifier import is_real_estate

with open("messages (1).csv", "rb") as f:
    chunks = load_csv_in_chunks(f, chunk_size=5)
    chunk = next(chunks)
    for index, row in chunk.iterrows():
        text = str(row.get("text", ""))
        print("TEXT:", text[:100].replace('\n', ' '))
        print("IS_REAL_ESTATE:", is_real_estate(text))
        if is_real_estate(text):
            print("EXTRACTED:", process_message(row, "text"))
        print("-" * 40)
