import json

CORE_FIELDS = ("price", "area_total_sqm", "number_of_rooms")

OUTPUT_FIELDS = (
    "id",
    "ad_index",
    "category",
    "area_total_sqm",
    "plot_size_sqm",
    "price",
    "currency",
    "floor",
    "floor_count",
    "number_of_rooms",
    "listing_type",
    "date",
    "channel",
    "region",
    "original_text",
)


def count_missing_core_fields(row: dict) -> int:
    return sum(1 for field in CORE_FIELDS if row.get(field) is None)


def needs_nlp(row: dict) -> bool:
    return count_missing_core_fields(row) > 0


def merge_extracted_into_result(result: dict, extracted: dict, method: str) -> dict:
    updated = result.copy()
    for key in (
        "area_total_sqm",
        "plot_size_sqm",
        "price",
        "currency",
        "floor",
        "floor_count",
        "number_of_rooms",
        "listing_type",
    ):
        value = extracted.get(key)
        if value is not None:
            updated[key] = value
    updated["_extraction_method"] = method
    updated["_confidence"] = calculate_confidence(extracted)
    return updated

def calculate_confidence(extracted_data: dict) -> float:
    """Calculate confidence based on how many fields are filled."""
    if not extracted_data:
        return 0.0
    
    score = 0.0
    # Core fields carry the most weight
    if extracted_data.get("price"): score += 0.4
    if extracted_data.get("area_total_sqm"): score += 0.3
    if extracted_data.get("number_of_rooms"): score += 0.3
    
    return score

def _row_get(original_row, key: str, default=""):
    if hasattr(original_row, "get"):
        return original_row.get(key, default)
    return getattr(original_row, key, default)


def _resolve_channel(original_row) -> str:
    return str(
        _row_get(original_row, "channel_name", _row_get(original_row, "channel", ""))
    )


def _resolve_region(original_row) -> str:
    region = _row_get(original_row, "region", "")
    if region not in ("", None):
        return str(region)
    message_id = _row_get(original_row, "message_id", "")
    return str(message_id) if message_id not in ("", None) else ""


def format_output(
    raw_output: dict,
    original_row,
    ad_index: int = 0,
    method: str = "regex",
) -> dict:
    """Format the payload combining extracted data and original row metadata."""
    final_output = {
        "id": f"AD_{ad_index}",
        "ad_index": ad_index,
        "category": "real_estate",
        "area_total_sqm": raw_output.get("area_total_sqm"),
        "plot_size_sqm": raw_output.get("plot_size_sqm"),
        "price": raw_output.get("price"),
        "currency": raw_output.get("currency", "UZS"),
        "floor": raw_output.get("floor"),
        "floor_count": raw_output.get("floor_count"),
        "number_of_rooms": raw_output.get("number_of_rooms"),
        "listing_type": raw_output.get("listing_type", "sale"),
        "date": str(_row_get(original_row, "date", "")),
        "channel": _resolve_channel(original_row),
        "region": _resolve_region(original_row),
        "original_text": str(
            _row_get(original_row, "text", _row_get(original_row, "original_text", ""))
        ),
        "_extraction_method": method,
        "_confidence": calculate_confidence(raw_output),
    }
    return final_output


def _json_value(value):
    if value != value:  # NaN
        return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def export_record(result: dict, ad_index: int) -> dict:
    """Return one JSON-ready record matching the target schema."""
    exported = {
        "id": f"AD_{ad_index}",
        "ad_index": ad_index,
        "category": result.get("category", "real_estate"),
        "area_total_sqm": _json_value(result.get("area_total_sqm")),
        "plot_size_sqm": _json_value(result.get("plot_size_sqm")),
        "price": _json_value(result.get("price")),
        "currency": result.get("currency", "UZS"),
        "floor": _json_value(result.get("floor")),
        "floor_count": _json_value(result.get("floor_count")),
        "number_of_rooms": _json_value(result.get("number_of_rooms")),
        "listing_type": result.get("listing_type", "sale"),
        "date": result.get("date", ""),
        "channel": result.get("channel", ""),
        "region": result.get("region", ""),
        "original_text": result.get("original_text", ""),
    }
    return exported


def export_results_json(results: list, indent: int = 2) -> str:
    """Serialize results as a JSON array with nulls and stable ad indices."""
    payload = [export_record(row, index) for index, row in enumerate(results)]
    return json.dumps(payload, ensure_ascii=False, indent=indent)
