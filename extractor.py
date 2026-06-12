import re

_nlp_model = None


def preload_nlp_model():
    """Load GLiNER once in the current process (main or worker)."""
    global _nlp_model
    if _nlp_model is None:
        from gliner import GLiNER

        _nlp_model = GLiNER.from_pretrained("urchade/gliner_medium-v2.1")
    return _nlp_model


def _get_nlp_model():
    if _nlp_model is None:
        return preload_nlp_model()
    return _nlp_model

# Labels GLiNER will search for in the text (including Uzbek and Russian terms)
NLP_LABELS = [
    "price", "narxi", "цена", 
    "area", "kvadrat metr", "maydon", "площадь",
    "rooms", "xona", "хона", "комнат",
    "floor", "qavat", "қават", "этаж",
    "address", "manzil", "адрес",
    "landmark", "moljal", "мўлжал", "ориентир",
    "plot_size", "sotix", "сотих",
    "listing_type"
]

def extract_with_regex(text: str) -> dict:
    """
    Layer 1: Fast regex extraction for structured patterns.
    """
    data = {
        "price": None,
        "area_total_sqm": None,
        "number_of_rooms": None,
        "plot_size_sqm": None,
        "floor": None,
        "floor_count": None,
        "currency": "UZS",
        "listing_type": "sale"
    }

    # Rooms: e.g. 3 хона, 3-xona, 3 х, 3x
    rooms_match = re.search(r'(\d+)\s*[-]*\s*(?:хона|xona|х\b)', text, re.IGNORECASE)
    if rooms_match:
        data["number_of_rooms"] = int(rooms_match.group(1))

    # Area: e.g. 50 квадрат, 50 kv, 50 m2, 50м2
    area_match = re.search(r'(\d+(?:\.\d+)?)\s*[-]*\s*(?:квадрат|kvadrat|kv|кв|m2|м2)', text, re.IGNORECASE)
    if area_match:
        data["area_total_sqm"] = float(area_match.group(1))

    # Price: look for 'нархи', 'цена' with number, or number with '$', 'у.е'
    price_match = re.search(r'(?:нархи|narxi|цена)[\s\:\-\*]*(\d{1,3}(?:[ \.,]\d{3}){1,3})', text, re.IGNORECASE)
    if not price_match:
        price_match = re.search(r'(\d{1,3}(?:[ \.,]\d{3}){1,3})\s*(?:\$|у\.е\.|y\.e\.|сўм|sum|uzs)', text, re.IGNORECASE)
    
    if price_match:
        clean_price = re.sub(r'[ \.,]', '', price_match.group(1))
        data["price"] = int(clean_price)
        # Determine currency from the text around it if possible
        if '$' in text or 'у.е' in text.lower():
            data["currency"] = "USD"
        else:
            data["currency"] = "UZS"

    floor_match = re.search(r'(\d+)\s*[-]*\s*(?:қават|qavat|этаж)', text, re.IGNORECASE)
    if floor_match:
        data["floor"] = int(floor_match.group(1))

    floor_count_match = re.search(r'(\d+)\s*[-]*\s*(?:қаватли|qavatli|этажли)', text, re.IGNORECASE)
    if floor_count_match:
        data["floor_count"] = int(floor_count_match.group(1))

    plot_size_match = re.search(r'(\d+(?:\.\d+)?)\s*[-]*\s*(?:сотих|sotix)', text, re.IGNORECASE)
    if plot_size_match:
        data["plot_size_sqm"] = float(plot_size_match.group(1)) * 100

    return data

def extract_with_nlp(text: str, current_data: dict) -> dict:
    """
    Layer 2: GLiNER NER to fill gaps that regex missed.
    Only runs on fields that are still None.
    """
    # Skip NLP if regex already got the important fields
    missing = [k for k in ["price", "area_total_sqm", "number_of_rooms"] if current_data.get(k) is None]
    if not missing:
        return current_data

    entities = _get_nlp_model().predict_entities(text, NLP_LABELS, threshold=0.4)

    for ent in entities:
        label = ent["label"]
        value = ent["text"]

        # Extract digits from the entity text
        digits = re.sub(r'[^\d.]', '', value)

        # Map the translated labels back to the english keys
        if label in ["price", "narxi", "цена"] and current_data.get("price") is None and digits:
            try:
                current_data["price"] = int(float(digits))
            except ValueError:
                pass

        elif label in ["area", "kvadrat metr", "maydon", "площадь"] and current_data.get("area_total_sqm") is None and digits:
            try:
                current_data["area_total_sqm"] = float(digits)
            except ValueError:
                pass

        elif label in ["rooms", "xona", "хона", "комнат"] and current_data.get("number_of_rooms") is None and digits:
            try:
                current_data["number_of_rooms"] = int(float(digits))
            except ValueError:
                pass

        elif label in ["floor", "qavat", "қават", "этаж"] and current_data.get("floor") is None and digits:
            try:
                current_data["floor"] = int(float(digits))
            except ValueError:
                pass

        elif label in ["plot_size", "sotix", "сотих"] and current_data.get("plot_size_sqm") is None and digits:
            try:
                current_data["plot_size_sqm"] = float(digits)
            except ValueError:
                pass

        elif label == "listing_type":
            lower_val = value.lower()
            if any(w in lower_val for w in ["ижара", "ijara", "аренда", "rent"]):
                current_data["listing_type"] = "rent"

    return current_data

import json
import requests

def extract_with_llm(text: str, current_data: dict) -> dict:
    """
    Layer 3: Local LLM validation via OpenAI-compatible API.
    (Compatible with Ollama on port 11434, or LM Studio on port 1234)
    """
    # Change URL port to 1234 if you are using LM Studio instead of Ollama
    url = "http://localhost:11434/v1/chat/completions" 
    
    prompt = f"""You are a data extraction assistant. Extract real estate information from the ad text.
Return ONLY valid JSON with these keys: "price" (int or null), "area_total_sqm" (float or null), "number_of_rooms" (int or null), "floor" (int or null), "floor_count" (int or null), "plot_size_sqm" (float or null).
If a field is not found, use null.
Do NOT include any explanations or markdown formatting outside the JSON block.

Ad Text:
{text}
"""
    
    payload = {
        "model": "hermes", # Change to your actual model name if necessary
        "messages": [
            {"role": "system", "content": "You output only valid JSON."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.0,
        # Ollama format enforcement (optional, works well on new Ollama versions)
        "format": "json" 
    }
    
    try:
        response = requests.post(url, json=payload, timeout=30)
        if response.status_code == 200:
            content = response.json().get("choices", [{}])[0].get("message", {}).get("content", "")
            # Clean up markdown formatting if the LLM output it
            clean_json = content.replace("```json", "").replace("```", "").strip()
            llm_data = json.loads(clean_json)
            
            # Merge LLM findings if they were missing in current_data
            for key in ["price", "area_total_sqm", "number_of_rooms", "floor", "floor_count", "plot_size_sqm"]:
                if current_data.get(key) is None and llm_data.get(key) is not None:
                    current_data[key] = llm_data[key]
                    
    except Exception as e:
        print(f"LLM extraction skipped/failed: {e}")
        
    return current_data


def process_row_dict(row_dict: dict, text_column: str = "text", stages=("regex",)) -> tuple:
    """Run extraction stages on a plain dict (pickle-safe for multiprocessing)."""
    text = str(row_dict.get(text_column, ""))
    extracted = extract_with_regex(text)
    method = "regex"

    if "nlp" in stages:
        extracted = extract_with_nlp(text, extracted)
        method = "regex+nlp"

    if "llm" in stages:
        extracted = extract_with_llm(text, extracted)
        method = "regex+nlp+llm"

    return extracted, method


def result_to_extracted(result: dict) -> dict:
    """Rebuild internal extraction dict from a formatted result row."""
    return {
        "price": result.get("price"),
        "area_total_sqm": result.get("area_total_sqm"),
        "number_of_rooms": result.get("number_of_rooms"),
        "plot_size_sqm": result.get("plot_size_sqm"),
        "floor": result.get("floor"),
        "floor_count": result.get("floor_count"),
        "currency": result.get("currency", "UZS"),
        "listing_type": result.get("listing_type", "sale"),
    }


def apply_nlp_to_result(result: dict) -> dict:
    """Fill missing fields on an existing result using NLP."""
    from utils import merge_extracted_into_result

    text = result.get("original_text", "")
    extracted = result_to_extracted(result)
    updated = extract_with_nlp(text, extracted)
    return merge_extracted_into_result(result, updated, "regex+nlp")


def apply_llm_to_result(result: dict) -> dict:
    """Validate/enrich an existing result using LLM."""
    from utils import merge_extracted_into_result

    text = result.get("original_text", "")
    extracted = result_to_extracted(result)
    updated = extract_with_llm(text, extracted)
    method = result.get("extraction_method", "regex")
    if "nlp" in method:
        method = "regex+nlp+llm"
    else:
        method = "regex+llm"
    return merge_extracted_into_result(result, updated, method)


def process_message(row, text_column: str = "text", stages=("regex", "nlp", "llm")) -> tuple:
    """Orchestrate the extraction pipeline for a single pandas row."""
    if hasattr(row, "to_dict"):
        return process_row_dict(row.to_dict(), text_column=text_column, stages=stages)
    return process_row_dict(dict(row), text_column=text_column, stages=stages)
