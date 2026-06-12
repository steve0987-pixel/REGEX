import re

def is_real_estate(text: str) -> bool:
    """
    Check if the text is a real estate ad based on keywords.
    """
    text_lower = text.lower()
    
    # Must indicate it is for sale or rent
    actions = [
        "сотилади", "sotiladi", "ижара", "ijara", "аренда", "arenda", "продам", "сдается", "сдаю"
    ]
    has_action = any(action in text_lower for action in actions)
    
    # Property types
    property_types = [
        "квартира", "kvartira", "ҳовли", "hovli", "дача", "dacha", 
        "новостройка", "коттеж", "участка", "xonadon", "уй", "дом", "uy", "dom"
    ]
    # Check for property types using word boundaries to avoid partial matches
    has_property = any(re.search(rf'\b{pt}\b', text_lower) or pt in text_lower for pt in property_types)

    # Exclude garbage words that indicate generic promotions
    exclude_words = [
        "купите", "шошилинг", "акция", "скидка", "chegirma", "shoshiling", "buyurtma", "буюртма"
    ]
    if any(word in text_lower for word in exclude_words):
        return False

    if has_property and has_action:
        return True
        
    # "сотих" or "квадрат" along with an action
    if re.search(r'\d+\s*(сотих|sotix|квадрат|kvadrat)', text_lower) and has_action:
        return True
            
    return False
