import json
import os
from typing import Dict, Any

# For user's preferences 
USER_MEMORY_FILE = os.path.join(os.path.dirname(__file__), "user_memory.json")

# For user's draft 
TRIP_DRAFT_FILE = os.path.join(os.path.dirname(__file__), "trip_draft.json")


def load_memory() -> Dict[str, Any]:
    """
    Load long-term user preferences from user_memory.json.
    """
    if not os.path.exists(USER_MEMORY_FILE):
        return {}
    try:
        with open(USER_MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        return {}
        

def save_memory(data: Dict[str, Any]) -> None:
    """
    Save long-term user preferences to user_memory.json.
    """
    with open(USER_MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def set_user_preference(key: str, value: Any) -> str:
    """
    Store a long-term user preference.

    Supported keys include:
    - "hotel_max_price": maximum hotel price in the user's currency (e.g. 120).
    - "hotel_min_rating": minimum acceptable hotel rating (e.g. 4.0).
    - "default_departure_city": default city the user usually departs from (e.g. "Toronto").
    - "flight_prefer_nonstop": True if the user prefers nonstop flights.
    - "flight_max_stops": maximum allowed number of stops on flights.
    - "weather_prefer_warm": True if the user prefers warmer destinations.
    - "weather_avoid_rain": True if the user wants to avoid rainy periods.

    When the user says things like:
    - "From now on, suggest hotels under 120 dollars with rating above 4",
      you should call this tool with key="hotel_max_price", value=120
      and also with key="hotel_min_rating", value=4.
    - "I usually fly from Toronto", use key="default_departure_city".
    - "Please prefer nonstop flights", use key="flight_prefer_nonstop" with value=True.
    """
    data = load_memory()
    data[key] = value
    save_memory(data)
    return f"Preference '{key}' set to '{value}'."

def get_user_preferences() -> Dict[str, Any]:
    """
    Return all stored user preferences.
    """
    return load_memory()

# ---------- Trip draft (separate file) ----------

def save_trip_draft(draft: Dict[str, Any]) -> str:
    """
    Save a trip draft (partial or complete itinerary) to a separate file.
    This does NOT touch user_memory.json and is stored in trip_draft.json.
    """
    with open(TRIP_DRAFT_FILE, "w", encoding="utf-8") as f:
        json.dump(draft, f, indent=2)
    return "Trip draft saved."


def load_trip_draft() -> Dict[str, Any]:
    """
    Load the saved trip draft from trip_draft.json.
    Returns {} if no draft is found.
    """
    if not os.path.exists(TRIP_DRAFT_FILE):
        return {}
    try:
        with open(TRIP_DRAFT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        return {}

