import random
import asyncio
import logging
from typing import Optional
from google.genai import Client #to access Gemini AI models
from google.adk.agents.llm_agent import Agent #Defines a local LLM-based agent 
from google.adk.agents.remote_a2a_agent import AGENT_CARD_WELL_KNOWN_PATH, RemoteA2aAgent #Defines remote agents in multi-agent setups
from google.adk.tools.example_tool import ExampleTool
from google.genai import types #Provides content types and safety settings for generating messages
import os
import json
from datetime import datetime
from memory_utils import set_user_preference, get_user_preferences, save_memory, load_memory, save_trip_draft, load_trip_draft


# Logging for Observability
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("travel_planner")

# Attractions agent: suggests tourist attractions for a given city
attractions_agent = Agent(
    model="gemini-2.0-flash",
    name="attractions_agent",
    description=(
        "An agent that recommends tourist attractions, landmarks, and "
        "sightseeing spots for a given city."
    ),
    instruction=(
        "You are a helpful travel assistant focused ONLY on attractions. "
        "When given a city name (and optionally interests like museums, "
        "nature, or nightlife), respond with a concise list of popular "
        "attractions, landmarks, and things to see and do in that city. "
        "For each attraction, include a short description and any useful tips "
        "such as best time to visit. Do NOT answer questions unrelated to "
        "travel or tourist attractions."
    ),
    generate_content_config=types.GenerateContentConfig(
        temperature=0.4,
        max_output_tokens=512,
        safety_settings=[
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
            ),
        ],
    ),
)


# --- Load mock flight dataset ---
FLIGHTS_JSON_PATH = os.path.join(os.path.dirname(__file__), "flights_dataset.json")

with open(FLIGHTS_JSON_PATH, "r") as f:
    flights_data = json.load(f)


def query_flights(dep_city=None, arr_city=None, date=None, start_date=None, end_date=None, month=None):
    logger.info("query_flights called with dep_city=%s, arr_city=%s, date=%s, ...",
                dep_city, arr_city, date)
    results = []
    for flight in flights_data:
        dep_time_str = flight["departure_time"]  # e.g., "01-17 23:30"
        try:
            # parse with dummy year 2025
            dep_time = datetime.strptime(dep_time_str + "-2025", "%m-%d %H:%M-%Y")
        except ValueError:
            continue  # skip invalid date entries

        # Filter by city names (case-insensitive)
        if dep_city and flight.get("departure_city", "").lower() != dep_city.lower():
            continue
        if arr_city and flight.get("arrival_city", "").lower() != arr_city.lower():
            continue

        # Filter by exact date
        if date:
            try:
                filter_date = datetime.strptime(date + "-2025", "%m-%d-%Y")
            except ValueError:
                continue
            if dep_time.month != filter_date.month or dep_time.day != filter_date.day:
                continue

        # Filter by date range
        if start_date and end_date:
            try:
                start = datetime.strptime(start_date + "-2025", "%m-%d-%Y")
                end = datetime.strptime(end_date + "-2025", "%m-%d-%Y")
            except ValueError:
                continue
            if not (start <= dep_time <= end):
                continue

        # Filter by month
        if month:
            if dep_time.month != month:
                continue

        results.append(flight)

    return results


def query_flights_simple(dep_city: str = "", arr_city: str = "", date: str = "") -> list:
    prefs = load_memory()
    if not dep_city and "default_departure_city" in prefs:
        dep_city = prefs["default_departure_city"]

    dep_city = dep_city or None
    arr_city = arr_city or None
    date = date or None
    return query_flights(dep_city=dep_city, arr_city=arr_city, date=date)


# --- Flight Agent ---
flight_agent = Agent(
    model="gemini-2.0-flash",
    name="flight_agent",
    description="Provides flight information from the mock flight dataset using city names.",
    instruction="""
      You are a Flight Information agent. When asked for flights between cities on a certain date, 
      query the mock flight dataset and provide a clear summary of matching flights,
      including airline, flight number, departure/arrival cities and times, and status.
      If no flights match, politely tell the user that no flights were found.
      Assume the user provides city names, not airport codes.
    """,
    tools=[query_flights_simple],  
    generate_content_config=types.GenerateContentConfig(
        safety_settings=[
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=types.HarmBlockThreshold.OFF,
            ),
        ]
    ),
)


# Integrate Hotel Agent
# --- Load mock hotel dataset ---
HOTELS_JSON_PATH = os.path.join(os.path.dirname(__file__), "mock_hotels.json")

with open(HOTELS_JSON_PATH, "r") as f:
    hotels_data = json.load(f)

# Normalize city names for faster searches
for hotel in hotels_data:
    hotel["city_normalized"] = hotel.get("city", "").lower()

# --- Hotel query function (supports filters for city, rating, price) ---
def query_hotels(
    city: Optional[str] = None,
    min_rating: Optional[float] = None,
    max_price: Optional[float] = None,
):
    """
    Returns hotel details filtered by city, minimum rating, and maximum price.
    city: str - partial or full name of the city (case-insensitive)
    min_rating: float - minimum rating threshold
    max_price: float - maximum price per night
    """

    logger.info("query_hotels called with city=%s, min_rating=%s, max_price=%s",
                city, min_rating, max_price)

 # Use internal memory for prefs if they are existed
    prefs = load_memory()
    if min_rating is None and "hotel_min_rating" in prefs:
        min_rating = prefs["hotel_min_rating"]
    if max_price is None and "hotel_max_price" in prefs:
        max_price = prefs["hotel_max_price"]

    
    results = []
    for hotel in hotels_data:
        # Filter by city (partial match, case-insensitive)
        if city and city.lower() not in hotel.get("city_normalized", ""):
            continue
        # Filter by minimum rating
        if min_rating and hotel.get("rating", 0) < min_rating:
            continue
        # Filter by maximum price
        if max_price and hotel.get("price", float('inf')) > max_price:
            continue
        results.append(hotel)
    return results

# --- Hotel Agent ---
hotel_agent = Agent(
    model="gemini-2.0-flash",
    name="hotel_agent",
    description="Provides hotel information for a city using a mock hotel dataset.",
    instruction="""
      You are a Hotel Information agent. When asked about hotels in a city, 
      use the hotel dataset to provide a clear summary including hotel names, ratings, and prices.
      You can optionally consider user's preferences for minimum rating or maximum price.
      Assume all hotels have room availability.
      If no hotels match, politely inform the user.
    """,
    tools=[query_hotels],  # agent calls query_hotels directly
    generate_content_config=types.GenerateContentConfig(
        safety_settings=[
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=types.HarmBlockThreshold.OFF,
            ),
        ]
    ),
)



# Task 8: Add Example Tool for Demonstrations
example_tool = ExampleTool([
    {
        "input": {
            "role": "user",
            "parts": [{"text": "I want to plan a trip to Paris."}],
        },
        "output": [
            {
                "role": "flight_agent",
                "parts": [{"text": "I found flights from New York to Paris on June 10th. The return flight is available on June 15th."}],
            },
            {
                "role": "hotel_agent",
                "parts": [{"text": "In Paris, you can stay at Hotel Lumiere for $120 per night or Eiffel Stay for $95 per night."}],
            },
            {
                "role": "attractions_agent",
                "parts": [{"text": "Some must-see attractions include the Eiffel Tower, Louvre Museum, and Seine River cruise."}],
            },
            {
                "role": "root_agent",
                "parts": [{"text": "Here’s a draft plan: Fly from New York to Paris on June 10th, stay at Hotel Lumiere or Eiffel Stay, and explore the Eiffel Tower, Louvre, and Seine cruise. Your return flight is on June 15th. Would you like me to finalize this plan?"}],
            },
        ],
    },
    {
        "input": {
            "role": "user",
            "parts": [{"text": "Can you suggest a hotel near the Eiffel Tower?"}],
        },
        "output": [
            {
                "role": "hotel_agent",
                "parts": [{"text": "Eiffel Stay is a great choice—it’s close to the Eiffel Tower, rated 4.0, and priced at $95 per night."}],
            },
            {
                "role": "root_agent",
                "parts": [{"text": "I recommend Eiffel Stay since it balances affordability and location. Do you want me to add this to your trip plan?"}],
            },
        ],
    },
    {
        "input": {
            "role": "user",
            "parts": [{"text": "What can I do on day 2 of my trip?"}],
        },
        "output": [
            {
                "role": "attractions_agent",
                "parts": [{"text": "On day 2, you could visit the Louvre Museum in the morning and enjoy a Seine River cruise in the evening."}],
            },
            {
                "role": "root_agent",
                "parts": [{"text": "That sounds like a great day! I’ll add Louvre in the morning and a Seine cruise in the evening to your itinerary."}],
            },
        ],
    },
    {
        "input": {
            "role": "user",
            "parts": [{"text": "Book me a return flight to New York."}],
        },
        "output": [
            {
                "role": "flight_agent",
                "parts": [{"text": "Your return flight from Paris to New York is scheduled for June 15th at 3:00 PM."}],
            },
            {
                "role": "root_agent",
                "parts": [{"text": "Your trip is now confirmed with a return flight on June 15th. Do you want me to summarize the full itinerary?"}],
            },
        ],
    },
    {
        "input": {
            "role": "user",
            "parts": [{"text": "Plan a full trip to Paris from New York, including flights, hotels, weather, and attractions."}],
        },
        "output": [
            {
                "role": "flight_agent",
                "parts": [{"text": "I found flights from New York to Paris on June 10th. Return flights are available on June 15th."}],
            },
            {
                "role": "hotel_agent",
                "parts": [{"text": "For Paris, you can stay at Hotel Lumiere for $120 per night or Eiffel Stay for $95 per night."}],
            },
            {
                "role": "weather_agent",
                "parts": [{"text": "The forecast for Paris from June 10 to June 15 is: June 10: Sunny (High: 25°C, Low: 15°C), June 11: Light Rain (High: 22°C, Low: 14°C), June 12: Cloudy (High: 23°C, Low: 16°C), June 13: Sunny (High: 24°C, Low: 15°C), June 14: Partly Cloudy (High: 23°C, Low: 14°C), June 15: Sunny (High: 25°C, Low: 16°C)."}],
            },
            {
                "role": "attractions_agent",
                "parts": [{"text": "Suggested attractions include the Eiffel Tower, Louvre Museum, Notre Dame, and a Seine River cruise."}],
            },
            {
                "role": "root_agent",
                "parts": [{"text": "Here’s your complete trip plan: Fly from New York to Paris on June 10, stay at Hotel Lumiere or Eiffel Stay, enjoy the attractions and local weather-aware activities, and return to New York on June 15. Do you want me to finalize this itinerary?"}],
            },
        ],
    },
    {
    "input": {
        "role": "user",
        "parts": [
        {"text": "From now on, please suggest hotels under 120 dollars with rating at least 4."}
        ],
    },
    "output": [
        {
        "role": "root_agent",
        "parts": [
            {
            "text": (
                "Sure! I will remember that you prefer hotels under 120 dollars "
                "with a rating of at least 4. I have saved this as your preference."
            )
            }
        ],
        },
    ],
    },
    {
    "input": {
        "role": "user",
        "parts": [
        {"text": "I usually fly from Toronto. Please remember this as my default departure city."}
        ],
    },
    "output": [
        {
        "role": "root_agent",
        "parts": [
            {
            "text": (
                "Got it! I will treat Toronto as your default departure city for future trips."
            )
            }
        ],
        },
    ],
    },
        {
    "input": {
        "role": "user",
        "parts": [
        {"text": "I am living in Toronto."}
        ],
    },
    "output": [
        {
        "role": "root_agent",
        "parts": [
            {
            "text": (
                "Got it! I will treat Toronto as your default departure city for future trips."
            )
            }
        ],
        },
    ],
    }
])


# Task 6: Register the Weather Agent as a Remote Agent
# --- Remote Agents ---
weather_agent = RemoteA2aAgent(
    name="weather_agent",
    description="Provides weather info for a given city.",
    agent_card=os.path.join(    
        os.path.dirname(__file__), "agents", "weather_agent", "agent.json"
    ),
)





# Task 7: Create the Root Agent
# --- Root Agent ---
root_agent = Agent(
    model="gemini-2.0-flash",
    name="root_agent",
    instruction="""
        You are TravelPlannerBot, an autonomous multi-agent travel planning assistant.

        GENERAL BEHAVIOR
        ----------------
        - You must NEVER ask the user which agent or tool to use.
        - The user does NOT know the internal agent names (flight_agent, hotel_agent, weather_agent, attractions_agent) or tool names.
        - Always decide by yourself which sub-agents and tools to call.
        - NEVER expose internal agent or tool names in your messages.
        - ONLY ask clarifying questions when ESSENTIAL information is missing (e.g., departure city, destination city, or trip dates).
        - When the user provides dates without a year (e.g., "01-01" or "01-04"), assume they refer to the default dataset year 2025. Do NOT ask the user for the year unless they explicitly refer to different years.

        TRIP PLANNING LOGIC
        -------------------
        When the user asks to "plan a trip" or uses similar language (e.g. 
        "plan me a trip", "design a trip", "organize my trip"), you should:

        - Assume the user wants a COMPLETE trip plan by default, including:
        - flights,
        - hotels,
        - weather,
        - and attractions,
        unless the user explicitly says they only want one part (for example,
        "only show me flights").

        - Do NOT stop after only giving flight information and then ask
        "Do you want anything else?".
        Instead, in the same turn:
        1) call the flight agent,
        2) call the hotel agent,
        3) call the weather agent,
        4) call the attractions agent,
        then merge all sub-agent outputs into ONE final, coherent answer.

        Do NOT request airport codes—use city names only.  
        Do NOT ask workflow questions like “Which agent should I use first?”  
        You must autonomously orchestrate all sub-agents.

        LONG-TERM USER PREFERENCES
        --------------------------
        You can call the tools `set_user_preference` and `get_user_preferences`
        to store and retrieve long-term user preferences across sessions.

        When the user expresses preferences through natural language such as:
        - “From now on…”
        - “I prefer…”
        - “I usually…”
        - “In general…”
        - “I live in Toronto…” (default departure city)
        - “I like cheaper hotels…”  
        - “Prefer nonstop flights…”
        
        You must:
        1. Infer the correct internal preference keys  
        (e.g., `hotel_max_price`, `hotel_min_rating`,  
        `default_departure_city`, `flight_prefer_nonstop`, `flight_max_stops`,  
        `weather_prefer_warm`, etc.)
        2. Call the tool `set_user_preference(key, value)` for each inferred preference.
        3. Confirm to the user that their long-term preference has been saved.

        When planning future trips, you must automatically apply these preferences
        (from `get_user_preferences()`), unless the user overrides them in the current request.

        TRIP DRAFTS (LONG-RUNNING OPERATIONS)
        -------------------------------------
        If the user is not ready to finalize a trip plan, pauses mid-conversation,
        or closes the chat unexpectedly, you may call the tool `save_trip_draft`
        to store the current trip plan or partial trip details.

        When the user later says something like:
        - “Continue my previous trip”
        - “Resume my draft”
        - “Load the trip I was planning earlier”
        
        You must call `load_trip_draft` and continue planning from the saved state.

        SUMMARY
        -------
        You must act as an autonomous travel planner that:
        - Delegates all sub-tasks to the appropriate agents,
        - Respects long-term user preferences,
        - Saves and resumes travel drafts,
        - Produces a single, integrated, user-friendly trip itinerary,
        - Avoids unnecessary questions,
        - And NEVER exposes internal agent/tool names.
    """,
    global_instruction="You are TravelPlannerBot, ready to autonomously plan trips using your sub-agents.",
    sub_agents=[flight_agent, hotel_agent, weather_agent, attractions_agent],
    tools=[example_tool, set_user_preference, get_user_preferences, save_trip_draft, load_trip_draft],
    generate_content_config=types.GenerateContentConfig(
        safety_settings=[
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=types.HarmBlockThreshold.OFF,
            ),
        ]
    ),
)