import time

import requests
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
USER_AGENT = "weather-outfit-app/1.0 (https://github.com/Gautam-Santosh/weather-outfit-app)"

_weather_cache = {}
CACHE_TTL_SECONDS = 300


def _get_with_retry(url, params, retries=1, backoff_seconds=2):
    """Open-Meteo's free tier is shared across many apps and can return 429s
    under load. One short retry smooths over brief spikes without hammering
    the API further."""
    for attempt in range(retries + 1):
        resp = requests.get(url, params=params, timeout=10, headers={"User-Agent": USER_AGENT})
        if resp.status_code == 429 and attempt < retries:
            time.sleep(backoff_seconds)
            continue
        return resp


def get_weather(city):
    cache_key = city.strip().lower()
    cached = _weather_cache.get(cache_key)
    if cached and time.time() - cached[0] < CACHE_TTL_SECONDS:
        return cached[1]

    geo_resp = _get_with_retry(GEOCODE_URL, {"name": city, "count": 1})
    geo_resp.raise_for_status()
    results = geo_resp.json().get("results")
    if not results:
        raise ValueError(f"Could not find a location named '{city}'.")

    place = results[0]
    label = f"{place['name']}, {place.get('country', '')}".strip(", ")

    weather_resp = _get_with_retry(
        WEATHER_URL,
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,rain",
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh",
        },
    )
    weather_resp.raise_for_status()
    current = weather_resp.json()["current"]

    weather = {
        "location": label,
        "temperature_c": current["temperature_2m"],
        "humidity_pct": current["relative_humidity_2m"],
        "wind_kmh": current["wind_speed_10m"],
        "is_raining": current.get("rain", 0) > 0 or current.get("precipitation", 0) > 0,
    }
    _weather_cache[cache_key] = (time.time(), weather)
    return weather


def get_outfit_recommendation(weather):
    """Rule-based stand-in for the future LLM call. Same input/output shape
    (a weather dict in, a sentence out), so this can be swapped for a real
    Claude API call later without touching any other code."""
    temp = weather["temperature_c"]

    if temp <= -20:
        return _extreme_cold_recommendation(weather)
    if temp > 45:
        return _extreme_heat_recommendation(weather)
    return _normal_recommendation(weather)


def _normal_recommendation(weather):
    temp = weather["temperature_c"]
    wind = weather["wind_kmh"]
    humidity = weather["humidity_pct"]
    raining = weather["is_raining"]
    location = weather["location"]

    if temp < 0:
        outfit = "a heavy winter coat, thermal layers, gloves, and a warm hat"
        avoid = "avoid leaving skin exposed for long, especially fingers, ears, and nose"
    elif temp < 10:
        outfit = "a warm coat or jacket with a sweater underneath"
        avoid = "avoid heading out without a hat or gloves if you'll be out for a while"
    elif temp < 16:
        outfit = "a light jacket or hoodie"
        avoid = "avoid just a t-shirt, since it can still feel chilly in the shade or wind"
    elif temp < 21:
        outfit = "long sleeves or a light layer you can take off"
        avoid = "avoid overdressing, since it'll likely feel warmer once you're moving around"
    elif temp < 28:
        outfit = "a t-shirt and light, breathable clothing"
        avoid = "avoid heavy or dark-colored fabrics that hold onto heat"
    else:
        outfit = "light, loose clothing and sun protection like a hat or sunglasses"
        avoid = "avoid tight, dark, or synthetic fabrics that trap heat and block airflow"

    extras = []
    if raining:
        extras.append("bring an umbrella or a waterproof jacket, and avoid shoes that aren't water-resistant")
    if wind > 30:
        extras.append(
            f"it's quite windy ({wind} km/h), so a windbreaker or something secure (not loose and "
            "flappy) is a good idea — wind makes it feel colder than the thermometer says"
        )
    elif wind > 15 and temp < 16:
        extras.append(f"there's a breeze ({wind} km/h) that will make it feel cooler, so an extra layer is worth bringing")
    if humidity > 80 and temp >= 21:
        extras.append(f"it's humid ({humidity}%), so stick to breathable fabrics like cotton or linen")
    if temp < 5 and wind > 20:
        extras.append("the wind chill will make it feel noticeably colder, so an extra layer is worth it")

    message = f"For {location}, I'd wear {outfit} — {avoid}."
    if extras:
        message += " Also, " + "; and ".join(extras) + "."
    else:
        message += " No rain or strong wind to worry about, so dress comfortably for the temperature."

    return message


def _extreme_cold_recommendation(weather):
    temp = weather["temperature_c"]
    wind = weather["wind_kmh"]
    humidity = weather["humidity_pct"]
    raining = weather["is_raining"]
    location = weather["location"]
    dangerous = temp <= -40

    if dangerous:
        intro = (
            f"This is dangerously cold — {location} is sitting at {temp}°C right now. "
            "SAFETY WARNING: exposed skin can suffer frostbite within minutes at these temperatures. "
            "Please limit time outdoors, avoid traveling alone, and lean on proper specialized "
            "cold-weather gear and local guidance rather than this app alone. If you do go out, here's "
            "how to cover up head to toe:"
        )
    else:
        intro = f"It's extremely cold in {location} right now ({temp}°C), so let's cover you head to toe:"

    if wind > 30:
        intro += f" Wind is strong ({wind} km/h), so wind chill will make it feel much colder — windproofing matters as much as warmth."
    elif wind > 15:
        intro += f" There's a noticeable breeze ({wind} km/h), so a windproof outer layer is worth it."

    items = [
        ("Head", "an insulated hat or beanie that covers your ears", "your head loses heat fast, and covered ears avoid painful cold burn"),
        (
            "Face",
            "a face mask, balaclava, or scarf you can pull up over your nose and cheeks",
            "it protects skin from frostbite and wind chill" + (", especially with today's wind" if wind > 15 else ""),
        ),
        ("Neck", "a warm scarf or neck gaiter", "it seals the gap between your jacket and hat where heat escapes"),
        ("Torso (base layer)", "a moisture-wicking thermal base layer", "it keeps sweat off your skin, since damp skin loses heat much faster"),
        ("Torso (mid layer)", "a fleece or wool sweater", "it traps a layer of warm air close to your body"),
        (
            "Torso (outer layer)",
            "a windproof, insulated winter coat" + (" with a strong wind rating" if wind > 30 else ""),
            "it blocks wind chill and locks in the warmth from the layers underneath",
        ),
        ("Hands", "insulated, windproof mittens or gloves", "fingers lose heat quickly, and mittens keep them warmer than gloves"),
        ("Legs", "thermal leggings under insulated, windproof pants", "wind cuts through bare or thin fabric and chills legs fast"),
        (
            "Feet",
            "insulated, waterproof boots with wool socks" + (" and good grip for icy or wet ground" if raining else ""),
            "cold, wet feet are one of the fastest ways to get dangerously cold",
        ),
    ]

    body_lines = [f"{part}: {advice} — {reason}." for part, advice, reason in items]

    extra = []
    if raining:
        extra.append("Watch for ice or freezing rain underfoot — choose boots with solid grip and move carefully.")
    if humidity < 30:
        extra.append("The air is quite dry, so lip balm and moisturizer can help prevent skin from cracking.")

    message = intro + "\n\n" + "\n".join(body_lines)
    if extra:
        message += "\n\n" + " ".join(extra)

    return message


def _extreme_heat_recommendation(weather):
    temp = weather["temperature_c"]
    wind = weather["wind_kmh"]
    humidity = weather["humidity_pct"]
    raining = weather["is_raining"]
    location = weather["location"]

    warning = (
        f"SAFETY WARNING: it's dangerously hot in {location} right now ({temp}°C). Heat at this level can "
        "cause heat exhaustion or heatstroke quickly, especially with prolonged sun exposure. Please limit "
        "time outdoors during peak hours, stay hydrated, seek shade or air conditioning, and check on anyone "
        "vulnerable (children, older adults, pets). Treat this advice as a starting point, not a substitute "
        "for local heat-safety guidance."
    )

    clothing = (
        "Wear loose, lightweight, light-colored clothing made of breathable fabric like cotton or linen, "
        "plus a wide-brimmed hat and sunglasses. Avoid dark colors, tight synthetic fabrics, and heavy "
        "layers — they trap heat and stop your skin from cooling itself."
    )

    extra = []
    if humidity > 60:
        extra.append(
            f"Humidity is high ({humidity}%), which makes it harder for sweat to evaporate and cool you "
            "down — take breaks in shade or air conditioning often."
        )
    if wind < 10:
        extra.append("There's barely any wind to help you cool off, so staying near airflow or a fan can make a real difference.")
    if raining:
        extra.append("It may also rain — a light, breathable rain layer beats a heavy waterproof coat that traps heat.")

    message = warning + "\n\n" + clothing
    if extra:
        message += "\n\n" + " ".join(extra)

    return message


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json(silent=True) or {}
    city = data.get("city", "").strip()
    if not city:
        return jsonify({"error": "Please enter a city name."}), 400

    try:
        weather = get_weather(city)
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except requests.RequestException:
        return jsonify({"error": "The weather service is a bit busy right now — please try again in a minute."}), 503

    recommendation = get_outfit_recommendation(weather)
    return jsonify({"weather": weather, "recommendation": recommendation})


if __name__ == "__main__":
    app.run(debug=True)
