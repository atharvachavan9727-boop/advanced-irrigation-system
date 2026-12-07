
import streamlit as st
import pandas as pd
import requests
import folium
import json
import time

from pathlib import Path
from streamlit_folium import st_folium
from shapely.geometry import shape, Point
from shapely.ops import unary_union
from fuzzy_model import predict_demand

BASE_DIR = Path(__file__).resolve().parent


@st.cache_data
def load_boundary():

    with open(BASE_DIR / "india_boundary.geojson") as f:
        return json.load(f)


@st.cache_data(ttl=900)
def get_moisture(lat, lon):

    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": [
                "temperature_2m",
                "relative_humidity_2m",
                "precipitation",
                "soil_moisture_0_to_1cm",
                "soil_moisture_1_to_3cm",
                "soil_moisture_3_to_9cm",
                "soil_moisture_9_to_27cm"
            ],
            "timezone": "Asia/Kolkata"
        },
        timeout=30
    )

    response.raise_for_status()

    return response.json()["current"]


@st.cache_data(ttl=86400)
def get_location(lat, lon):

    try:
        time.sleep(1.1)

        response = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={
                "lat": lat,
                "lon": lon,
                "format": "jsonv2",
                "accept-language": "en"
            },
            headers={
                "User-Agent": "SPIT-Irrigation-Academic-Project/1.0"
            },
            timeout=15
        )

        response.raise_for_status()

        return response.json().get(
            "display_name", "Unknown location"
        )

    except requests.RequestException:
        return "Location name unavailable"


@st.cache_data(ttl=3600)
def get_history(lat, lon):

    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "hourly": [
                "soil_moisture_0_to_1cm",
                "soil_moisture_9_to_27cm"
            ],
            "past_days": 7,
            "forecast_days": 1,
            "timezone": "Asia/Kolkata"
        },
        timeout=30
    )

    response.raise_for_status()

    df = pd.DataFrame(response.json()["hourly"])

    df["time"] = pd.to_datetime(df["time"])

    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).tz_localize(None).normalize()

    df = df[df["time"] < today].copy()

    df["Surface (0–1 cm)"] = (
        df["soil_moisture_0_to_1cm"] * 100
    )

    df["Deeper (9–27 cm)"] = (
        df["soil_moisture_9_to_27cm"] * 100
    )

    return df


def show_monitoring_page():

    st.header("🇮🇳 India Soil Moisture Monitoring")

    st.caption(
        "Click any location in India to retrieve regional "
        "soil moisture and weather data."
    )

    geojson = load_boundary()

    boundary = unary_union([
        shape(feature["geometry"])
        for feature in geojson["features"]
    ])

    if "selected_location" not in st.session_state:
        st.session_state.selected_location = (19.9975, 73.7898)

    left, right = st.columns([3, 2])

    with left:

        india_map = folium.Map(
            location=[22.5, 79],
            zoom_start=4,
            tiles=None
        )

        folium.GeoJson(
            geojson,
            interactive=False,
            style_function=lambda feature: {
                "fillColor": "#86efac",
                "color": "#166534",
                "weight": 1,
                "fillOpacity": 0.6
            }
        ).add_to(india_map)

        selected_marker = folium.FeatureGroup()

        folium.Marker(
            st.session_state.selected_location,
            tooltip="Selected Location"
        ).add_to(selected_marker)

        result = st_folium(
            india_map,
            height=700,
            use_container_width=True,
            key="india_monitoring",
            feature_group_to_add=selected_marker,
            returned_objects=["last_clicked"]
        )

        if result and result.get("last_clicked"):

            point = result["last_clicked"]

            lat = round(point["lat"], 5)
            lon = round(point["lng"], 5)

            if boundary.covers(Point(lon, lat)):

                if (lat, lon) != st.session_state.selected_location:
                    st.session_state.selected_location = (lat, lon)
                    st.rerun()

            else:
                st.warning("Please select a location within India.")

    lat, lon = st.session_state.selected_location

    try:

        data = get_moisture(lat, lon)
        location = get_location(lat, lon)

        with right:

            st.subheader("📍 Selected Location")

            st.write(location)

            st.write(f"**Latitude:** {lat:.5f}")
            st.write(f"**Longitude:** {lon:.5f}")

            st.metric(
                "Temperature",
                f"{data['temperature_2m']} °C"
            )

            st.metric(
                "Humidity",
                f"{data['relative_humidity_2m']}%"
            )

            st.metric(
                "Precipitation",
                f"{data['precipitation']} mm"
            )

            keys = [
                "soil_moisture_0_to_1cm",
                "soil_moisture_1_to_3cm",
                "soil_moisture_3_to_9cm",
                "soil_moisture_9_to_27cm"
            ]

            moisture_df = pd.DataFrame({
                "Depth": ["0–1 cm", "1–3 cm", "3–9 cm", "9–27 cm"],
                "Moisture (%)": [
                    data[k] * 100 if data.get(k) is not None else None
                    for k in keys
                ]
            })

            st.subheader("Soil Moisture Profile")

            st.dataframe(
                moisture_df,
                hide_index=True
            )

            st.bar_chart(
                moisture_df.set_index("Depth")
            )

            st.caption(f"Updated: {data['time']}")

        # Fuzzy prediction
        st.divider()
        st.subheader("🧠 Regional Fuzzy Irrigation Prediction")

        st.warning(
            "Experimental prediction: API volumetric moisture "
            "has not been calibrated to the model's dataset-relative scale."
        )

        try:

            score = predict_demand(
                data["soil_moisture_9_to_27cm"] * 100,
                data["temperature_2m"],
                data["relative_humidity_2m"]
            )

            a, b = st.columns(2)

            a.metric("Fuzzy Demand Score", f"{score:.2f}/100")

            if score <= 30:
                b.metric("Demand Level", "Low")
                st.success("Irrigation not required at present.")

            elif score <= 70:
                b.metric("Demand Level", "Medium")
                st.warning("Moderate irrigation recommended.")

            else:
                b.metric("Demand Level", "High")
                st.error("Irrigation recommended.")

            st.progress(int(round(score)))

        except (ValueError, TypeError, KeyError):
            st.warning("Selected inputs are unavailable or outside the model range.")

        # Historical monitoring
        st.divider()
        st.subheader("📈 7-Day Soil Moisture Trend")

        try:
            history = get_history(lat, lon)

            st.line_chart(
                history.set_index("time")[
                    ["Surface (0–1 cm)", "Deeper (9–27 cm)"]
                ]
            )

            st.download_button(
                "Download Historical Data",
                history.to_csv(index=False),
                "regional_soil_moisture.csv",
                "text/csv"
            )

        except requests.RequestException:
            st.warning("Historical data is temporarily unavailable.")

        st.caption(
            "Model-estimated weather and soil moisture: Open-Meteo | "
            "Location data © OpenStreetMap contributors | "
            "India boundary: DataMeet / Survey of India-derived data."
        )

    except Exception as e:
        st.error(f"Monitoring error: {e}")
