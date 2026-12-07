"""Streamlit app for the hotel booking cancellation model.

The app loads the transformers and the classifier that the notebook saved, turns the
form on the left into one booking row, returns the probability that the booking will
be cancelled, and explains which fields are pushing that probability up or down.

Run it locally with:

    streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "final_model.joblib"
PREPROCESSOR_PATH = BASE_DIR / "models" / "preprocessor.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MONTH_NUMBER = {name: index + 1 for index, name in enumerate(MONTH_ORDER)}
SEASON_BY_MONTH = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}

MARKET_SEGMENTS = ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Aviation", "Complementary"]
DISTRIBUTION_CHANNELS = ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
DEPOSIT_TYPES = ["No Deposit", "Non Refund", "Refundable"]
CUSTOMER_TYPES = ["Transient", "Transient-Party", "Contract", "Group"]
ROOM_TYPES = ["A", "B", "C", "D", "E", "F", "G", "H", "L", "P"]
MEALS = ["BB", "HB", "FB", "SC", "Undefined"]

# The years the app takes bookings for. The model was trained on 2015 to 2018 data, but the
# calendar year is not one of its inputs, so a future stay is scored on the same patterns.
ARRIVAL_YEARS = [2026, 2027, 2028]

# The fields the explanation walks through, in the order a hotelier thinks about them.
# Each one is measured on its own: what the score would be if that single field were
# the typical value instead of what was entered.
EXPLAINED_FIELDS = [
    ("lead_time", "lead time"),
    ("deposit_type", "deposit type"),
    ("market_segment", "market segment"),
    ("customer_type", "customer type"),
    ("country", "country of origin"),
    ("previous_cancellations", "previous cancellations"),
    ("total_of_special_requests", "special requests"),
    ("adr", "nightly rate"),
    ("stays_in_week_nights", "week nights"),
    ("stays_in_weekend_nights", "weekend nights"),
    ("adults", "adults"),
    ("children", "children"),
    ("babies", "babies"),
    ("booking_changes", "booking changes"),
    ("days_in_waiting_list", "days on the waiting list"),
    ("required_car_parking_spaces", "parking spaces"),
    ("reserved_room_type", "room type"),
    ("meal", "meal plan"),
    ("distribution_channel", "booking channel"),
    ("hotel", "hotel"),
    ("is_repeated_guest", "repeat guest"),
    ("agent", "travel agent"),
    ("arrival_date_month", "arrival month"),
]

REFERENCE_BOOKING = {
    # What "a typical booking" means for the explanations: a two-night city-hotel stay
    # booked about six weeks ahead at the average rate, with one special request and no
    # deposit. Swapping one field of a real customer back to this value is how the app
    # measures that field's push on the score.
    "hotel": "City Hotel",
    "lead_time": 45,
    "arrival_date_month": "August",
    "arrival_date_year": 2016,
    "arrival_date_day_of_month": 15,
    "stays_in_weekend_nights": 1,
    "stays_in_week_nights": 2,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "meal": "BB",
    "country": "PRT",
    "market_segment": "Online TA",
    "distribution_channel": "TA/TO",
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "reserved_room_type": "A",
    "booking_changes": 0,
    "deposit_type": "No Deposit",
    "agent": "NoAgent",
    "days_in_waiting_list": 0,
    "customer_type": "Transient",
    "adr": 95.0,
    "required_car_parking_spaces": 0,
    "total_of_special_requests": 1,
}


@st.cache_resource
def load_artifacts():
    """Load the saved transformers, the saved model and the metadata once per session."""
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text())
    return preprocessor, model, metadata


def engineer_features(df, top_countries):
    """Build the engineered columns exactly as section 5 of the notebook builds them.

    Keeping this in step with the notebook is what lets the app reuse the saved
    transformers: the model was fitted on these columns, so it must see the same ones.
    """
    df = df.copy()
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["is_family"] = ((df["children"] + df["babies"]) > 0).astype(int)
    df["estimated_total_price"] = df["adr"] * df["total_nights"]

    df["arrival_month_num"] = df["arrival_date_month"].map(MONTH_NUMBER)
    arrival_date = pd.to_datetime(
        dict(
            year=df["arrival_date_year"],
            month=df["arrival_month_num"],
            day=df["arrival_date_day_of_month"],
        ),
        errors="coerce",
    )
    df["arrival_weekday"] = arrival_date.dt.dayofweek
    df["is_weekend_arrival"] = (df["arrival_weekday"] >= 5).astype(int)
    df["arrival_season"] = df["arrival_month_num"].map(SEASON_BY_MONTH)

    df["has_agent"] = (df["agent"].astype(str) != "NoAgent").astype(int)
    df["country_group"] = np.where(df["country"].isin(top_countries), df["country"], "Other")

    previous_total = df["previous_cancellations"] + df["previous_bookings_not_canceled"]
    df["prev_cancel_ratio"] = df["previous_cancellations"] / (previous_total + 1)
    df["has_previous_cancellation"] = (df["previous_cancellations"] > 0).astype(int)
    df["is_direct_booking"] = (df["distribution_channel"] == "Direct").astype(int)
    df["lead_time_per_night"] = df["lead_time"] / (df["total_nights"] + 1)
    df["special_requests_per_guest"] = df["total_of_special_requests"] / df["total_guests"].replace(0, 1)

    df["hotel"] = df["hotel"].astype(str)
    return df


def predict_probabilities(preprocessor, model, bookings, metadata):
    """Score one or many booking rows and return the probability of cancellation."""
    engineered = engineer_features(bookings, metadata["top_countries"])
    model_input = engineered.reindex(columns=metadata["model_input_columns"], fill_value=0)
    return model.predict_proba(preprocessor.transform(model_input))[:, 1]


COUNTRY_NAMES = {
    "PRT": "Portugal", "GBR": "the United Kingdom", "ESP": "Spain", "FRA": "France",
    "DEU": "Germany", "IRL": "Ireland", "ITA": "Italy", "BEL": "Belgium",
    "BRA": "Brazil", "NLD": "the Netherlands", "USA": "the United States",
    "CHE": "Switzerland", "CN": "China", "RUS": "Russia", "SWE": "Sweden",
    "POL": "Poland", "AUT": "Austria", "ARE": "the United Arab Emirates",
}
MARKET_WORDS = {
    "Online TA": "an online travel agent",
    "Offline TA/TO": "an offline travel agent",
    "Groups": "a group",
    "Direct": "the hotel directly",
    "Corporate": "a corporate account",
    "Aviation": "an airline crew",
    "Complementary": "a complimentary stay",
}
CUSTOMER_WORDS = {
    "Transient": "a one-off guest",
    "Transient-Party": "part of a group of separate bookings",
    "Contract": "a company booking on a contract rate",
    "Group": "part of a group booking",
}
MEAL_WORDS = {
    "BB": "bed and breakfast",
    "HB": "half board",
    "FB": "full board",
    "SC": "room only",
    "Undefined": "not recorded",
}
CHANNEL_WORDS = {
    "TA/TO": "a travel agent",
    "Direct": "the hotel directly",
    "Corporate": "a corporate channel",
    "GDS": "a global distribution system",
    "Undefined": "a channel that was not recorded",
}
DEPOSIT_WORDS = {
    "No Deposit": "No deposit was taken.",
    "Non Refund": "The booking is non-refundable and paid up front.",
    "Refundable": "The deposit is refundable.",
}
GUEST_WORDS = {"adults": ("adult", "adults"), "children": ("child", "children"), "babies": ("baby", "babies")}


def counted(value, singular, plural=None):
    """Write a number with the right singular or plural word after it."""
    word = singular if value == 1 else (plural or singular + "s")
    return f"{value:,.0f} {word}"


def describe_factor(field, value, reference):
    """Put one field's value in plain words a non-technical reader can follow."""
    if field == "lead_time":
        return (
            f"Booked {counted(value, 'day')} before arrival, "
            f"where a typical booking is made {counted(reference, 'day')} ahead."
        )
    if field == "adr":
        return f"Nightly rate of {value:,.0f}, where a typical booking is {reference:,.0f}."
    if field == "stays_in_week_nights":
        return (f"{counted(value, 'week night')} booked, "
                f"where a typical booking has {counted(reference, 'week night')}.")
    if field == "stays_in_weekend_nights":
        return (f"{counted(value, 'weekend night')} booked, "
                f"where a typical booking has {counted(reference, 'weekend night')}.")
    if field == "total_of_special_requests":
        if value == 0:
            return f"No special requests, where a typical booking has {counted(reference, 'request')}."
        return (f"{counted(value, 'special request')}, "
                f"where a typical booking has {counted(reference, 'request')}.")
    if field == "previous_cancellations":
        if value == 0:
            return "No earlier cancellation on record."
        return f"{counted(value, 'earlier cancellation')} on record."
    if field == "booking_changes":
        if value == 0:
            return "The booking has never been changed."
        return f"The booking has been changed {counted(value, 'time')}."
    if field == "days_in_waiting_list":
        if value == 0:
            return "Never on the waiting list."
        return f"Waited {counted(value, 'day')} on the waiting list."
    if field == "required_car_parking_spaces":
        if value == 0:
            return "No parking space asked for."
        return f"{counted(value, 'parking space')} asked for, where a typical booking asks for none."
    if field in GUEST_WORDS:
        singular, plural = GUEST_WORDS[field]
        if reference == 0:
            return f"{counted(value, singular, plural)} on the booking."
        return (f"{counted(value, singular, plural)} on the booking, "
                f"where a typical booking has {counted(reference, singular, plural)}.")
    if field == "is_repeated_guest":
        if value:
            return "The guest has stayed at this hotel before."
        return "The guest has never stayed at this hotel before."
    if field == "agent":
        if str(value) != "NoAgent":
            return "Booked through a travel agent."
        return "Booked without a travel agent."
    if field == "deposit_type":
        return DEPOSIT_WORDS.get(str(value), f"Deposit type {value}.")
    if field == "market_segment":
        return f"Booked through {MARKET_WORDS.get(str(value), str(value))}."
    if field == "customer_type":
        return f"The guest is {CUSTOMER_WORDS.get(str(value), str(value))}."
    if field == "country":
        return f"The guest is from {COUNTRY_NAMES.get(str(value), str(value))}."
    if field == "distribution_channel":
        return f"The booking came through {CHANNEL_WORDS.get(str(value), str(value))}."
    if field == "meal":
        return f"The meal plan is {MEAL_WORDS.get(str(value), str(value))}."
    if field == "reserved_room_type":
        return f"Room type {value} was reserved."
    if field == "hotel":
        return f"The stay is at the {value}."
    if field == "arrival_date_month":
        return f"Arriving in {value}."
    return f"{field.replace('_', ' ').capitalize()} is {value}."


def explain_prediction(preprocessor, model, booking, metadata, probability):
    """Measure what each field contributes by swapping it back to the typical value.

    The model is asked one counterfactual question per field: "if this field had been
    the typical value instead of what was entered, what would the score be?" The gap
    between that answer and the real score is that field's push. Nothing is estimated
    or approximated: the same model and the same transformers produce both numbers, so
    the explanation cannot drift away from the score it explains.
    """
    reference = REFERENCE_BOOKING
    swapped_rows = []
    explained = []

    for field, label in EXPLAINED_FIELDS:
        typical = reference.get(field)
        if typical is None or booking.get(field) == typical:
            continue
        row = dict(booking)
        row[field] = typical
        swapped_rows.append(row)
        explained.append((field, label, booking[field], typical))

    if not swapped_rows:
        return [], []

    swapped_probabilities = predict_probabilities(
        preprocessor, model, pd.DataFrame(swapped_rows), metadata
    )

    factors = []
    for (field, label, value, typical), swapped_probability in zip(explained, swapped_probabilities):
        delta = float(probability - swapped_probability)
        factors.append(
            {
                "field": field,
                "label": label,
                "entered": value,
                "typical": typical,
                "delta": delta,
                "sentence": describe_factor(field, value, typical),
            }
        )

    # Market segment and booking channel often say the same thing ("direct" on both),
    # so keep only the one that moves the score more.
    paired = {"market_segment", "distribution_channel"}
    both_present = [factor for factor in factors if factor["field"] in paired]
    if len(both_present) == 2:
        weaker = min(both_present, key=lambda factor: abs(factor["delta"]))
        factors = [factor for factor in factors if factor is not weaker]

    smallest_useful_push = 0.01  # one percentage point
    toward = sorted(
        [f for f in factors if f["delta"] >= smallest_useful_push],
        key=lambda f: f["delta"], reverse=True,
    )[:4]
    away = sorted(
        [f for f in factors if f["delta"] <= -smallest_useful_push],
        key=lambda f: f["delta"],
    )[:4]
    return toward, away


def options_with(default, options):
    """Make sure the saved default is selectable, even if it is not in the usual list."""
    default = str(default)
    return [default] + [option for option in options if str(option) != default]


def example(**overrides):
    """Start from the typical booking and change only the fields this customer changes."""
    booking = dict(REFERENCE_BOOKING)
    booking["arrival_date_year"] = 2026
    booking.update(overrides)
    return booking


PRESETS = {
    "Family, booked four months ahead": example(
        lead_time=120,
        adr=110.0,
        children=1,
        country="GBR",
        agent="TravelAgent",
        total_of_special_requests=2,
        stays_in_week_nights=3,
    ),
    "Group booking, eleven months ahead": example(
        lead_time=330,
        market_segment="Groups",
        stays_in_week_nights=3,
        adr=85.0,
        total_of_special_requests=0,
    ),
    "Non-refundable city break": example(
        lead_time=120,
        deposit_type="Non Refund",
        adr=145.0,
        total_of_special_requests=2,
        previous_cancellations=1,
        country="GBR",
        agent="TravelAgent",
    ),
    "Repeat guest, arriving in two weeks": example(
        hotel="Resort Hotel",
        lead_time=14,
        market_segment="Direct",
        distribution_channel="Direct",
        is_repeated_guest=1,
        previous_bookings_not_canceled=4,
        total_of_special_requests=3,
        children=1,
        stays_in_week_nights=4,
        stays_in_weekend_nights=2,
        booking_changes=1,
    ),
    "Typical booking": example(),
}

DEFAULT_PRESET = "Family, booked four months ahead"


def initial_state(metadata):
    """The first value of every form field, taken from the customer the app opens with."""
    booking = PRESETS[DEFAULT_PRESET]
    return {
        "hotel": str(booking["hotel"]),
        "lead_time": int(booking["lead_time"]),
        "arrival_date_month": str(booking["arrival_date_month"]),
        "arrival_date_year": int(booking["arrival_date_year"]),
        "arrival_date_day_of_month": int(booking["arrival_date_day_of_month"]),
        "stays_in_weekend_nights": int(booking["stays_in_weekend_nights"]),
        "stays_in_week_nights": int(booking["stays_in_week_nights"]),
        "adults": int(booking["adults"]),
        "children": int(booking["children"]),
        "babies": int(booking["babies"]),
        "market_segment": str(booking["market_segment"]),
        "distribution_channel": str(booking["distribution_channel"]),
        "deposit_type": str(booking["deposit_type"]),
        "customer_type": str(booking["customer_type"]),
        "reserved_room_type": str(booking["reserved_room_type"]),
        "meal": str(booking["meal"]),
        "country": str(booking["country"]),
        "adr": float(booking["adr"]),
        "total_of_special_requests": int(booking["total_of_special_requests"]),
        "booking_changes": int(booking["booking_changes"]),
        "previous_cancellations": int(booking["previous_cancellations"]),
        "previous_bookings_not_canceled": int(booking["previous_bookings_not_canceled"]),
        "days_in_waiting_list": int(booking["days_in_waiting_list"]),
        "required_car_parking_spaces": int(booking["required_car_parking_spaces"]),
        "repeat_guest": bool(booking["is_repeated_guest"]),
        "booked_with_agent": str(booking["agent"]) != "NoAgent",
        "threshold": float(metadata["threshold"]),
    }


def apply_preset(metadata):
    """Let the visitor load one of the example customers, or leave the form alone."""
    st.sidebar.subheader("Example customer")
    choice = st.sidebar.selectbox(
        "Start from", list(PRESETS), key="preset_choice", label_visibility="collapsed"
    )
    if st.session_state.get("_preset_applied") != choice:
        for field, value in PRESETS[choice].items():
            if field == "is_repeated_guest":
                st.session_state["repeat_guest"] = bool(value)
            elif field == "agent":
                st.session_state["booked_with_agent"] = str(value) != "NoAgent"
            else:
                st.session_state[field] = value
        st.session_state["_preset_applied"] = choice


def build_booking_from_form():
    """Read the form and return one complete booking row built from the widget values."""
    left, right = st.columns(2)

    with left:
        st.subheader("The stay")
        st.selectbox("Hotel", ["City Hotel", "Resort Hotel"], key="hotel")
        st.slider("Lead time (days between booking and arrival)", 0, 737, key="lead_time")
        st.selectbox("Arrival month", MONTH_ORDER, key="arrival_date_month")
        st.selectbox(
            "Arrival year",
            ARRIVAL_YEARS,
            key="arrival_date_year",
            help="The model was trained on bookings from 2015 to 2018. The calendar year is not one "
                 "of its inputs, so a 2026 to 2028 stay is scored on exactly the same patterns.",
        )
        st.slider("Arrival day of month", 1, 31, key="arrival_date_day_of_month")
        st.slider("Weekend nights", 0, 10, key="stays_in_weekend_nights")
        st.slider("Week nights", 0, 30, key="stays_in_week_nights")
        st.slider("Adults", 0, 6, key="adults")
        st.slider("Children", 0, 4, key="children")
        st.slider("Babies", 0, 3, key="babies")

    with right:
        st.subheader("The booking")
        st.selectbox("Market segment", MARKET_SEGMENTS, key="market_segment")
        st.selectbox("Distribution channel", DISTRIBUTION_CHANNELS, key="distribution_channel")
        st.selectbox("Deposit type", DEPOSIT_TYPES, key="deposit_type")
        st.selectbox("Customer type", CUSTOMER_TYPES, key="customer_type")
        st.selectbox("Reserved room type", ROOM_TYPES, key="reserved_room_type")
        st.selectbox("Meal plan", MEALS, key="meal")
        st.selectbox("Country of origin", st.session_state["country_options"], key="country")
        st.slider("Average daily rate (ADR)", 0.0, 600.0, step=5.0, key="adr")
        st.slider("Special requests", 0, 5, key="total_of_special_requests")
        st.slider("Booking changes", 0, 10, key="booking_changes")
        st.slider("Previous cancellations", 0, 10, key="previous_cancellations")
        st.slider("Previous stays not cancelled", 0, 20, key="previous_bookings_not_canceled")
        st.slider("Days on the waiting list", 0, 200, key="days_in_waiting_list")
        st.slider("Parking spaces required", 0, 3, key="required_car_parking_spaces")
        st.checkbox("Repeat guest", key="repeat_guest")
        st.checkbox("Booked through a travel agent", key="booked_with_agent")

    return {
        "hotel": st.session_state["hotel"],
        "lead_time": st.session_state["lead_time"],
        "arrival_date_month": st.session_state["arrival_date_month"],
        "arrival_date_year": st.session_state["arrival_date_year"],
        "arrival_date_day_of_month": st.session_state["arrival_date_day_of_month"],
        "stays_in_weekend_nights": st.session_state["stays_in_weekend_nights"],
        "stays_in_week_nights": st.session_state["stays_in_week_nights"],
        "adults": st.session_state["adults"],
        "children": st.session_state["children"],
        "babies": st.session_state["babies"],
        "market_segment": st.session_state["market_segment"],
        "distribution_channel": st.session_state["distribution_channel"],
        "deposit_type": st.session_state["deposit_type"],
        "customer_type": st.session_state["customer_type"],
        "reserved_room_type": st.session_state["reserved_room_type"],
        "meal": st.session_state["meal"],
        "country": st.session_state["country"],
        "adr": st.session_state["adr"],
        "total_of_special_requests": st.session_state["total_of_special_requests"],
        "booking_changes": st.session_state["booking_changes"],
        "previous_cancellations": st.session_state["previous_cancellations"],
        "previous_bookings_not_canceled": st.session_state["previous_bookings_not_canceled"],
        "days_in_waiting_list": st.session_state["days_in_waiting_list"],
        "required_car_parking_spaces": st.session_state["required_car_parking_spaces"],
        "is_repeated_guest": int(st.session_state["repeat_guest"]),
        "agent": "TravelAgent" if st.session_state["booked_with_agent"] else "NoAgent",
    }


def render_result(probability, flagged, metadata, threshold):
    """Show the score and the verdict."""
    st.metric("Chance this booking cancels", f"{probability:.1%}")
    if flagged:
        st.error(
            f"Flagged as a likely cancellation at a {threshold:.0%} threshold. "
            "Worth a confirmation call, a retention offer or a careful overbooking decision."
        )
    else:
        st.success(f"Below the {threshold:.0%} threshold. No action needed on this booking.")
    st.progress(min(max(probability, 0.0), 1.0))


def points(delta):
    """Write a change in probability as percentage points, with the right singular or plural."""
    value = round(delta * 100)
    return f"{value:+.0f} point" if abs(value) == 1 else f"{value:+.0f} points"


def point_count(delta):
    """How many points a change is worth, as words for a sentence."""
    value = abs(round(delta * 100))
    return "1 point" if value == 1 else f"{value} points"


def show_value(value):
    """Print a field value the way the table should show it."""
    if isinstance(value, float) and value.is_integer():
        return f"{value:,.0f}"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def plain_outcome(probability):
    """Say the chance in a way anyone can picture, without percentages alone."""
    percent = probability * 100
    if probability < 0.05:
        return f"fewer than 1 in 10 bookings like this one get cancelled ({percent:.0f}% chance)"
    if probability > 0.95:
        return f"more than 9 in 10 bookings like this one get cancelled ({percent:.0f}% chance)"
    return f"about {round(probability * 10)} in 10 bookings like this one get cancelled ({percent:.0f}% chance)"


def plain_reason(field, value, typical, delta):
    """Explain one detail as a cause a hotelier would recognise, in everyday words."""
    higher = delta > 0
    if field == "lead_time":
        if higher:
            return (f"it was booked {counted(value, 'day')} before the arrival date, and plans made "
                    "that far ahead often change")
        return (f"it was booked only {counted(value, 'day')} before the arrival date, so the guest "
                "is almost certainly coming")
    if field == "agent":
        if str(value) != "NoAgent":
            return ("the booking came from a travel agent or another third party instead of the guest "
                    "booking directly, and those guests often cancel before they arrive")
        return "the guest booked directly with the hotel, which usually means they mean to come"
    if field == "deposit_type":
        if str(value) == "Non Refund":
            return "the booking is non-refundable and was paid up front, and in this data those are the bookings most often abandoned"
        if str(value) == "Refundable":
            return "the deposit can be refunded, so cancelling costs the guest almost nothing"
        return "no deposit was taken, so the guest loses nothing by cancelling"
    if field == "total_of_special_requests":
        if value == 0:
            return ("the guest asked for nothing special at all, and guests who ask for nothing often "
                    "have not really decided")
        return (f"the guest asked for {counted(value, 'special thing')} such as a particular room or "
                "an early check-in, which usually means the trip is planned")
    if field == "previous_cancellations":
        if value == 0:
            return "the guest has never cancelled a booking here before"
        return f"this guest has already cancelled {counted(value, 'booking')} here before"
    if field == "booking_changes":
        if value == 0:
            return "the booking has never been changed, so nobody has been working on it"
        return (f"the guest has already changed this booking {counted(value, 'time')}, which usually "
                "means they are still working on the trip and intend to come")
    if field == "days_in_waiting_list":
        if value == 0:
            return "the guest was never put on a waiting list"
        return (f"the booking sat on a waiting list for {counted(value, 'day')}, so the guest may well "
                "have booked another hotel in the meantime")
    if field == "required_car_parking_spaces":
        if value == 0:
            return "the guest did not ask for a parking space"
        return "the guest asked for parking, which usually means they are driving here themselves"
    if field in GUEST_WORDS:
        singular, plural = GUEST_WORDS[field]
        if field == "adults":
            if higher:
                return f"there are {counted(value, singular, plural)} on the booking, and larger parties change plans more often"
            return f"there are only {counted(value, singular, plural)} on the booking, and small parties rarely change their minds"
        if value == 0:
            return f"there are no {plural} on this booking"
        if higher:
            return (f"the guest is bringing {counted(value, singular, plural)}, and trips with children "
                    "change plans more often")
        return (f"the guest is bringing {counted(value, singular, plural)}, and trips that include "
                "children are the ones families hold on to")
    if field == "is_repeated_guest":
        if value:
            return "the guest has stayed at this hotel before and knows what they are getting"
        return "the guest has never stayed at this hotel before"
    if field == "country":
        name = COUNTRY_NAMES.get(str(value), str(value))
        if higher:
            return f"guests from {name} cancel more often than average at these two hotels"
        return f"guests from {name} rarely cancel at these two hotels"
    if field == "market_segment":
        word = MARKET_WORDS.get(str(value), str(value))
        if str(value) == "Groups":
            return ("it is a group booking, and group bookings often stay provisional until the "
                    "organiser confirms numbers")
        if str(value) == "Direct":
            return "the guest came to the hotel directly, and those guests usually turn up"
        if higher:
            return f"it came through {word}, where cancelling takes one phone call"
        return f"it came through {word}, which is a channel that keeps its bookings"
    if field == "distribution_channel":
        word = CHANNEL_WORDS.get(str(value), str(value))
        return f"the booking reached the hotel through {word}"
    if field == "customer_type":
        word = CUSTOMER_WORDS.get(str(value), str(value))
        if higher:
            return f"the guest is {word}, and that kind of booking is dropped more easily"
        return f"the guest is {word}, and that kind of booking is usually kept"
    if field == "adr":
        if higher:
            return (f"the room is priced at {value:,.0f} a night, above what this hotel usually gets, "
                    "and the priciest bookings are the first to go when plans change")
        return (f"the room is priced at {value:,.0f} a night, below what this hotel usually gets, and "
                "guests who found a good price tend to keep it")
    if field == "stays_in_week_nights":
        if higher:
            return (f"the stay runs {counted(value, 'week night')}, and the longer the stay the more "
                    "time there is for plans to change")
        return f"the stay is {counted(value, 'week night')}, and a stay that length is usually kept"
    if field == "stays_in_weekend_nights":
        if higher:
            return f"the stay covers {counted(value, 'weekend night')}, and weekend trips are the easiest to drop"
        return f"the stay covers {counted(value, 'weekend night')}, and a short weekend stay is usually kept"
    if field == "reserved_room_type":
        return f"the guest reserved a type {value} room"
    if field == "meal":
        return f"the meal plan is {MEAL_WORDS.get(str(value), str(value))}"
    if field == "hotel":
        return f"the booking is at the {value}"
    if field == "arrival_date_month":
        return f"the stay is in {value}, and some months bring more cancellations than others"
    return f"the {field.replace('_', ' ')} on this booking is different from the usual one"


def render_explanations(toward, away, probability, threshold, flagged):
    """Show the reasons twice: once for the front desk, once for whoever reads the model."""
    st.subheader("Why the model says this")

    # ---- part one: for the people working the booking, no statistics needed ----
    st.markdown("#### For the front desk")
    st.markdown(f"**Put simply:** {plain_outcome(probability)}. These are the things moving that number.")

    left, right = st.columns(2)
    with left:
        st.markdown("**Reasons this guest might cancel**")
        if toward:
            for factor in toward:
                st.markdown(
                    f"- This guest might cancel the reservation because "
                    f"{plain_reason(factor['field'], factor['entered'], factor['typical'], factor['delta'])}. "
                    f"That adds about {point_count(factor['delta'])} to the chance."
                )
        else:
            st.markdown("- Nothing in this booking points to a cancellation.")

    with right:
        st.markdown("**Reasons this guest will probably keep it**")
        if away:
            for factor in away:
                st.markdown(
                    f"- This guest is less likely to cancel because "
                    f"{plain_reason(factor['field'], factor['entered'], factor['typical'], factor['delta'])}. "
                    f"That takes about {point_count(factor['delta'])} off the chance."
                )
        else:
            st.markdown("- Nothing in this booking points to the guest keeping it.")

    st.caption(
        "One point is one percent of chance. Each reason is weighed on its own, so the points do "
        "not add up to the total: the model looks at all of them together."
    )

    # ---- part two: for whoever has to justify the score ----
    st.markdown("#### For the analyst")
    st.write(
        "Every detail is measured the same way: the saved pipeline re-scores this booking with "
        "that one field set back to the typical value and everything else left as entered. The "
        "gap from the real score is that field's contribution, in percentage points."
    )

    rows = sorted(toward + away, key=lambda factor: factor["delta"], reverse=True)
    table = [
        "| Field | Entered | Typical | Effect on the score |",
        "| --- | --- | --- | --- |",
    ]
    for factor in rows:
        table.append(
            f"| `{factor['field']}` | {show_value(factor['entered'])} | "
            f"{show_value(factor['typical'])} | {factor['delta'] * 100:+.1f} pts |"
        )
    st.markdown(chr(10).join(table))

    st.caption(
        f"Model score {probability:.3f} against a {threshold:.2f} threshold "
        f"({'flagged' if flagged else 'not flagged'}). Histogram gradient boosting, the pipeline "
        "saved in models/. Contributions are one-at-a-time counterfactuals, so they do not add up "
        "to the score: the model weighs the fields together, and only differences of a full "
        "percentage point are listed."
    )


def main():
    st.set_page_config(page_title="Hotel booking cancellation predictor", page_icon="H", layout="wide")

    preprocessor, model, metadata = load_artifacts()

    for field, value in initial_state(metadata).items():
        st.session_state.setdefault(field, value)
    st.session_state.setdefault("preset_choice", DEFAULT_PRESET)

    apply_preset(metadata)
    st.session_state["country_options"] = options_with(
        st.session_state["country"], metadata["top_countries"]
    )

    st.title("Will this hotel booking be cancelled?")
    st.write(
        "A model trained on 69,576 historical bookings from a city hotel and a resort hotel "
        "estimates the chance that a new booking is cancelled, and explains which parts of "
        "the booking drive that estimate."
    )

    threshold = st.sidebar.slider(
        "Decision threshold",
        min_value=0.20,
        max_value=0.80,
        step=0.05,
        key="threshold",
        help="Lower it to catch more cancellations and accept more false alarms.",
    )

    st.sidebar.header("Booking details")
    booking = build_booking_from_form()

    probability = float(predict_probabilities(preprocessor, model, pd.DataFrame([booking]), metadata)[0])
    flagged = probability >= threshold

    render_result(probability, flagged, metadata, threshold)

    toward, away = explain_prediction(preprocessor, model, booking, metadata, probability)
    render_explanations(toward, away, probability, threshold, flagged)

    st.divider()
    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.subheader("What drives the model overall")
        importance = pd.DataFrame(metadata["feature_importances"]).set_index("feature")
        st.bar_chart(importance["importance"], height=320)
        st.caption("Drop in ROC-AUC when a column is shuffled, measured on held-out bookings.")

    with chart_right:
        st.subheader("How the model performs on unseen bookings")
        metrics = metadata["metrics"]
        st.write(
            f"Precision **{metrics['precision']:.2f}**, recall **{metrics['recall']:.2f}**, "
            f"F1 **{metrics['f1']:.2f}**, ROC-AUC **{metrics['roc_auc']:.2f}** on "
            f"{metadata['test_rows']:,} held-out bookings."
        )
        st.caption(
            "Precision: of the bookings the model flags, this share really cancel. "
            "Recall: of all the cancellations, this share is caught. "
            "The app uses a lower threshold than 0.5 so that fewer cancellations are missed."
        )

    with st.expander("About the model and the data"):
        st.write(
            "**Model:** histogram gradient boosting, chosen over logistic regression and a random "
            "forest by 3-fold cross-validated F1, then tuned with GridSearchCV over the learning "
            "rate and the maximum number of leaves per tree."
        )
        st.write(
            "**Data:** the Hotel Booking Demand dataset (Antonio, de Almeida and Nunes, 2019), "
            "119,390 bookings from a city hotel and a resort hotel, CC BY 4.0. After removing "
            "31,994 duplicate rows, impossible bookings and two columns that give the answer away, "
            "86,971 bookings remain and 20% of them are held out for the test."
        )
        st.write(
            "**Dates:** the model was trained on bookings from 2015 to 2018, and the app takes "
            "stays in 2026, 2027 and 2028. The calendar year is not one of the model's inputs, so "
            "the year does not change the score: the same booking scores the same in all three."
        )
        st.write(
            "**Columns the model uses:** " + ", ".join(metadata["model_input_columns"]) + "."
        )


if __name__ == "__main__":
    main()
