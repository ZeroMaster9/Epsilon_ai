"""Streamlit app for the hotel booking cancellation model.

The app loads the transformers and the classifier that the notebook saved, turns the
form on the left into one booking row, and returns the probability that the booking
will be cancelled.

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


def predict_cancellation(preprocessor, model, booking, metadata, threshold):
    """Score one booking and return (probability, flagged)."""
    booking_frame = pd.DataFrame([booking])
    engineered = engineer_features(booking_frame, metadata["top_countries"])
    model_input = engineered.reindex(columns=metadata["model_input_columns"], fill_value=0)
    probability = float(model.predict_proba(preprocessor.transform(model_input))[0, 1])
    return probability, probability >= threshold


def build_booking_from_form(defaults):
    """Read the form and return one complete booking row.

    The row starts from the dataset defaults in the metadata so every column the
    notebook used exists, then the form overwrites the fields the visitor controls.
    """
    booking = dict(defaults)

    left, right = st.columns(2)

    with left:
        st.subheader("The stay")
        booking["hotel"] = st.selectbox("Hotel", ["City Hotel", "Resort Hotel"])
        booking["lead_time"] = st.slider("Lead time (days between booking and arrival)", 0, 737, 60, 1)
        booking["arrival_date_month"] = st.selectbox("Arrival month", MONTH_ORDER, index=7)
        booking["arrival_date_year"] = st.selectbox("Arrival year", [2015, 2016, 2017], index=1)
        booking["arrival_date_day_of_month"] = st.slider("Arrival day of month", 1, 31, 15)
        booking["stays_in_weekend_nights"] = st.slider("Weekend nights", 0, 10, 1)
        booking["stays_in_week_nights"] = st.slider("Week nights", 0, 30, 2)
        booking["adults"] = st.slider("Adults", 0, 6, 2)
        booking["children"] = st.slider("Children", 0, 4, 0)
        booking["babies"] = st.slider("Babies", 0, 3, 0)

    with right:
        st.subheader("The booking")
        booking["market_segment"] = st.selectbox("Market segment", MARKET_SEGMENTS)
        booking["distribution_channel"] = st.selectbox("Distribution channel", DISTRIBUTION_CHANNELS, index=0)
        booking["deposit_type"] = st.selectbox("Deposit type", DEPOSIT_TYPES)
        booking["customer_type"] = st.selectbox("Customer type", CUSTOMER_TYPES)
        booking["reserved_room_type"] = st.selectbox("Reserved room type", ROOM_TYPES)
        booking["meal"] = st.selectbox("Meal plan", MEALS)
        booking["country"] = st.selectbox(
            "Country of origin", list(defaults.get("country_choices", [])) or ["PRT", "GBR", "ESP", "FRA", "DEU"]
        )
        booking["adr"] = st.slider("Average daily rate (ADR)", 0.0, 600.0, 100.0, 5.0)
        booking["total_of_special_requests"] = st.slider("Special requests", 0, 5, 1)
        booking["booking_changes"] = st.slider("Booking changes", 0, 10, 0)
        booking["previous_cancellations"] = st.slider("Previous cancellations", 0, 10, 0)
        booking["previous_bookings_not_canceled"] = st.slider("Previous stays not cancelled", 0, 20, 0)
        booking["days_in_waiting_list"] = st.slider("Days on the waiting list", 0, 200, 0)
        booking["required_car_parking_spaces"] = st.slider("Parking spaces required", 0, 3, 0)
        booking["is_repeated_guest"] = int(st.checkbox("Repeat guest", value=False))
        booking["agent"] = "TravelAgent" if st.checkbox("Booked through a travel agent", value=False) else "NoAgent"

    return booking


def render_result(probability, flagged, metadata, threshold):
    """Show the score, the verdict and the metrics the model was measured on."""
    left, right = st.columns([1, 1.3])

    with left:
        st.metric("Chance this booking cancels", f"{probability:.1%}")
        if flagged:
            st.error(
                f"Flagged as a likely cancellation at a {threshold:.0%} threshold. "
                "Worth a confirmation call, a retention offer or a careful overbooking decision."
            )
        else:
            st.success(
                f"Below the {threshold:.0%} threshold. No action needed on this booking."
            )
        st.progress(min(max(probability, 0.0), 1.0))

    with right:
        metrics = metadata["metrics"]
        st.subheader("How the model performs on unseen bookings")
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


def main():
    st.set_page_config(page_title="Hotel booking cancellation predictor", page_icon="H", layout="wide")

    preprocessor, model, metadata = load_artifacts()

    st.title("Will this hotel booking be cancelled?")
    st.write(
        "A model trained on 69,576 historical bookings from a city hotel and a resort hotel "
        "estimates the chance that a new booking is cancelled. Fill in the booking on the left; "
        "the score updates as you change it."
    )

    defaults = dict(metadata["app_defaults"])
    defaults["country_choices"] = metadata["top_countries"]

    threshold = st.sidebar.slider(
        "Decision threshold",
        min_value=0.20,
        max_value=0.80,
        value=float(metadata["threshold"]),
        step=0.05,
        help="Lower it to catch more cancellations and accept more false alarms.",
    )

    st.sidebar.header("Booking details")
    booking = build_booking_from_form(defaults)

    probability, flagged = predict_cancellation(preprocessor, model, booking, metadata, threshold)
    render_result(probability, flagged, metadata, threshold)

    st.divider()
    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.subheader("What drives the prediction")
        importance = pd.DataFrame(metadata["feature_importances"]).set_index("feature")
        st.bar_chart(importance["importance"], height=320)
        st.caption("Drop in ROC-AUC when a column is shuffled, measured on held-out bookings.")

    with chart_right:
        st.subheader("The booking being scored")
        summary = {
            "Hotel": str(booking["hotel"]),
            "Lead time": f"{booking['lead_time']} days",
            "Arrival": f"{booking['arrival_date_month']} {booking['arrival_date_year']}",
            "Nights": str(booking["stays_in_weekend_nights"] + booking["stays_in_week_nights"]),
            "Guests": str(booking["adults"] + booking["children"] + booking["babies"]),
            "ADR": f"{booking['adr']:.2f}",
            "Deposit": str(booking["deposit_type"]),
            "Segment": str(booking["market_segment"]),
        }
        st.table(pd.DataFrame({"field": list(summary), "value": list(summary.values())}))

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
            "**Columns the model uses:** " + ", ".join(metadata["model_input_columns"]) + "."
        )


if __name__ == "__main__":
    main()
