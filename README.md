# Hotel Booking Cancellation Prediction

Epsilon AI - Data Science final project by **Ahmed Ramy** ([@ZeroMaster9](https://github.com/ZeroMaster9)).

A city hotel and a resort hotel lose money every time a guest cancels. This project finds what
actually predicts a cancellation, builds a model that flags risky bookings, and serves that model
in a web app.

**Live app:** [Check the link here 🔗](https://epsilonai-5nm2undfgkmraqxk9vrous.streamlit.app/)

---

## Results

The final model is a histogram gradient-boosting classifier, tuned with `GridSearchCV`, scored on
17,395 bookings it never saw during training or tuning:

| Metric | At threshold 0.50 | At the app's operating threshold 0.40 |
| --- | --- | --- |
| Precision | 0.713 | 0.664 |
| Recall | 0.579 | 0.685 |
| F1 | 0.639 | 0.674 |
| ROC-AUC | 0.884 | 0.884 |

Precision of 0.71 means that of the bookings the model flags, about seven in ten really cancel.
The app uses a 0.40 threshold because a missed cancellation costs the hotel a room, while a false
alarm only costs a phone call.

Three algorithms were compared with 3-fold cross-validated F1: histogram gradient boosting (0.641),
random forest (0.589) and logistic regression (0.542). The boosted model won and was tuned.

## The app

The app takes one booking's details, returns the chance that it is cancelled, flags it against the
0.40 threshold, and explains the score twice. Once for the front desk: plain sentences that name
each reason and the points it adds or removes, for someone who works the bookings and knows nothing
about models. Once for the analyst: a table of field, value entered, typical value and effect on the
score, with the raw score and the threshold underneath.

Every reason is measured in percentage points by re-scoring the booking with that single detail set
back to a typical booking, so the explanation is produced by the same saved model and the same
transformers as the score itself. Four example customers are one click away in the sidebar.

The arrival year can be 2026, 2027 or 2028 as well as the 2015 to 2018 the data covers. The calendar
year is not one of the model's inputs, so a future stay is scored by the same model on the same
patterns, with nothing extrapolated and no year effect invented.

## The data

[Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) on Kaggle
(`jessemostipak`), from Antonio, de Almeida and Nunes (2019), *Hotel booking demand datasets*,
Data in Brief. Released under CC BY 4.0. The file is shipped unmodified in `data/hotel_bookings.csv`.

119,390 bookings and 32 columns, and none of it is clean:

* `reservation_status` and `reservation_status_date` are the answer written a second time, so they are dropped.
* 31,994 rows are exact duplicates of another row; after the leakage columns are removed, 32,252 are.
* `company` is empty for 94% of the rows, `agent` for 14%, `country` for 488 rows, `children` for 4.
* `children` is stored as a float, and `agent` and `company` are numeric IDs that are really categories.
* 180 bookings have zero guests and one has a negative price.
* `assigned_room_type` is only written at check-in, so it cannot exist at prediction time.

After cleaning, 86,971 bookings remain and 27.3% of them are cancellations. Every decision is
logged in the notebook with a before/after row count.

## What is in the notebook

`hotel_booking_cancellation_analysis.ipynb` runs top to bottom with no errors and is organised
around three questions:

1. Which booking behaviour separates a cancelled booking from a kept one?
2. Do the customer and the party matter as much as the booking itself?
3. Do price and season change the risk?

The analysis covers eight variables with univariate and bivariate views, eight kinds of plots
(histogram with KDE, box plot, violin plot, bar chart, horizontal bar chart, heat map, scatter plot,
line plot), chi-square tests with Cramer's V, Mann-Whitney U tests, and Spearman correlations.
Fifteen engineered columns are added, and feature selection combines a filter method (mutual
information) with an embedded method (random-forest importance) before comparing the reduced set
against the full set.

## Repository layout

```
hotel_booking_cancellation_analysis.ipynb   the whole analysis, executed
app.py                                      Streamlit app that serves the model
requirements.txt                            pinned dependencies
data/hotel_bookings.csv                     the raw dataset, exactly as published
models/preprocessor.joblib                  the fitted scaler and one-hot encoder
models/final_model.joblib                   the fitted classifier
models/model_metadata.json                  metrics, feature lists and the app defaults
figures/                                    the plots the notebook saves
```

## Run it locally

```bash
pip install -r requirements.txt

# the app
streamlit run app.py

# the analysis
jupyter notebook hotel_booking_cancellation_analysis.ipynb
```

The notebook takes about two minutes on a single core, writes the two model files into `models/`,
and needs no other input than the CSV in `data/`.
