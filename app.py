import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")
genres = joblib.load("genres.pkl")
languages = ["en", "fr", "es", "ja", "zh", "other"]

st.title("Movie Revenue Prediction")

budget = st.number_input("Budget (USD)", min_value=1000, value=50000000, step=1000000)
runtime = st.number_input("Runtime (minutes)", min_value=30, max_value=300, value=110)
vote_average = st.slider("Vote average", 0.0, 10.0, 6.5, 0.1)
year = st.number_input("Release year", min_value=1950, max_value=2030, value=2016)
month = st.slider("Release month", 1, 12, 6)
n_genres = st.slider("Number of genres", 1, 6, 2)
main_genre = st.selectbox("Main genre", genres)
language = st.selectbox("Original language", languages)

if st.button("Predict"):
    row = pd.DataFrame(0, index=[0], columns=columns)
    row["log_budget"] = np.log1p(budget)
    row["runtime"] = runtime
    row["vote_average"] = vote_average
    row["year"] = year
    row["month"] = month
    row["n_genres"] = n_genres
    for name in ["main_genre_" + main_genre, "original_language_" + language]:
        if name in row.columns:
            row[name] = 1
    prediction = np.expm1(model.predict(row)[0])
    st.success("Predicted revenue: $" + format(int(prediction), ","))
