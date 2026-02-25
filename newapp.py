import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, r2_score, mean_squared_error
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="ML Training App", page_icon="🤖", layout="wide")

st.title("🤖 Machine Learning Model Trainer")

# ===============================
# 1️⃣ DATASET
# ===============================
st.header("1️⃣ Upload Dataset")
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # ===============================
    # 2️⃣ PROBLEM TYPE
    # ===============================
    st.header("2️⃣ Select Problem Type")
    problem_type = st.radio(
        "Choose Type",
        ["Classification", "Regression"],
        horizontal=True
    )

    # ===============================
    # 3️⃣ TARGET VARIABLE
    # ===============================
    st.header("3️⃣ Select Target Variable")
    target = st.selectbox("Target Column", df.columns)

    # ===============================
    # 4️⃣ FEATURE SELECTION
    # ===============================
    st.header("4️⃣ Select Feature Columns")
    feature_columns = st.multiselect(
        "Feature Columns",
        [col for col in df.columns if col != target]
    )

    # ===============================
    # 5️⃣ TRAIN TEST SPLIT
    # ===============================
    st.header("5️⃣ Train-Test Split")
    test_size = st.slider("Test Size (%)", 10, 50, 20) / 100

    if st.button("🚀 Train Model"):

        if len(feature_columns) == 0:
            st.error("Please select at least one feature column.")
        else:
            try:
                X = df[feature_columns]
                y = df[target]

                # Encode categorical target if classification
                if problem_type == "Classification":
                    if y.dtype == "object":
                        le = LabelEncoder()
                        y = le.fit_transform(y)

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=1
                )

                # ===============================
                # MODEL SELECTION
                # ===============================
                if problem_type == "Classification":
                    model = GaussianNB()
                else:
                    model = LinearRegression()

                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                # ===============================
                # OUTPUT
                # ===============================
                st.header("6️⃣ Model Performance")

                if problem_type == "Classification":

                    acc = accuracy_score(y_test, y_pred)

                    col1, col2 = st.columns(2)
                    col1.metric("Accuracy Score", f"{acc:.4f}")
                    col2.metric("Test Size", f"{int(test_size*100)}%")

                    st.subheader("Confusion Matrix")

                    cm = confusion_matrix(y_test, y_pred)

                    fig, ax = plt.subplots()
                    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
                    disp.plot(ax=ax)
                    st.pyplot(fig)

                else:
                    r2 = r2_score(y_test, y_pred)
                    mse = mean_squared_error(y_test, y_pred)

                    col1, col2 = st.columns(2)
                    col1.metric("R² Score", f"{r2:.4f}")
                    col2.metric("MSE", f"{mse:.4f}")

            except Exception as e:
                st.error(f"Error: {e}")

else:
    st.info("Please upload a dataset to begin.")