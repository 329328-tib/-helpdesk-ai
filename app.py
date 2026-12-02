from pathlib import Path

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# -----------------------------------
# 1. APP CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 HelpDesk AI")

st.write(
    "HelpDesk AI is a beginner-friendly artificial intelligence "
    "application that reads support requests and predicts whether "
    "they belong to Technology, Billing, or Account Access."
)

st.divider()


# -----------------------------------
# 2. LOAD THE DATASET
# -----------------------------------

DATA_PATH = Path(__file__).parent / "tickets.csv"


if not DATA_PATH.exists():
    st.error(
        "The tickets.csv file could not be found. "
        "Please place tickets.csv in the same folder as app.py."
    )
    st.stop()


try:
    csv_contents = DATA_PATH.read_bytes()
    data = pd.read_csv(DATA_PATH)

except (OSError, pd.errors.ParserError, UnicodeDecodeError):
    st.error(
        "There was a problem reading tickets.csv. "
        "Please check that the file contains valid CSV data."
    )
    st.stop()


# -----------------------------------
# 3. VALIDATE THE DATASET
# -----------------------------------

required_columns = {"request", "category"}

expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}


if not required_columns.issubset(data.columns):
    st.error(
        "Invalid dataset: tickets.csv must contain "
        "the columns 'request' and 'category'."
    )
    st.stop()


if data[list(required_columns)].isna().any().any():
    st.error(
        "Invalid dataset: requests and categories "
        "cannot contain missing values."
    )
    st.stop()


data["request"] = data["request"].astype(str).str.strip()
data["category"] = data["category"].astype(str).str.strip()


if (
    data["request"].eq("").any()
    or data["category"].eq("").any()
):
    st.error(
        "Invalid dataset: requests and categories "
        "cannot contain blank values."
    )
    st.stop()


if len(data) != 90:
    st.error(
        f"Invalid dataset: expected exactly 90 requests, "
        f"but found {len(data)}."
    )
    st.stop()


actual_counts = data["category"].value_counts().to_dict()

if actual_counts != expected_counts:
    st.error(
        "Invalid dataset: the file must contain exactly "
        "30 Technology, 30 Billing, and 30 Account Access requests."
    )
    st.stop()


# -----------------------------------
# 4. TRAIN AND EVALUATE THE AI MODEL
# -----------------------------------

@st.cache_data
def train_and_evaluate(csv_data):

    from io import BytesIO

    df = pd.read_csv(BytesIO(csv_data))

    X = df["request"]
    y = df["category"]

    # Split the data into training and testing sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create a machine learning pipeline.
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english"
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    # Train using training data only.
    model.fit(X_train, y_train)

    # Evaluate using testing data.
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test), df["category"].value_counts().to_dict()


model, accuracy, test_size, category_counts = train_and_evaluate(
    csv_contents
)


# -----------------------------------
# 5. DATASET AND MODEL INFORMATION
# -----------------------------------

st.header("📊 Dataset Overview")

st.write("Your AI model is trained using 90 fictional support requests.")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Technology", category_counts["Technology"])

with col2:
    st.metric("Billing", category_counts["Billing"])

with col3:
    st.metric("Account Access", category_counts["Account Access"])


st.subheader("Model Performance")

col4, col5 = st.columns(2)

with col4:
    st.metric("Test Accuracy", f"{accuracy:.1%}")

with col5:
    st.metric("Test Examples", test_size)

st.caption(
    "Accuracy measures performance on fictional test data, "
    "not confidence in an individual prediction."
)

st.divider()


# -----------------------------------
# 6. REQUEST CLASSIFICATION
# -----------------------------------

st.header("🔎 Classify a Support Request")

st.write(
    "Enter a support request below. The AI model will "
    "predict which support category best matches the request."
)

user_request = st.text_area(
    "Enter your support request:",
    height=180,
    placeholder="Example: My computer keeps freezing whenever I open applications..."
)

if st.button("Classify Request", use_container_width=True):

    if not user_request.strip():

        st.warning(
            "Please enter a support request before clicking classify."
        )

    else:

        prediction = model.predict([user_request.strip()])[0]

        st.subheader("Predicted Category")

        if prediction == "Technology":
            st.success("💻 Technology")

        elif prediction == "Billing":
            st.success("💳 Billing")

        elif prediction == "Account Access":
            st.success("🔐 Account Access")


# -----------------------------------
# 7. EXAMPLE SUPPORT REQUESTS
# -----------------------------------

st.divider()

st.header("💡 Example Support Requests")

st.write("Try entering one of these requests into the classifier.")

st.markdown("""
**Example 1 – Technology**

My laptop keeps freezing whenever I open multiple applications.

**Example 2 – Billing**

I was charged twice for my monthly subscription.

**Example 3 – Account Access**

I forgot my password and cannot sign into my account.
""")


# -----------------------------------
# 8. HOW IT WORKS
# -----------------------------------

st.divider()

st.header("⚙️ How It Works")

st.markdown("""
**1. Dataset**

The application loads 90 fictional support requests from tickets.csv.

**2. Data Processing**

TF-IDF converts written requests into numerical features that the AI model can understand.

**3. Model Training**

Logistic Regression learns patterns from the training examples.

**4. Testing**

The application evaluates its model using a separate 20% testing dataset.

**5. Prediction**

When someone enters a support request, the trained model predicts one of three categories:

- Technology
- Billing
- Account Access
""")


# -----------------------------------
# 9. CLASSROOM DISCLAIMER
# -----------------------------------

st.divider()

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may still receive a category."
)