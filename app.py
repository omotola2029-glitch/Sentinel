
import os
import io
import joblib
import pandas as pd
import streamlit as st

from scipy.sparse import load_npz


st.set_page_config(
    page_title="Sentinel AML",
    layout="wide"
)

st.title("Sentinel AML")
st.subheader("Anti-Money Laundering Analytics and Transaction Monitoring")

st.write(
    "A machine learning-based system for customer activity analysis, "
    "transaction monitoring and suspicious account network identification."
)


MODEL_PATH = "models/xgboost_model.pkl"
PREPROCESSOR_PATH = "models/preprocessor.pkl"
DATA_PATH = "data/processed/sentinel_aml_processed.csv.gz"

FEATURES = [
    "Amount Received",
    "Amount Paid",
    "Transaction Hour",
    "Transaction Day",
    "Payment Format",
    "Payment Currency",
    "Receiving Currency"
]

THRESHOLD = 0.99


@st.cache_resource
def load_model(model_bytes):
    return joblib.load(io.BytesIO(model_bytes))


@st.cache_resource
def load_preprocessor(preprocessor_bytes):
    return joblib.load(io.BytesIO(preprocessor_bytes))


@st.cache_data
def load_transactions(data_bytes):
    data = pd.read_csv(
        io.BytesIO(data_bytes),
        compression="gzip"
    )

    data["Timestamp"] = pd.to_datetime(
        data["Timestamp"],
        errors="coerce"
    )

    return data


st.sidebar.header("Data and model files")

data_file = st.sidebar.file_uploader(
    "Upload processed transaction data",
    type=["gz"]
)

model_file = st.sidebar.file_uploader(
    "Upload trained XGBoost model",
    type=["pkl"]
)

preprocessor_file = st.sidebar.file_uploader(
    "Upload fitted preprocessor",
    type=["pkl"]
)

st.sidebar.divider()

threshold = st.sidebar.slider(
    "Alert threshold",
    min_value=0.50,
    max_value=0.99,
    value=THRESHOLD,
    step=0.01
)


model_bytes = None
preprocessor_bytes = None

if model_file is not None:
    model_bytes = model_file.getvalue()
elif os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as file:
        model_bytes = file.read()

if preprocessor_file is not None:
    preprocessor_bytes = preprocessor_file.getvalue()
elif os.path.exists(PREPROCESSOR_PATH):
    with open(PREPROCESSOR_PATH, "rb") as file:
        preprocessor_bytes = file.read()

if model_bytes is None or preprocessor_bytes is None:
    st.info(
        "Upload your trained XGBoost model and fitted preprocessor "
        "using the sidebar to continue."
    )
    st.stop()

try:
    model = load_model(model_bytes)
    preprocessor = load_preprocessor(preprocessor_bytes)

except Exception as error:
    st.error(f"Unable to load model files: {error}")
    st.stop()


if data_file is not None:
    data_bytes = data_file.getvalue()
elif os.path.exists(DATA_PATH):
    with open(DATA_PATH, "rb") as file:
        data_bytes = file.read()
else:
    data_bytes = None

if data_bytes is None:
    st.info(
        "Upload the processed transaction dataset "
        "to begin exploring the dashboard."
    )
    st.stop()

try:
    transactions = load_transactions(data_bytes)

except Exception as error:
    st.error(f"Unable to load transaction data: {error}")
    st.stop()


required_columns = [
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account.1",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Transaction Hour",
    "Transaction Day"
]

missing_columns = [
    column for column in required_columns
    if column not in transactions.columns
]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()


transactions = transactions.copy()

for column in [
    "Amount Received",
    "Amount Paid",
    "Transaction Hour",
    "Transaction Day"
]:
    transactions[column] = pd.to_numeric(
        transactions[column],
        errors="coerce"
    )

transactions = transactions.dropna(
    subset=FEATURES
).copy()

transactions["Sender"] = (
    transactions["From Bank"].astype(str)
    + "_"
    + transactions["Account"].astype(str)
)

transactions["Receiver"] = (
    transactions["To Bank"].astype(str)
    + "_"
    + transactions["Account.1"].astype(str)
)


@st.cache_data
def predict_transactions(data_bytes, model_bytes, preprocessor_bytes, selected_threshold):
    data = pd.read_csv(
        io.BytesIO(data_bytes),
        compression="gzip"
    )

    data["Timestamp"] = pd.to_datetime(
        data["Timestamp"],
        errors="coerce"
    )

    for column in [
        "Amount Received",
        "Amount Paid",
        "Transaction Hour",
        "Transaction Day"
    ]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.dropna(subset=FEATURES).copy()

    model = joblib.load(io.BytesIO(model_bytes))
    preprocessor = joblib.load(io.BytesIO(preprocessor_bytes))

    probabilities = []

    batch_size = 50000

    for start in range(0, len(data), batch_size):
        batch = data.iloc[start:start + batch_size]

        X_batch = batch[FEATURES]

        X_processed = preprocessor.transform(X_batch)

        batch_probabilities = model.predict_proba(
            X_processed
        )[:, 1]

        probabilities.extend(batch_probabilities)

    data["Risk Score"] = probabilities

    data["Alert"] = (
        data["Risk Score"] >= selected_threshold
    )

    data["Alert Status"] = data["Alert"].map({
        True: "Flagged for review",
        False: "Not flagged"
    })

    return data


with st.spinner("Analysing transaction activity..."):
    try:
        predicted_data = predict_transactions(
            data_bytes,
            model_bytes,
            preprocessor_bytes,
            threshold
        )

    except Exception as error:
        st.error(f"Transaction analysis failed: {error}")
        st.stop()


page = st.sidebar.radio(
    "Dashboard navigation",
    [
        "Overview",
        "Customer profiling",
        "Transaction monitoring",
        "Network analysis",
        "Model information"
    ]
)


if page == "Overview":

    st.header("Overview")

    total_transactions = len(predicted_data)

    total_accounts = pd.concat([
        predicted_data["Sender"],
        predicted_data["Receiver"]
    ]).nunique()

    flagged = predicted_data[
        predicted_data["Alert"]
    ]

    total_flagged = len(flagged)

    flag_rate = (
        total_flagged / total_transactions * 100
        if total_transactions else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Transactions analysed",
        f"{total_transactions:,}"
    )

    col2.metric(
        "Accounts identified",
        f"{total_accounts:,}"
    )

    col3.metric(
        "Transactions flagged",
        f"{total_flagged:,}"
    )

    col4.metric(
        "Flag rate",
        f"{flag_rate:.2f}%"
    )

    st.divider()

    st.subheader("Transaction activity")

    daily_activity = (
        predicted_data.dropna(subset=["Timestamp"])
        .groupby(predicted_data["Timestamp"].dt.date)
        .size()
    )

    st.line_chart(
        daily_activity,
        x_label="Date",
        y_label="Number of transactions"
    )

    st.subheader("Payment format distribution")

    payment_distribution = (
        predicted_data["Payment Format"].value_counts()
    )

    st.bar_chart(payment_distribution)

    st.subheader("Flagged transactions")

    st.dataframe(
        flagged[
            [
                "Timestamp",
                "From Bank",
                "Account",
                "To Bank",
                "Account.1",
                "Amount Received",
                "Receiving Currency",
                "Risk Score"
            ]
        ].head(20),
        hide_index=True
    )


elif page == "Customer profiling":

    st.header("Customer profiling")

    st.write(
        "Examine account activity through incoming and outgoing "
        "transaction patterns."
    )

    outgoing = (
        predicted_data.groupby("Sender")
        .size()
        .reset_index(name="Outgoing Transactions")
        .rename(columns={"Sender": "Account"})
    )

    incoming = (
        predicted_data.groupby("Receiver")
        .size()
        .reset_index(name="Incoming Transactions")
        .rename(columns={"Receiver": "Account"})
    )

    customer_profiles = outgoing.merge(
        incoming,
        on="Account",
        how="outer"
    ).fillna(0)

    customer_profiles["Total Transactions"] = (
        customer_profiles["Outgoing Transactions"]
        + customer_profiles["Incoming Transactions"]
    )

    customer_profiles = customer_profiles.sort_values(
        "Total Transactions",
        ascending=False
    )

    search_account = st.text_input("Search account")

    if search_account:
        customer_profiles = customer_profiles[
            customer_profiles["Account"].str.contains(
                search_account,
                case=False,
                na=False
            )
        ]

    st.dataframe(
        customer_profiles.head(100),
        hide_index=True
    )

    st.subheader("Most active accounts")

    st.bar_chart(
        customer_profiles.head(10).set_index("Account")[
            "Total Transactions"
        ]
    )

    st.caption(
        "High transaction activity is not automatically suspicious. "
        "These figures are behavioural indicators for further review."
    )


elif page == "Transaction monitoring":

    st.header("Transaction monitoring")

    flagged = predicted_data[
        predicted_data["Alert"]
    ].copy()

    col1, col2 = st.columns(2)

    col1.metric(
        "Flagged transactions",
        f"{len(flagged):,}"
    )

    col2.metric(
        "Alert threshold",
        f"{threshold:.2f}"
    )

    st.subheader("Filter flagged transactions")

    if not flagged.empty:

        payment_formats = sorted(
            flagged["Payment Format"].dropna().unique()
        )

        selected_formats = st.multiselect(
            "Payment format",
            payment_formats,
            default=payment_formats
        )

        filtered_alerts = flagged[
            flagged["Payment Format"].isin(selected_formats)
        ]

        st.dataframe(
            filtered_alerts[
                [
                    "Timestamp",
                    "From Bank",
                    "Account",
                    "To Bank",
                    "Account.1",
                    "Amount Received",
                    "Receiving Currency",
                    "Payment Format",
                    "Risk Score",
                    "Alert Status"
                ]
            ].sort_values(
                "Risk Score",
                ascending=False
            ),
            hide_index=True
        )

        download_data = filtered_alerts.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download flagged transactions",
            data=download_data,
            file_name="sentinel_aml_alerts.csv",
            mime="text/csv"
        )

    else:
        st.info(
            "No transactions met the selected alert threshold."
        )

    st.caption(
        "A flagged transaction is a model-generated alert, "
        "not confirmation of money laundering."
    )


elif page == "Network analysis":

    st.header("Network analysis")

    st.write(
        "Explore connections between accounts involved in flagged transactions."
    )

    network_data = predicted_data[
        predicted_data["Alert"]
    ].copy()

    if not network_data.empty:

        account_connections = (
            network_data.groupby(["Sender", "Receiver"])
            .size()
            .reset_index(name="Flagged Transactions")
            .sort_values(
                "Flagged Transactions",
                ascending=False
            )
        )

        st.subheader("Flagged account connections")

        st.dataframe(
            account_connections.head(50),
            hide_index=True
        )

        sender_counts = (
            network_data["Sender"]
            .value_counts()
            .rename("Outgoing flagged transactions")
        )

        receiver_counts = (
            network_data["Receiver"]
            .value_counts()
            .rename("Incoming flagged transactions")
        )

        network_summary = pd.concat(
            [sender_counts, receiver_counts],
            axis=1
        ).fillna(0)

        network_summary["Total flagged transactions"] = (
            network_summary["Outgoing flagged transactions"]
            + network_summary["Incoming flagged transactions"]
        )

        network_summary = network_summary.sort_values(
            "Total flagged transactions",
            ascending=False
        )

        st.subheader("Accounts appearing most frequently in alerts")

        st.dataframe(
            network_summary.head(30),
            hide_index=True
        )

    else:
        st.info(
            "No flagged transactions are currently available for network analysis."
        )

    st.caption(
        "Repeated account connections are indicators for further investigation. "
        "They do not establish criminal relationships."
    )


elif page == "Model information":

    st.header("Model information")

    st.write(
        "Sentinel AML uses an XGBoost classification model trained "
        "on the IBM synthetic AML transaction dataset."
    )

    st.subheader("Evaluation results")

    evaluation_metrics = pd.DataFrame({
        "Metric": [
            "Precision",
            "Recall",
            "F1-score",
            "PR-AUC",
            "ROC-AUC"
        ],
        "Value": [
            0.6552,
            0.1469,
            0.2399,
            0.2256,
            0.93
        ]
    })

    st.dataframe(
        evaluation_metrics,
        hide_index=True
    )

    st.subheader("Confusion matrix")

    confusion_results = pd.DataFrame(
        [
            [1014554, 80],
            [883, 152]
        ],
        index=[
            "Actual legitimate",
            "Actual laundering"
        ],
        columns=[
            "Predicted legitimate",
            "Predicted laundering"
        ]
    )

    st.dataframe(confusion_results)

    st.subheader("Model configuration")

    st.write("Algorithm: XGBoost Classifier")
    st.write("Number of input features:", len(FEATURES))
    st.write("Evaluation threshold: 0.99")
    st.write("Training approach: Imbalanced classification")
    st.write("Evaluation approach: Reused stratified holdout")

    st.subheader("Limitations")

    st.markdown("""
    - The dataset is synthetic and does not represent actual bank customers.
    - The model uses transaction behaviour rather than complete KYC information.
    - The selected threshold prioritises precision over recall.
    - Some suspicious transactions may not be detected.
    - Transaction amounts are not converted into a common currency.
    - Model alerts require human review and do not establish financial crime.
    """)

    st.caption(
        "The displayed evaluation metrics are from the recorded test evaluation. "
        "Changing the dashboard threshold does not recalculate these metrics."
    )


st.divider()

st.caption(
    "Sentinel AML | Machine learning-assisted financial crime monitoring"
)
