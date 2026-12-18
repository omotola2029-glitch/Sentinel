
import json
import os

import gdown
import joblib
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Sentinel AML",
    layout="wide"
)

MODEL_PATH = "models/xgboost_model.pkl"
PREPROCESSOR_PATH = "models/preprocessor.pkl"

DRIVE_FILE_ID = "1AISQkoxWQhrd9wuPuL7PZjyIPXyEnPDX"
DEMO_DATA_PATH = "/tmp/sentinel_aml_demo.csv.gz"

MAX_ROWS = 200000
BATCH_SIZE = 10000

FEATURES = [
    "Amount Received",
    "Amount Paid",
    "Transaction Hour",
    "Transaction Day",
    "Payment Format",
    "Payment Currency",
    "Receiving Currency"
]

NUMERIC_FEATURES = [
    "Amount Received",
    "Amount Paid",
    "Transaction Hour",
    "Transaction Day"
]


@st.cache_resource
def load_models():
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessor


def download_demo_dataset():
    if not os.path.exists(DEMO_DATA_PATH):
        result = gdown.download(
            id=DRIVE_FILE_ID,
            output=DEMO_DATA_PATH,
            quiet=False
        )

        if result is None:
            raise RuntimeError("The demonstration dataset could not be downloaded.")

    return DEMO_DATA_PATH


def select_column(label, columns, key):
    options = ["Not available"] + list(columns)

    selected = st.selectbox(
        label,
        options,
        key=key
    )

    if selected == "Not available":
        return None

    return selected


def prepare_transactions(raw, mapping):
    prepared = pd.DataFrame(index=raw.index)

    prepared["Amount Received"] = pd.to_numeric(
        raw[mapping["Amount Received"]],
        errors="coerce"
    )

    prepared["Amount Paid"] = pd.to_numeric(
        raw[mapping["Amount Paid"]],
        errors="coerce"
    )

    prepared["Payment Format"] = (
        raw[mapping["Payment Format"]]
        .fillna("Unknown")
        .astype(str)
    )

    prepared["Payment Currency"] = (
        raw[mapping["Payment Currency"]]
        .fillna("Unknown")
        .astype(str)
    )

    prepared["Receiving Currency"] = (
        raw[mapping["Receiving Currency"]]
        .fillna("Unknown")
        .astype(str)
    )

    if mapping["Transaction Hour"]:
        prepared["Transaction Hour"] = pd.to_numeric(
            raw[mapping["Transaction Hour"]],
            errors="coerce"
        )
    elif mapping["Timestamp"]:
        timestamps = pd.to_datetime(
            raw[mapping["Timestamp"]],
            errors="coerce"
        )
        prepared["Transaction Hour"] = timestamps.dt.hour
    else:
        prepared["Transaction Hour"] = 0

    if mapping["Transaction Day"]:
        prepared["Transaction Day"] = pd.to_numeric(
            raw[mapping["Transaction Day"]],
            errors="coerce"
        )
    elif mapping["Timestamp"]:
        timestamps = pd.to_datetime(
            raw[mapping["Timestamp"]],
            errors="coerce"
        )
        prepared["Transaction Day"] = timestamps.dt.day
    else:
        prepared["Transaction Day"] = 0

    return prepared


def create_account_key(bank, account):
    bank = bank.fillna("Unknown").astype(str)
    account = account.fillna("Unknown").astype(str)

    return bank + "_" + account


def analyse_transactions(raw, prepared, model, preprocessor, threshold):
    valid_mask = prepared[NUMERIC_FEATURES].notna().all(axis=1)

    valid_raw = raw.loc[valid_mask].copy()
    valid_features = prepared.loc[valid_mask].copy()

    if valid_features.empty:
        raise ValueError(
            "No valid transactions remain after data preparation."
        )

    risk_scores = []

    for start in range(0, len(valid_features), BATCH_SIZE):
        end = start + BATCH_SIZE

        batch = valid_features.iloc[start:end]

        processed = preprocessor.transform(batch[FEATURES])

        probabilities = model.predict_proba(processed)[:, 1]

        risk_scores.extend(probabilities.tolist())

    results = valid_raw.copy()

    results["Risk Score"] = risk_scores

    results["Alert Status"] = (
        results["Risk Score"] >= threshold
    ).map({
        True: "Flagged",
        False: "Not flagged"
    })

    return results


def create_customer_profiles(results, mapping):
    sender_bank = mapping["From Bank"]
    sender_account = mapping["Sender Account"]
    receiver_bank = mapping["To Bank"]
    receiver_account = mapping["Receiver Account"]

    if not sender_account or not receiver_account:
        return pd.DataFrame()

    if sender_bank:
        results["Sender ID"] = create_account_key(
            results[sender_bank],
            results[sender_account]
        )
    else:
        results["Sender ID"] = results[sender_account].astype(str)

    if receiver_bank:
        results["Receiver ID"] = create_account_key(
            results[receiver_bank],
            results[receiver_account]
        )
    else:
        results["Receiver ID"] = results[receiver_account].astype(str)

    outgoing = results.groupby("Sender ID").size().rename(
        "Outgoing Transactions"
    )

    incoming = results.groupby("Receiver ID").size().rename(
        "Incoming Transactions"
    )

    profiles = pd.concat(
        [outgoing, incoming],
        axis=1
    ).fillna(0)

    profiles["Total Transactions"] = (
        profiles["Outgoing Transactions"] +
        profiles["Incoming Transactions"]
    )

    return profiles.sort_values(
        "Total Transactions",
        ascending=False
    )


def create_network_graph(alerts, mapping):
    sender_account = mapping["Sender Account"]
    receiver_account = mapping["Receiver Account"]

    if not sender_account or not receiver_account:
        return None, pd.DataFrame()

    connections = alerts.copy()

    connections["Sender"] = connections[sender_account].astype(str)
    connections["Receiver"] = connections[receiver_account].astype(str)

    if mapping["From Bank"]:
        connections["Sender"] = (
            connections[mapping["From Bank"]].astype(str)
            + "_"
            + connections["Sender"]
        )

    if mapping["To Bank"]:
        connections["Receiver"] = (
            connections[mapping["To Bank"]].astype(str)
            + "_"
            + connections["Receiver"]
        )

    connection_table = (
        connections.groupby(["Sender", "Receiver"])
        .size()
        .reset_index(name="Flagged Transactions")
        .sort_values("Flagged Transactions", ascending=False)
    )

    graph_data = connection_table.head(15)

    if graph_data.empty:
        return None, connection_table

    graph = ["digraph {"]
    graph.append("rankdir=LR;")
    graph.append('node [shape=box, style="rounded"];')

    for _, row in graph_data.iterrows():
        sender = json.dumps(str(row["Sender"]))
        receiver = json.dumps(str(row["Receiver"]))
        count = int(row["Flagged Transactions"])

        graph.append(
            f"{sender} -> {receiver} [label={json.dumps(str(count))}];"
        )

    graph.append("}")

    return "\n".join(graph), connection_table


def main():
    st.title("Sentinel AML")

    st.write(
        "An AML analytics platform for transaction monitoring, "
        "customer risk profiling and suspicious account connections."
    )

    if not os.path.exists(MODEL_PATH):
        st.error("The XGBoost model was not found in the models folder.")
        st.stop()

    if not os.path.exists(PREPROCESSOR_PATH):
        st.error("The model preprocessor was not found in the models folder.")
        st.stop()

    model, preprocessor = load_models()

    st.sidebar.header("Data")

    data_mode = st.sidebar.radio(
        "Choose a data source",
        [
            "Upload a dataset",
            "IBM demonstration dataset"
        ]
    )

    raw = None

    if data_mode == "Upload a dataset":
        uploaded_file = st.sidebar.file_uploader(
            "Upload transaction data",
            type=["csv", "gz"]
        )

        if uploaded_file is None:
            st.info(
                "Upload a CSV or compressed CSV file to begin."
            )
            st.stop()

        try:
            raw = pd.read_csv(
                uploaded_file,
                compression="infer",
                nrows=MAX_ROWS
            )
        except Exception as error:
            st.error(f"Unable to read the uploaded dataset: {error}")
            st.stop()

    else:
        st.info(
            "The demonstration dataset is downloaded from Google Drive. "
            "The application will load up to 200,000 rows for this session."
        )

        try:
            with st.spinner("Downloading the demonstration dataset..."):
                demo_path = download_demo_dataset()

            raw = pd.read_csv(
                demo_path,
                compression="gzip",
                nrows=MAX_ROWS
            )

        except Exception as error:
            st.error(f"Unable to load the demonstration dataset: {error}")
            st.stop()

    raw.columns = raw.columns.astype(str)

    if raw.empty:
        st.error("The selected dataset contains no records.")
        st.stop()

    st.sidebar.success(
        f"{len(raw):,} rows loaded"
    )

    st.sidebar.header("Column Mapping")

    st.write("### Match your dataset columns")

    st.write(
        "Select the columns that correspond to the transaction "
        "information required by the model. Column names do not "
        "have to match the IBM dataset."
    )

    columns = raw.columns.tolist()

    with st.expander("Configure dataset columns", expanded=True):
        col1, col2 = st.columns(2)

        with col1:
            amount_received = select_column(
                "Incoming transaction amount",
                columns,
                "amount_received"
            )

            amount_paid = select_column(
                "Outgoing transaction amount",
                columns,
                "amount_paid"
            )

            payment_format = select_column(
                "Payment method",
                columns,
                "payment_format"
            )

            payment_currency = select_column(
                "Payment currency",
                columns,
                "payment_currency"
            )

            receiving_currency = select_column(
                "Receiving currency",
                columns,
                "receiving_currency"
            )

        with col2:
            timestamp = select_column(
                "Transaction date or timestamp",
                columns,
                "timestamp"
            )

            transaction_hour = select_column(
                "Transaction hour (optional)",
                columns,
                "transaction_hour"
            )

            transaction_day = select_column(
                "Transaction day (optional)",
                columns,
                "transaction_day"
            )

            sender_account = select_column(
                "Sender account number",
                columns,
                "sender_account"
            )

            receiver_account = select_column(
                "Receiver account number",
                columns,
                "receiver_account"
            )

            from_bank = select_column(
                "Sender bank (optional)",
                columns,
                "from_bank"
            )

            to_bank = select_column(
                "Receiver bank (optional)",
                columns,
                "to_bank"
            )

    mapping = {
        "Amount Received": amount_received,
        "Amount Paid": amount_paid,
        "Payment Format": payment_format,
        "Payment Currency": payment_currency,
        "Receiving Currency": receiving_currency,
        "Timestamp": timestamp,
        "Transaction Hour": transaction_hour,
        "Transaction Day": transaction_day,
        "Sender Account": sender_account,
        "Receiver Account": receiver_account,
        "From Bank": from_bank,
        "To Bank": to_bank
    }

    required_mappings = [
        "Amount Received",
        "Amount Paid"
    ]

    missing_mappings = [
        name for name in required_mappings
        if mapping[name] is None
    ]

    if missing_mappings:
        st.warning(
            "Please map the following required fields: "
            + ", ".join(missing_mappings)
        )
        st.stop()

    missing_categories = [
        name for name in [
            "Payment Format",
            "Payment Currency",
            "Receiving Currency"
        ]
        if mapping[name] is None
    ]

    if missing_categories:
        st.warning(
            "Some categorical features are missing. "
            "They will be filled with 'Unknown'. "
            "Predictions may be less reliable."
        )

    if not transaction_hour and not transaction_day and not timestamp:
        st.warning(
            "No transaction time information was mapped. "
            "The model will use zero for both time features."
        )

    if (not transaction_hour or not transaction_day) and not timestamp:
        st.warning(
            "At least one time feature is unavailable. "
            "The missing feature will be set to zero."
        )

    if mapping["Payment Format"] is None:
        raw["Unknown Payment Format"] = "Unknown"
        mapping["Payment Format"] = "Unknown Payment Format"

    if mapping["Payment Currency"] is None:
        raw["Unknown Payment Currency"] = "Unknown"
        mapping["Payment Currency"] = "Unknown Payment Currency"

    if mapping["Receiving Currency"] is None:
        raw["Unknown Receiving Currency"] = "Unknown"
        mapping["Receiving Currency"] = "Unknown Receiving Currency"

    try:
        prepared = prepare_transactions(raw, mapping)
    except Exception as error:
        st.error(f"Unable to prepare the dataset: {error}")
        st.stop()

    threshold = st.sidebar.slider(
        "Alert threshold",
        min_value=0.50,
        max_value=0.999,
        value=0.99,
        step=0.001
    )

    st.sidebar.caption(
        "The threshold determines which transactions are flagged for review."
    )

    try:
        with st.spinner("Analysing transactions..."):
            results = analyse_transactions(
                raw,
                prepared,
                model,
                preprocessor,
                threshold
            )
    except Exception as error:
        st.error(f"Transaction analysis failed: {error}")
        st.stop()

    alerts = results[
        results["Alert Status"] == "Flagged"
    ].copy()

    profiles = create_customer_profiles(
        results,
        mapping
    )

    st.sidebar.divider()

    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Customer Profiling",
            "Transaction Monitoring",
            "Network Analysis",
            "Model Information"
        ]
    )

    if page == "Overview":
        st.header("Dashboard Overview")

        first, second, third = st.columns(3)

        first.metric(
            "Transactions Analysed",
            f"{len(results):,}"
        )

        second.metric(
            "Flagged Transactions",
            f"{len(alerts):,}"
        )

        third.metric(
            "Alert Rate",
            f"{len(alerts) / len(results) * 100:.2f}%"
        )

        st.subheader("Transaction Activity")

        if timestamp:
            dates = pd.to_datetime(
                results[timestamp],
                errors="coerce"
            ).dt.date

            daily = dates.value_counts().sort_index()

            st.line_chart(daily)

        st.subheader("Payment Method Distribution")

        if mapping["Payment Format"]:
            payment_counts = (
                results[mapping["Payment Format"]]
                .fillna("Unknown")
                .value_counts()
            )

            st.bar_chart(payment_counts)

        st.subheader("Highest Risk Transactions")

        if not alerts.empty:
            st.dataframe(
                alerts.nlargest(20, "Risk Score"),
                use_container_width=True
            )
        else:
            st.info("No transactions were flagged at this threshold.")

    elif page == "Customer Profiling":
        st.header("Customer Activity Profiling")

        if profiles.empty:
            st.warning(
                "Map both sender and receiver account columns "
                "to enable customer profiling."
            )
        else:
            st.write(
                "Accounts are ranked by their incoming and outgoing "
                "transaction activity. High activity alone does not "
                "establish suspicious behaviour."
            )

            st.metric(
                "Accounts Identified",
                f"{len(profiles):,}"
            )

            st.dataframe(
                profiles.head(1000),
                use_container_width=True
            )

    elif page == "Transaction Monitoring":
        st.header("Transaction Monitoring")

        if alerts.empty:
            st.info("No transactions were flagged at this threshold.")
        else:
            st.metric(
                "Transactions Requiring Review",
                f"{len(alerts):,}"
            )

            if mapping["Payment Format"]:
                payment_options = [
                    "All"
                ] + sorted(
                    alerts[mapping["Payment Format"]]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                selected_payment = st.selectbox(
                    "Filter by payment method",
                    payment_options
                )

                filtered = alerts.copy()

                if selected_payment != "All":
                    filtered = filtered[
                        filtered[mapping["Payment Format"]].astype(str)
                        == selected_payment
                    ]
            else:
                filtered = alerts.copy()

            st.dataframe(
                filtered.sort_values(
                    "Risk Score",
                    ascending=False
                ),
                use_container_width=True
            )

            csv_data = filtered.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download flagged transactions",
                data=csv_data,
                file_name="sentinel_aml_alerts.csv",
                mime="text/csv"
            )

    elif page == "Network Analysis":
        st.header("Suspicious Account Network")

        if alerts.empty:
            st.info(
                "No flagged transactions are available for network analysis."
            )
        elif not sender_account or not receiver_account:
            st.warning(
                "Map sender and receiver account columns "
                "to enable network analysis."
            )
        else:
            graph, connections = create_network_graph(
                alerts,
                mapping
            )

            st.subheader("Account Connections")

            st.write(
                "The graph displays the most frequent connections "
                "among flagged transactions. These connections "
                "are indicators for investigation, not proof of wrongdoing."
            )

            if graph:
                st.graphviz_chart(graph)

            st.subheader("Connection Details")

            st.dataframe(
                connections.head(100),
                use_container_width=True
            )

    elif page == "Model Information":
        st.header("Model Information")

        st.write(
            "Sentinel AML currently uses an XGBoost classifier "
            "trained on the IBM synthetic AML transaction dataset."
        )

        st.subheader("Original Evaluation Results")

        st.caption(
            "These metrics come from the original IBM dataset evaluation "
            "at a threshold of 0.99. They are not measurements of "
            "performance on newly uploaded datasets."
        )

        metrics = {
            "Precision": 0.6552,
            "Recall": 0.1469,
            "F1 Score": 0.2399,
            "PR-AUC": 0.2256,
            "ROC-AUC": 0.93
        }

        metric_columns = st.columns(5)

        for column, (name, value) in zip(
            metric_columns,
            metrics.items()
        ):
            column.metric(name, f"{value:.4f}")

        st.subheader("Original Confusion Matrix")

        matrix = pd.DataFrame(
            [
                [1014554, 80],
                [883, 152]
            ],
            index=[
                "Actual: Legitimate",
                "Actual: Laundering"
            ],
            columns=[
                "Predicted: Legitimate",
                "Predicted: Laundering"
            ]
        )

        st.dataframe(
            matrix,
            use_container_width=True
        )

        st.subheader("Model Limitations")

        st.write(
            "- The original training data is synthetic and does not represent actual bank records."
        )

        st.write(
            "- The original model has relatively low recall and misses many known laundering transactions."
        )

        st.write(
            "- New datasets may have different transaction patterns and distributions."
        )

        st.write(
            "- Predictions on new datasets require separate validation."
        )

        st.write(
            "- Transaction amounts in different currencies must not be compared without appropriate conversion."
        )

        st.write(
            "- A flagged transaction is an alert for human investigation, not proof of criminal activity."
        )

        st.write(
            "- The system does not automatically determine whether a suspicious transaction should be reported."
        )

    st.sidebar.divider()

    st.sidebar.caption(
        "Sentinel AML | Analytical decision-support prototype"
    )


if __name__ == "__main__":
    main()
