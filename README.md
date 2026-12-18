Sentinel AML

An Intelligent Customer Risk Profiling, Transaction Monitoring and Suspicious Network Detection System

Overview

Sentinel AML is a machine learning-based financial crime analytics project designed to support the identification and investigation of potentially suspicious financial transactions.

The project combines machine learning, customer behavioural analysis and graph-based network analysis to help identify unusual transaction patterns and relationships that may warrant further investigation.

It was developed using the IBM Transactions for Anti-Money Laundering synthetic dataset, with applications inspired by the challenges of digital banking and financial crime monitoring.

Key Features

- Transaction Monitoring: Scores transactions using a trained XGBoost classification model to identify potentially suspicious activity.
- Customer Risk Profiling: Examines transaction behaviour and activity patterns to support customer-level risk assessment.
- Suspicious Network Detection: Uses graph-based analysis to explore relationships between accounts involved in flagged transactions.
- Interactive Dashboard: Provides an interface for exploring transaction results, customer profiles and suspicious connections.
- CSV Upload: Allows users to upload compatible transaction datasets for exploratory analysis and scoring.

Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Joblib
- Streamlit
- Graphviz

Model Development

The project uses an XGBoost classification model trained on engineered transaction features, including:

- Transaction amounts
- Transaction hour and day
- Payment format
- Payment currency
- Receiving currency

The dataset contains a highly imbalanced target variable, with laundering transactions representing approximately 0.102% of the records.

To address this imbalance, the training process used a sampled dataset containing legitimate transactions alongside the available laundering examples.

Model Evaluation

At the selected classification threshold of 0.99, the model achieved:

Metric| Result
Precision| 65.52%
Recall| 14.69%
F1-score| 23.99%
PR-AUC| 22.56%
ROC-AUC| Approximately 93%

The high classification threshold prioritises precision over recall. However, the model misses a substantial proportion of known laundering transactions. This is an important limitation and an area for further improvement.

Important Considerations

- The dataset is synthetic and does not represent actual bank customer records.
- The model was trained on the IBM dataset. Predictions on other uploaded datasets are experimental and require independent validation.
- Transaction amounts in different currencies should not be compared directly without appropriate currency conversion.
- The available dataset does not contain comprehensive KYC information. Customer risk profiles are therefore based on transaction behaviour rather than complete customer circumstances.
- A flagged transaction or account is not proof of money laundering. Results should support human investigation, not replace it.

Running the Application Locally

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL
cd Sentinel_AML

Install the dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py

Project Structure

Sentinel_AML/
├── app.py
├── requirements.txt
└── models/
    ├── README.md
    ├── xgboost_model.pkl
    └── preprocessor.pkl

Future Improvements

- Improve detection of previously unseen suspicious transaction patterns.
- Evaluate model performance on independent datasets.
- Incorporate richer customer and KYC information where available.
- Expand network analysis to identify more complex transaction relationships.
- Explore batch processing and near-real-time transaction monitoring.

Disclaimer

Sentinel AML is an educational and portfolio project. It is not a certified anti-money laundering compliance system and should not be used as the sole basis for financial crime decisions.
