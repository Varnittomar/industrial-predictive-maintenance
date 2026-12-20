# Industrial Predictive Maintenance & Failure Analysis

## Overview

Industrial Predictive Maintenance is a machine learning project designed to demonstrate how industrial sensor data can be used to identify potential machine failures.

The project includes data generation, preprocessing, exploratory analysis, model training, performance evaluation, SQL analytics, and an interactive Streamlit dashboard.

**Important:** The current implementation uses synthetic demonstration data. Model results are not evidence of real-world industrial performance.

## Key Features

- Reproducible industrial sensor data generation.
- Data cleaning and preprocessing using Pandas.
- Machine failure classification using Random Forest.
- Automated model evaluation.
- Precision, Recall, F1-score and ROC-AUC metrics.
- Confusion matrix and feature importance visualizations.
- Interactive Streamlit dashboard.
- SQL schema and analytical queries.
- Prediction of hypothetical machine readings.

## Technology Stack

| Technology   | Purpose               |
| ------------ | --------------------- |
| Python       | Core programming      |
| Pandas       | Data processing       |
| NumPy        | Numerical operations  |
| Scikit-learn | Machine learning      |
| Streamlit    | Interactive dashboard |
| Matplotlib   | Visualizations        |
| SQL          | Data analytics        |
| Joblib       | Model serialization   |

## Project Structure

```text
industrial-predictive-maintenance/
│
├── data/
├── models/
├── reports/
├── sql/
│   ├── schema.sql
│   └── analysis_queries.sql
│
├── app.py
├── generate_data.py
├── train_model.py
├── requirements.txt
└── README.md
```

## Machine Learning Workflow

1. Generate industrial sensor data.
2. Clean and preprocess the dataset.
3. Separate input features and target variable.
4. Split data into training and testing sets.
5. Train a Random Forest classification model.
6. Evaluate the model using classification metrics.
7. Save the trained model and evaluation reports.
8. Display results through an interactive dashboard.

## Model Information

**Algorithm:** Random Forest Classifier

**Target Variable:** Failure

- 0 = No failure
- 1 = Failure

**Input Features:**

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine type

**Evaluation Metrics:**

- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

Recall is particularly important in predictive maintenance because missed failures can have significant consequences.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Varnittomar/industrial-predictive-maintenance.git

cd industrial-predictive-maintenance
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate the dataset

```bash
python generate_data.py
```

### 5. Train and evaluate the model

```bash
python train_model.py
```

### 6. Launch the dashboard

```bash
streamlit run app.py
```

## Generated Outputs

The pipeline generates:

- `data/machine_sensor_data.csv`
- `models/failure_pipeline.joblib`
- `reports/metrics.json`
- `reports/classification_report.txt`
- `reports/confusion_matrix.png`
- `reports/feature_importance.png`

## Limitations and Future Improvements

- Replace synthetic data with a documented public industrial dataset.
- Improve model generalization and validation.
- Add automated unit and integration tests.
- Introduce continuous integration using GitHub Actions.
- Improve model explainability.
- Add model monitoring and drift detection.
- Explore deployment and real-time sensor integration.

## Contributing

Contributions, suggestions, bug reports, and improvements are welcome.

1. Fork this repository.
2. Create a new branch.
3. Make your changes.
4. Test your changes.
5. Submit a Pull Request with a clear description.

Please open an issue before making major changes.

## Author

**Varnit Tomar**

GitHub: [@Varnittomar](https://github.com/Varnittomar)


If you find this project useful, consider giving it a star!

**Disclaimer:** This project is an educational prototype and is not validated for safety-critical or real-world industrial deployment.
