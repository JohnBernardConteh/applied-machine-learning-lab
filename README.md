# Applied ML Lab

**John Bernard Conteh | MSc Artificial Intelligence, University of Wolverhampton**

## Live Application

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://applied-machine-learning-lab.streamlit.app/)

https://applied-machine-learning-lab.streamlit.app/

## Project Overview

An interactive machine learning portfolio project developed as an extension of the Concepts & Technologies of AI (7CS030) coursework. It demonstrates the application of regression, clustering and classification through three case studies.

## Case Studies and Results

| Case Study | Selected Model | Results |
|---|---|---|
| House Price Prediction | Histogram Gradient Boosting | R²: 0.874, MAE: $71,542 |
| Country Segmentation | K-Means (k=2) | Silhouette: 0.355, Stability ARI: 0.869 |
| NBA Career Longevity | Logistic Regression | ROC AUC: 0.778, AP: 0.848, Accuracy: 73.7% |

## Key Features

- Data cleaning and preprocessing
- Feature engineering and selection
- Model training, comparison and evaluation
- Hyperparameter optimisation
- Cross-validation and holdout testing
- Interactive data visualisations and predictions
- Clustering analysis and stability assessment
- Automated consistency tests

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Git
- GitHub

## Run Locally

Requires Python 3.12.

    python -m pip install -r requirements.txt
    streamlit run app.py

Pre-trained model artefacts are included, so retraining is optional.

## Repository Structure

- `analysis.py` – Data preprocessing, model training and evaluation.
- `app.py` – Interactive Streamlit application.
- `artifacts/` – Trained models and evaluation artefacts.
- `tests/` – Automated consistency tests.
- `TECHNICAL_REPORT.pdf` – Methodology, results and limitations.
- `requirements.txt` – Python dependencies.

## Limitations

This project is a post-assessment portfolio extension of the original coursework. Task 4 is intentionally excluded.

The results are based on coursework datasets and internal evaluation using revised experimental methods. They have not been externally validated and should not be used for real-world property valuations, funding allocation or recruitment decisions.

Raw datasets are excluded from the public repository. Redistribution of derived artefacts is subject to appropriate permissions.

## Author

**John Bernard Conteh**

MSc Artificial Intelligence  
University of Wolverhampton, United Kingdom

GitHub: https://github.com/JohnBernardConteh