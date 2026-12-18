# Applied ML Lab
**John Bernard Conteh | MSc Artificial Intelligence, University of Wolverhampton**
## Live Application

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://applied-machine-learning-lab.streamlit.app/)

Explore the interactive machine learning application:
https://applied-machine-learning-lab.streamlit.app/

A post-assessment portfolio extension of the 7CS030 Concepts & Technologies of AI coursework. It contains three case studies, not the submitted assessment. Task 4 is intentionally excluded.

| Case study | Development-selected model | Holdout or internal result |
|---|---|---|
| King County house prices | Histogram gradient boosting | R² 0.874; MAE $71,542 |
| Socioeconomic segmentation | K-means, k=2 | Silhouette 0.355; subset ARI 0.869 |
| NBA rookie career longevity | Logistic regression | ROC AUC 0.778; AP 0.848; accuracy 73.7% |

These results come from new protocols and cannot be directly compared with the original report's different splits. They are not externally validated or a guaranteed academic grade.

## Run locally

Use Python 3.12 in a clean environment.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
python -m unittest discover -s tests -v
streamlit run app.py
```

The supplied artifacts already contain the trained models and evaluation outputs, so running the training step is optional for the first demo. Run an individual experiment with `python analysis.py regression`, `clustering` or `classification`.

## Repository structure

- `analysis.py`: three experiments, preprocessing, model selection, validation, artifact generation.
- `app.py`: interactive dashboard with model comparison, diagnostics, country lookup and two prediction demos.
- `artifacts/`: evaluation summaries, derived prediction samples and fitted model files. The application reads these; it does not train on launch.
- `data/`: original coursework inputs (private copy only, excluded by .gitignore).
- `tests/`: automated artifact and model consistency tests.
- `TECHNICAL_REPORT.pdf`: concise client-focused evidence and limitations.
- `requirements.txt`: dependency specification; training uses the pinned scikit-learn, NumPy and pandas versions.

## Publish responsibly

1. Read and understand the changes. Verify dataset provenance, redistribution rights and university assessment/IP rules before publication. Do not publish the original assessment brief, report, player names or original student ID.
2. The private ZIP includes the three supplied CSV files so you can reproduce results. The raw data is excluded from Git by default. **Derived artifacts include country-indicator rows and holdout predictions; confirm their redistribution is also permitted before committing them.** If rights are unclear, keep the repository and app private, seek permission, or replace the data with licensed equivalents and regenerate artifacts.
3. Create a GitHub repository, e.g. `applied-ml-lab`. Initialise Git in the unzipped folder, inspect `git status` and commit only files you have permission to share.
4. Push to GitHub. In Streamlit Community Cloud, select the repository and branch, set the main file to `app.py` and use Python 3.12 where available. The app needs the `artifacts/` folder; raw training data is not required for inference.
5. Test the deployed app on desktop and mobile. Never load externally supplied, untrusted joblib artifacts. Retrain with the source and trusted data instead.

## Evaluation protocol

**Regression:** exact duplicate removal; grouped split by identical predictor rows (60% development-training, 20% interval calibration, 20% test approximately). Grouped five-fold CV with MAE selection. ZIP one-hot encoding; scaling for linear models; redundant above-ground area excluded. Split-conformal residual interval with group/exchangeability caveats.

**Clustering:** log-transform GDP per capita and income, then standardize all nine indicators. Compare K-means and Ward for 2–6 clusters on the same feature geometry; Mean Shift as a comparison. Select maximum silhouette subject to at least five countries in each cluster among K-means and Ward. Refit on 20 random 80% subsets to assess stability via ARI. PCA is a visualization only.

**Classification:** remove exact duplicate rows; group by normalized player name; stratified group holdout and five-fold group CV. Median imputation with missing indicators and scaling inside pipelines; compare dummy prior, logistic regression, Gaussian naive Bayes, and regularized early-stopped MLP. Tune feature sets and hyperparameters by development ROC AUC. Threshold chosen by development out-of-fold balanced accuracy, with the caveat that the same CV data informed model selection. Test AUC bootstrap by name-group. 

## Limitations

The datasets are coursework snapshots of uncertain provenance/date and have already been explored in the original assessment. This is an internal reanalysis, not a prospective evaluation. No timestamps or reliable property/player IDs are supplied. Identical-feature and name-group controls reduce but cannot eliminate leakage. Housing prediction intervals have nonuniform coverage. Country clusters are descriptive and sensitive to indicator weighting, not aid eligibility classifications. NBA labels may be stale or censored; the absence of cohort/time variables prevents prospective validation. Probabilities are not recalibrated. Do not use these systems for real property transactions, funding allocation or personnel decisions without appropriate validation and domain review.

**AI assistance:** this portfolio revision was developed with ChatGPT assistance from John's earlier coursework, using the supplied data. Review and adapt the work before presenting it as your own. Follow relevant institutional and employer disclosure rules.

