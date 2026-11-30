# HeartWise notebook update

Copy the two notebooks into your existing `notebooks/` folder, replacing the two files with identical names. Add `notebooks/reliability_evaluation.ipynb` for the additional data integrity and repeated-validation audit. Copy `test_predictions.py` and the updated `README.md` into the project root. The README retains the live URL from your GitHub repository. Keep `app.py`, `analysis.py`, `requirements.txt`, `data/`, `.streamlit/`, and `artifacts/` unchanged: the current model and app passed the contrasting-input regression checks.

Suggested README paragraph: The two notebooks in `notebooks/` contain the complete model development process, including data auditing, EDA, preprocessing, cross-validation, holdout evaluation, subgroup analysis, interpretation and model export. They reproduce the deployed models independently of `analysis.py`. Run `python test_predictions.py` to verify both prediction outcomes through both Streamlit forms.

The old `notebooks/build_notebooks.py` is no longer needed; it generates the earlier abbreviated notebooks. Keep `execute_notebooks.py` if you want the optional non-Jupyter execution helper. Do not run the old generator. You can delete or archive it. The new notebooks run directly in Jupyter using the local CSV datasets. They export review artifacts in `review_exports/`, separate from the deployed `artifacts/` folder; do not commit the review exports.

Run `python test_predictions.py` before pushing. Use `git status` to check that only the intended notebook and test files are staged. Commit and push to the existing GitHub main branch; no new repository or Streamlit deployment is needed. Notebook-only changes do not alter the website's prediction behavior.

## Reliability findings

Repeated internal validation (15 folds each): clinical ROC AUC 0.929 ± 0.020, lifestyle ROC AUC 0.976 ± 0.010; no constant-prediction folds in the four evaluated configurations. Clinical cholesterol missingness was highly associated with the disease label (88.4% vs 47.7%). Excluding cholesterol resulted in mean AUC 0.926, so the association warrants further investigation. These are descriptive internal results on already examined data, not independent clinical validation. The lifestyle label is unverified and cannot establish future risk. Retain the research-only scope.
