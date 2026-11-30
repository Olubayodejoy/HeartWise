# HeartWise — reproducible ML evaluation
## Live Application

Explore HeartWise, an interactive machine learning application for heart disease classification and lifestyle risk analysis.

Launch HeartWise - https://heartwise-main.streamlit.app/

An educational portfolio study of two binary classification datasets. It is not a medical device or a personal risk/diagnostic calculator.

## What changed

- Replaced positional/hand-coded encoding with a fitted `ColumnTransformer` pipeline. The legacy lifestyle app encoded `Stress_Moderate` and `Stress_High` while training produced `Stress_Low` and `Stress_Moderate`.
- Removed exact duplicates; treated zero resting BP/cholesterol measurements as missing rather than literal values.
- Stratified 75/25 train/test split with a fixed seed. Compared prior baseline, logistic regression and random forest within five training folds, selecting by mean ROC AUC only. The holdout is not used for selection.
- Reported recall, specificity, precision, balanced accuracy, ROC AUC, Brier score and confusion matrix; examined subgroup outcomes by recorded sex and age, plus a descriptive sensitivity analysis excluding sex.
- Added an interactive fictional-profile classification demonstration alongside aggregate model evaluation. The demonstration does not request personal health information or claim to assess future risk.
- Restored distinct clinical and lifestyle demonstration sections, clear textual model-label results, and general prevention resources linked to public-health sources. Tips are identical for everyone, not personalized by the unvalidated classifiers.

## Run

```bash
pip install -r requirements.txt
python analysis.py
streamlit run app.py
```

Open the two notebooks in `notebooks/` in Jupyter. Both contain the complete data audit, EDA, train/test split, preprocessing, model selection, holdout evaluation, subgroup analysis, permutation importance, and export code. They independently reproduce the deployed model scores. Exploratory hyperparameter sensitivity is confined to training folds; the existing deployed configurations are retained. Review exports are saved separately in `review_exports/`.

Run `python test_predictions.py` to verify that contrasting fictional inputs generate both classification outcomes through both Streamlit forms.

The additional `notebooks/reliability_evaluation.ipynb` audits conflicting records, missingness by outcome, repeated stratified cross-validation, prediction-class diversity, and clinical feature sensitivity. It does not retune or replace the existing models using already examined data.

## Data and limitations

`data/heart.csv` and `data/heart_risk_data.csv` are the files supplied by the project owner. Confirm their original source, license, collection population and label definitions before public redistribution. The first data has a recorded disease label rather than timing of onset; the second contains an unverified risk label. Neither supports a personalized prospective prediction without further evidence. Internal random splitting does not establish performance in a new hospital, country or future population. Sex is recorded as two categories in these datasets; group sizes and label prevalence differ. Observed performance gaps have sampling uncertainty and are not proof of causal discrimination. Brier score measures probabilistic error, not adequate clinical calibration by itself. No decision threshold has been clinically validated.

## Reproducibility

The JSON files under `artifacts/` contain the evaluation summaries, including subgroup denominators. Fitted pipelines power fictional examples only and are not intended for individual healthcare decisions. Never load serialized estimators from an untrusted source.

Author: Joy Olubayode. Revised methodology and code should be reviewed and understood by the author before portfolio publication.
