# HeartWise revision — findings and handover

## Findings

The repository's two legacy model files match the uploaded models byte-for-byte. The original clinical notebook trained on 918 rows using a random forest and basic accuracy/classification report. The lifestyle notebook used 1,000 rows, one-hot encoding and accuracy alone. The deployed app encoded stress incorrectly: the training dummy columns were `Stress_Low` and `Stress_Moderate`, while the app instead provided `Stress_Moderate` and `Stress_High`.

The clinical dataset contains 172 zero cholesterol entries and one zero resting blood pressure entry. There are 725 recorded male and 193 recorded female entries; positive recorded labels occur in 63.2% and 25.9%, respectively. The lifestyle data has one exact duplicate and an overall positive label rate of 31.2% before deduplication. Its outcome provenance is unverified.

## New internal holdout results

| Metric | Clinical label | Lifestyle label |
|---|---:|---:|
| Test records | 230 | 250 |
| Selected estimator | Random forest | Random forest |
| Accuracy | 90.4% | 88.0% |
| ROC AUC | 0.943 | 0.961 |
| Recall | 93.7% | 74.4% |
| Specificity | 86.4% | 94.2% |
| Balanced accuracy | 90.1% | 84.3% |
| False negatives | 8 | 20 |
| False positives | 14 | 10 |

These are estimates from one internal split, not directly comparable with the previous notebook split. Clinical sensitivity is 87.5% among recorded female test entries (7 of 8 positives) versus 94.1% among recorded male entries (112 of 119); the female sample is too small for firm conclusions. Full age and sex results and the sensitivity analysis excluding sex are included in the evaluation JSON and notebooks.

## Interview talking points

Explain why (1) zero is not necessarily a measured value, (2) preprocessing belongs inside cross-validation, (3) accuracy can hide false negatives, (4) a holdout should not determine model selection, (5) removing sex does not remove all proxies, and (6) label prediction differs from a validated forecast of future disease. The website displays aggregate evaluation and fictional-profile predictions, with explicit educational-use limitations.

## Verification

Both generated notebooks were executed, both fitted pipelines and evaluation reports were generated, and Python files compiled. Streamlit AppTest verified the two input forms, the fictional-use confirmation, the label results, the prevention-resource page, the analysis page, and the about page. No changes were pushed to the live repository or deployment.
