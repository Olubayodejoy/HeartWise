"""Generate reproducible notebooks with standard Jupyter JSON structure."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent

def markdown(text):
    return dict(cell_type='markdown', metadata={}, source=text.splitlines(keepends=True))

def code(text):
    return dict(cell_type='code', metadata={}, source=text.splitlines(keepends=True), execution_count=None, outputs=[])

for task, title, limitation in [
    ('clinical', 'Recorded heart disease classification', 'The outcome is recorded disease status, not future disease incidence.'),
    ('lifestyle', 'Lifestyle risk-label classification', 'Label provenance and follow-up are unknown. Do not interpret the label as future heart disease.')]:
    cells = [markdown(f'# HeartWise: {title}\n\n**Research question:** How well can standard classifiers reproduce the supplied binary label on held-out data?\n\n{limitation} This is an educational retrospective study, not a diagnostic tool.'),
        code(f"from pathlib import Path\nimport sys\nimport pandas as pd\nimport matplotlib.pyplot as plt\nroot = Path.cwd()\nif not (root / 'analysis.py').exists(): root = root.parent\nsys.path.insert(0, str(root))\nfrom analysis import load_data, run\ntask = {task!r}\ndf, target, audit = load_data(task)"),
        markdown('## 1. Data quality audit\nInspect the original missingness, duplicate records, class counts, and representation before modelling. Zero cholesterol and resting blood pressure are treated as missing for the clinical data.'),
        code('print(audit)\nprint(df.describe(include="all").T.to_string())'),
        markdown('## 2. Exploratory analysis\nCompare label proportions across recorded sex groups and inspect the class distribution. Differences in observed prevalence do not establish a causal relationship.'),
        code('print(df.groupby("Sex")[target].agg(["size", "mean"]))\nfig, axes = plt.subplots(1, 2, figsize=(10, 4))\ndf[target].value_counts().sort_index().plot.bar(ax=axes[0], title="Class counts")\ndf.groupby("Sex")[target].mean().plot.bar(ax=axes[1], title="Positive label proportion")\nplt.tight_layout()\nplt.show()'),
        markdown('## 3. Model development\nDeduplicate first; stratify a 75/25 holdout. Fit imputation, scaling and one-hot encoding only inside training folds. Compare a dummy baseline, logistic regression and random forest with five-fold stratified cross-validation; choose by mean ROC AUC. The fixed threshold of 0.5 is illustrative and is not tuned on the test set.'),
        code('model, report = run(task)\nprint(pd.DataFrame(report["cv"]).T.round(3))\nprint("Selected:", report["selected"])'),
        markdown('## 4. Held-out error analysis\nEvaluate discrimination, class-specific performance and probabilistic error; inspect false positives and false negatives.'),
        code('m = report["holdout"]\nprint(pd.Series(m).to_string())\nprint(pd.DataFrame([[m["tn"],m["fp"]],[m["fn"],m["tp"]]], index=["Actual 0","Actual 1"], columns=["Predicted 0","Predicted 1"]))'),
        markdown('## 5. Subgroup evaluation and sensitivity\nReport denominators, recall and specificity across sex and age bands. Compare a model without sex using the same split. This is exploratory, not proof that removing a feature makes the model fair.'),
        code('cols = ["group","value","n","positives","recall","specificity","roc_auc","brier"]\nprint(pd.DataFrame(report["subgroups"])[cols].round(3).to_string(index=False))\nprint("Without sex:")\nprint(pd.DataFrame(report["without_sex_subgroups"])[cols].round(3).to_string(index=False))'),
        markdown('## 6. Interpretation and limitations\nThe selected model reflects patterns in these datasets, not validated health predictions. Brier score is not by itself proof of adequate calibration. Small subgroup samples are uncertain, and neither dataset has verified external validation. Confirm provenance, labels, and license; test on external data and assess uncertainty before considering any real clinical application.')]
    nb = dict(cells=cells, metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}}, nbformat=4, nbformat_minor=4)
    (ROOT/f'{task}_evaluation.ipynb').write_text(json.dumps(nb, indent=2), encoding='utf-8')
