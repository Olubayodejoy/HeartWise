from pathlib import Path
import json
import pandas as pd
import streamlit as st
import joblib

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='HeartWise | Heart Health Research', page_icon='🫀', layout='wide')
st.markdown('''<style>
.stApp {background:#f5f8f8; color:#173c40; font-family:system-ui,sans-serif;}
.block-container {max-width:1150px;padding-top:2.5rem;padding-bottom:4rem;}
.hw-brand {display:flex;align-items:center;gap:12px;margin-bottom:18px;color:#153d40;font-size:25px;font-weight:750;letter-spacing:-.8px;}
.hw-logo {display:inline-grid;place-items:center;background:#0c7777;color:white;border-radius:14px;width:43px;height:43px;font-size:24px;}
.hw-tag {margin-left:auto;font-size:11px;letter-spacing:1px;color:#287a78;background:#e4f1ee;border-radius:30px;padding:8px 13px;text-transform:uppercase;font-weight:700;}
.hw-hero {position:relative;overflow:hidden;background:linear-gradient(120deg,#093d43,#0b666c);color:white;padding:36px 38px;border-radius:23px;margin:12px 0 24px;box-shadow:0 10px 30px #164f5420;}
.hw-hero::after {content:'♥';position:absolute;right:30px;top:-76px;font-size:290px;color:#ffffff0a;transform:rotate(-12deg);pointer-events:none;}
.hw-kicker {font-weight:700;font-size:12px;letter-spacing:2px;text-transform:uppercase;color:#b2e9df;margin-bottom:12px;}
.hw-title {font-size:clamp(28px,4vw,45px);line-height:1.12;font-weight:700;letter-spacing:-1.6px;max-width:700px;margin:0 0 14px;}
.hw-copy {font-size:15px;line-height:1.65;color:#d6f0ec;max-width:650px;margin:0;}
.hw-note {border-left:4px solid #d49c46;background:#fff8e9;color:#694b1c;padding:13px 17px;border-radius:8px;margin:13px 0 22px;font-size:13px;line-height:1.5;}
[data-testid="stForm"] {background:#fff;border:1px solid #dce9e7;border-radius:20px;padding:24px;box-shadow:0 8px 24px #123d4010;}
[data-testid="stMetric"] {background:#fff;border:1px solid #dce9e7;border-radius:15px;padding:14px;}
[data-testid="stFormSubmitButton"] button {background:#087a78;color:white;border:none;border-radius:10px;min-height:48px;font-weight:700;}
[data-testid="stFormSubmitButton"] button:hover {background:#075f60;color:white;}
.hw-section {color:#087a78;font-size:11px;letter-spacing:1.4px;text-transform:uppercase;font-weight:700;margin:8px 0 15px;}
.hw-card {background:#fff;border:1px solid #dce9e7;border-radius:16px;padding:18px;min-height:135px;margin-bottom:10px;}
.hw-card h4 {margin:0 0 8px;color:#153d40;font-size:17px;}
.hw-card p {font-size:14px;line-height:1.55;color:#496563;margin:0;}
.hw-result {background:#eef6f5;border-left:4px solid #087a78;border-radius:10px;padding:18px 20px;margin:10px 0;}
.hw-result strong {font-size:20px;color:#143f43;}
.hw-footer {font-size:12px;color:#617c7b;text-align:center;padding:16px 0;margin-top:20px;border-top:1px solid #dbe8e6;}
@media(max-width:640px){.block-container{padding:1.4rem 1rem 2rem}.hw-hero{padding:24px 20px;border-radius:16px}.hw-tag{display:none}.hw-hero::after{right:-60px}.hw-brand{font-size:22px}[data-testid="stForm"]{padding:12px}}
</style>''', unsafe_allow_html=True)
st.markdown('<div class="hw-brand"><span class="hw-logo">♥</span>HeartWise<span class="hw-tag">Machine learning research project</span></div>', unsafe_allow_html=True)
page = st.radio('Navigation', ['Heart Disease Classification', 'Lifestyle Risk Analysis', 'Heart Health Resources', 'Model Insights', 'About HeartWise'], horizontal=True, label_visibility='collapsed')
st.markdown('<section class="hw-hero"><div class="hw-kicker">HEARTWISE · HEART HEALTH RESEARCH</div><div class="hw-title">Understanding heart health through data.</div><p class="hw-copy">Explore clinical and lifestyle factors with machine learning.</p></section>', unsafe_allow_html=True)
st.markdown('<div class="hw-note"><strong>Research use only:</strong> Enter example information, not personal medical records. Results are not a diagnosis or an estimate of personal future risk.</div>', unsafe_allow_html=True)
if page == 'Model Insights':
    task = st.radio('Choose a model', ['Clinical dataset', 'Lifestyle dataset'], horizontal=True)
else:
    task = 'Lifestyle dataset' if page == 'Lifestyle Risk Analysis' else 'Clinical dataset'
name = 'clinical' if task == 'Clinical dataset' else 'lifestyle'

@st.cache_resource
def load_pipeline(name):
    return joblib.load(ROOT / 'artifacts' / f'{name}_pipeline.joblib')

def show_resources():
    st.subheader('Heart health: general prevention resources')
    st.caption('These same public-health resources are shown for every example; they are not personalized recommendations or a treatment plan.')
    cards = [('Balanced eating', 'Explore heart-healthy eating patterns, including vegetables, fruit, whole grains and less excess salt.'), ('Physical activity', 'Learn about regular physical activity and discuss suitable activity with a qualified healthcare professional.'), ('Tobacco avoidance', 'Learn about avoiding tobacco and support for quitting.'), ('Routine healthcare', 'Discuss blood pressure, cholesterol and blood sugar checks with a qualified healthcare professional.')]
    for i in range(0, len(cards), 2):
        for col, (heading, copy) in zip(st.columns(2), cards[i:i+2]):
            col.markdown(f'<div class="hw-card"><h4>{heading}</h4><p>{copy}</p></div>', unsafe_allow_html=True)
    st.markdown('[CDC: Preventing heart disease](https://www.cdc.gov/heart-disease/prevention/) · [WHO: Cardiovascular diseases](https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-%28cvds%29)')
    st.info('For personal health concerns, consult a qualified healthcare professional.')

def show_prediction():
    st.header('Heart Disease Classification' if name == 'clinical' else 'Lifestyle Risk Analysis')
    st.caption('Complete the example profile below to generate a prediction.')
    if name == 'clinical':
        st.write('Explore how clinical measurements relate to recorded heart disease patterns.')
    if name == 'lifestyle':
        st.info('The supplied lifestyle labels have unverified provenance and no known prediction horizon. This is a label-reproduction experiment, not a future-risk estimate.')
    with st.form(f'{name}_form'):
        st.markdown('<div class="hw-section">01 / Example profile</div>', unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            age = st.number_input('Example age (years)', 28 if name == 'clinical' else 25, 77 if name == 'clinical' else 69, 50)
            sex = st.selectbox('Recorded sex', ['Female', 'Male'])
            if name == 'clinical':
                pain = st.selectbox('Chest pain category', ['ATA', 'NAP', 'TA', 'ASY'], format_func=lambda x: {'ATA':'Atypical angina','NAP':'Non-anginal pain','TA':'Typical angina','ASY':'Asymptomatic'}[x])
                bp = st.number_input('Example resting BP (mmHg)', 80, 200, 125)
                cholesterol = st.number_input('Example cholesterol (mg/dL)', 85, 603, 220)
                fbs = st.selectbox('Fasting blood sugar > 120 mg/dL', [0, 1], format_func=lambda x: 'Yes' if x else 'No')
            else:
                smoker = st.selectbox('Smoker', ['No','Yes'])
                exercise = st.slider('Exercise per week', 0, 6, 3)
        with right:
            st.markdown('<div class="hw-section">02 / Additional measurements</div>',unsafe_allow_html=True)
            if name == 'clinical':
                ecg = st.selectbox('Resting ECG', ['Normal','ST','LVH'])
                hr = st.number_input('Maximum heart rate (bpm)', 60, 202, 150)
                angina = st.selectbox('Exercise induced angina', ['N','Y'], format_func=lambda x: 'Yes' if x == 'Y' else 'No')
                oldpeak = st.number_input('Oldpeak', -2.6, 6.2, 0.5, step=0.1)
                slope = st.selectbox('ST slope', ['Up','Flat','Down'])
            else:
                diet = st.selectbox('Diet category', ['Good','Poor'])
                family = st.selectbox('Family history', ['No','Yes'])
                stress = st.selectbox('Stress category', ['Low','Moderate','High'])
                sleep = st.slider('Sleep hours', 3.0, 10.0, 7.0, step=0.1)
        st.divider()
        confirmed = st.checkbox('I am using fictional example information.')
        submit = st.form_submit_button('View Result  →', type='primary', width='stretch')
    if submit:
        if not confirmed:
            st.warning('Please confirm the fictional-use notice first.')
            return
        if name == 'clinical':
            row = {'Age':age, 'Sex':'F' if sex == 'Female' else 'M', 'ChestPainType':pain, 'RestingBP':bp, 'Cholesterol':cholesterol, 'FastingBS':fbs, 'RestingECG':ecg, 'MaxHR':hr, 'ExerciseAngina':angina, 'Oldpeak':oldpeak, 'ST_Slope':slope}
        else:
            row = {'Age':age, 'Sex':sex, 'Smoker':smoker, 'ExercisePerWeek':exercise, 'Diet':diet, 'FamilyHistory':family, 'Stress':stress, 'SleepHours':sleep}
        model = load_pipeline(name)
        score = float(model.predict_proba(pd.DataFrame([row]))[0,1])
        label = int(score >= .5)
        with st.container(border=True):
            st.markdown('<div class="hw-section">03 / Model output</div>', unsafe_allow_html=True)
            st.subheader('Result')
            if name == 'clinical':
                result = 'Positive heart disease classification' if label else 'Negative heart disease classification'
                detail = 'Model prediction for the example profile, not a medical diagnosis.'
            else:
                result = 'Higher-risk classification' if label else 'Lower-risk classification'
                detail = 'Predicted lifestyle label, not a validated future-risk estimate.'
            st.markdown(f'<div class="hw-result"><strong>{result}</strong><br>{detail}</div>',unsafe_allow_html=True)
        show_resources()
    st.markdown('<div class="hw-footer">HeartWise · Research &amp; reproducibility · Created by Joy Olubayode</div>',unsafe_allow_html=True)

if page in ['Heart Disease Classification', 'Lifestyle Risk Analysis']:
    show_prediction()
    st.stop()
if page == 'Heart Health Resources':
    show_resources()
    st.stop()
if page == 'About HeartWise':
    st.header('About HeartWise')
    st.write('A reproducible binary classification portfolio project using two supplied datasets. It compares baseline, logistic regression, and random forest classifiers with training-only cross-validation and a held-out test set.')
    st.write('The clinical label is retrospective. The lifestyle label origin and timeframe are unverified. Neither model has external clinical validation.')
    st.write('The prediction forms use fictional profiles. Model Insights reports data quality, performance, and subgroup differences.')
    st.stop()
path = ROOT / 'artifacts' / f'{name}_evaluation.json'
if not path.exists():
    st.error('Evaluation artifacts are missing. Run python analysis.py to regenerate them.')
    st.stop()
report = json.loads(path.read_text(encoding='utf-8'))
m = report['holdout']
st.header(task)
if name == 'clinical':
    st.write('Research question: how well can standard classifiers distinguish recorded heart-disease labels in this historical dataset?')
else:
    st.write('Research question: how well can classifiers reproduce the supplied lifestyle risk labels?')
    st.info('The label origin and follow-up period are not verified; this is not a validated forecast of future heart disease.')
for col, label, value in zip(st.columns(4), ['Holdout ROC AUC', 'Recall', 'Specificity', 'Balanced accuracy'], [m['roc_auc'], m['recall'], m['specificity'], m['balanced_accuracy']]):
    col.metric(label, f'{value:.1%}')
st.caption(f"Selected: {report['selected']} | Internal holdout: {m['n']} records | Threshold: 0.50 (illustrative, not clinically selected)")
overview, models, fairness = st.tabs(['Data audit', 'Model evaluation', 'Subgroup evaluation'])
with overview:
    st.subheader('Data quality and representation')
    audit = report['audit']
    st.write(f"Raw rows: {audit['rows']:,}; exact duplicates: {audit['duplicates']}; columns: {audit['columns']}")
    st.dataframe(pd.DataFrame.from_dict(audit['sex_distribution'], orient='index').rename(columns={'size':'Records','mean':'Positive label proportion'}))
    st.bar_chart(pd.Series(audit['class_counts'], name='Records'))
    if name == 'clinical':
        st.write(f"Zero cholesterol: {audit['Cholesterol_zero']} records; zero resting BP: {audit['RestingBP_zero']}. Treated as missing; imputation learned on training folds only.")
with models:
    st.subheader('Training-only cross-validation')
    cv = pd.DataFrame(report['cv']).T
    st.dataframe(cv.round(3))
    st.bar_chart(cv[['roc_auc','balanced_accuracy']])
    st.subheader('Held-out confusion matrix')
    st.dataframe(pd.DataFrame([[m['tn'],m['fp']],[m['fn'],m['tp']]], index=['Actual 0','Actual 1'], columns=['Predicted 0','Predicted 1']))
    st.write(f"Brier score: {m['brier']:.3f} (lower is better; not proof of clinical calibration).")
with fairness:
    st.subheader('Performance variation across recorded sex and age groups')
    groups = pd.DataFrame(report['subgroups'])
    st.dataframe(groups[['group','value','n','positives','recall','specificity','roc_auc','brier']])
    st.caption('Small subgroups give imprecise estimates; observed differences do not establish causation or discrimination.')
    st.subheader('Sensitivity analysis: excluding sex')
    comparison = pd.DataFrame(report['without_sex_subgroups'])
    st.dataframe(comparison[['group','value','n','positives','recall','specificity','roc_auc','brier']])
    st.write('Removing sex does not necessarily remove bias; other variables can act as proxies.')
st.divider()
st.caption('Limitations: retrospective internal validation only; no independent external validation, no verified prospective outcome or clinical implementation study.')
