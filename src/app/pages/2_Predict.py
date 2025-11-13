# src/app/pages/2_Predict.py
import streamlit as st
import pandas as pd
import joblib
from db import crud

def load_models():
    try:
        clf_bundle = joblib.load('models/production_classification.joblib')
        reg_bundle = joblib.load('models/production_regression.joblib')
        return clf_bundle, reg_bundle
    except Exception as e:
        st.error('Models not found. Please train and place models in models/ directory')
        return None, None

def one_row_from_inputs():
    st.subheader('Single customer prediction')
    age = st.number_input('Age', 18, 100, 30)
    monthly_salary = st.number_input('Monthly salary', min_value=0.0, value=30000.0)
    requested_amount = st.number_input('Requested amount', min_value=0.0, value=50000.0)
    requested_tenure = st.number_input('Requested tenure (months)', min_value=1, value=12)
    emi_scenario = st.selectbox('EMI scenario', ['E-commerce','Home Appliances','Vehicle','Personal Loan','Education'])
    gender = st.selectbox('Gender', ['Male','Female','Other'])
    if st.button('Predict'):
        row = {
            'age': age, 'monthly_salary': monthly_salary, 'requested_amount': requested_amount,
            'requested_tenure': requested_tenure, 'emi_scenario': emi_scenario, 'gender': gender
        }
        return row
    return None

def app():
    st.title('Predict')
    row = one_row_from_inputs()
    clf_bundle, reg_bundle = load_models()
    if row and clf_bundle and reg_bundle:
        # assumes bundle contains {'model': model, 'pipeline': pipeline}
        clf_model = clf_bundle['model']
        clf_pipeline = clf_bundle['pipeline']
        reg_model = reg_bundle['model']
        reg_pipeline = reg_bundle['pipeline']
        # transform
        from data_pipeline.featurize import add_financial_ratios, transform
        df = pd.DataFrame([row])
        df = add_financial_ratios(df)
        X = transform(df, clf_pipeline)
        pred_class = clf_model.predict(X)[0]
        pred_reg = reg_model.predict(transform(df, reg_pipeline))[0]
        st.success(f'Eligibility: {pred_class}')
        st.info(f'Suggested max monthly EMI: ₹{pred_reg:.2f}')
        # save to DB
        if st.button('Save to Profiles'):
            _id = crud.insert_profile(row)
            st.write('Saved with id', _id)