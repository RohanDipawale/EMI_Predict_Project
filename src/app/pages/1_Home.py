# src/app/pages/1_Home.py
import streamlit as st
import pandas as pd

def app():
    st.title('EMIPredict AI — Dashboard')
    st.write('Overview and dataset KPIs')
    try:
        df = pd.read_csv('data/processed/train.csv')
        st.metric('Training records', len(df))
        st.write(df.head())
    except Exception as e:
        st.warning('Processed data not found. Run preprocessing first.')
        st.write(e)