# src/app/streamlit_app.py
import streamlit as st
from pages import Home, Predict, Admin

st.set_page_config(page_title='EMIPredict AI', layout='wide')

st.sidebar.title('EMIPredict AI')
page = st.sidebar.selectbox('Navigation', ['Home', 'Predict', 'Admin'])

if page == 'Home':
    Home.app()
elif page == 'Predict':
    Predict.app()
elif page == 'Admin':
    Admin.app()