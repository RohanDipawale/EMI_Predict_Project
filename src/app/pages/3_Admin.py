# src/app/pages/3_Admin.py
import streamlit as st
from db import crud
import pandas as pd

def app():
    st.title('Admin — Profiles')
    if st.button('List latest profiles'):
        objs = crud.list_profiles(50)
        rows = [o.raw for o in objs]
        st.write(pd.DataFrame(rows))