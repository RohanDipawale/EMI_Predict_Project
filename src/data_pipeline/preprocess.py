# src/data_pipeline/preprocess.py
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import joblib

NUMERIC_FORCE = [
    'age','monthly_salary','years_of_employment','monthly_rent','family_size','dependents',
    'school_fees','college_fees','travel_expenses','groceries_utilities','other_monthly_expenses',
    'existing_loans','current_emi_amount','credit_score','bank_balance','emergency_fund',
    'requested_amount','requested_tenure','max_monthly_emi'
]

CAT_FORCE = ['gender','marital_status','education','employment_type','company_type','house_type','emi_scenario']

def _to_numeric(s):
    if pd.isna(s):
        return np.nan
    s = str(s)
    s = s.replace(',', '').replace('₹', '').strip()
    try:
        return float(s)
    except:
        return np.nan

def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # force numeric conversions
    for col in NUMERIC_FORCE:
        if col in df.columns:
            df[col] = df[col].apply(_to_numeric)
    # strip strings
    for col in CAT_FORCE:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().replace('nan','Unknown')
    # age cleaning
    if 'age' in df.columns:
        df['age'] = pd.to_numeric(df['age'], errors='coerce')
        df.loc[(df['age']<18) | (df['age']>100), 'age'] = np.nan
    # credit score validation
    if 'credit_score' in df.columns:
        df['credit_score'] = pd.to_numeric(df['credit_score'], errors='coerce')
        df.loc[df['credit_score']<300, 'credit_score'] = 300
        df.loc[df['credit_score']>850, 'credit_score'] = 850
    # drop exact duplicates
    df = df.drop_duplicates()
    return df

def impute_and_split(df: pd.DataFrame, stratify_col='emi_eligibility', test_size=0.3, random_state=42):
    df = df.copy()
    # numeric imputer
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_imputer = SimpleImputer(strategy='median')
    df[num_cols] = num_imputer.fit_transform(df[num_cols])
    # categorical fill
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    df[cat_cols] = df[cat_cols].fillna('Unknown')

    # train/val/test with stratify if available
    if stratify_col in df.columns:
        train, temp = train_test_split(df, test_size=test_size, stratify=df[stratify_col], random_state=random_state)
        val, test = train_test_split(temp, test_size=0.5, stratify=temp[stratify_col], random_state=random_state)
    else:
        train, temp = train_test_split(df, test_size=test_size, random_state=random_state)
        val, test = train_test_split(temp, test_size=0.5, random_state=random_state)

    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), num_imputer

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='data/raw/emi_prediction_dataset.csv')
    parser.add_argument('--outdir', type=str, default='data/processed')
    args = parser.parse_args()

    df = load_raw(args.input)
    df = basic_clean(df)
    train,val,test,imputer = impute_and_split(df)
    import os
    os.makedirs(args.outdir, exist_ok=True)
    train.to_csv(f"{args.outdir}/train.csv", index=False)
    val.to_csv(f"{args.outdir}/val.csv", index=False)
    test.to_csv(f"{args.outdir}/test.csv", index=False)
    joblib.dump(imputer, f"{args.outdir}/median_imputer.joblib")
    print('Saved processed splits and imputer')