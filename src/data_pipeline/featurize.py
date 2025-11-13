# src/data_pipeline/featurize.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
import joblib

RATIO_FEATURES = ['debt_to_income','expense_to_income','affordability_ratio','salary_to_requested','employment_stability']

def add_financial_ratios(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # debt_to_income
    df['debt_to_income'] = (df.get('current_emi_amount',0).fillna(0) + df.get('existing_loans',0).fillna(0)) / (df['monthly_salary'].replace(0, np.nan))
    df['expense_to_income'] = (df.get('monthly_rent',0).fillna(0) + df.get('groceries_utilities',0).fillna(0) + df.get('travel_expenses',0).fillna(0) + df.get('school_fees',0).fillna(0) + df.get('other_monthly_expenses',0).fillna(0)) / (df['monthly_salary'].replace(0, np.nan))
    df['salary_to_requested'] = df['monthly_salary'] / df['requested_amount'].replace(0, np.nan)
    df['employment_stability'] = df['years_of_employment'] / df['age'].replace(0, np.nan)
    df['affordability_ratio'] = (df.get('bank_balance',0).fillna(0) + df.get('emergency_fund',0).fillna(0)) / ( (df['requested_amount']/df['requested_tenure']).replace(0, np.nan) )
    # fill infinities
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df[RATIO_FEATURES] = df[RATIO_FEATURES].fillna(0)
    return df

def build_pipeline(df_train: pd.DataFrame, cat_cols=None, num_cols=None):
    # returns fitted encoders/scalers and feature lists
    df_train = df_train.copy()
    if cat_cols is None:
        cat_cols = df_train.select_dtypes(include=['object','category']).columns.tolist()
    if num_cols is None:
        num_cols = df_train.select_dtypes(include=[np.number]).columns.tolist()

    # drop target columns from num list if present
    for t in ['emi_eligibility','max_monthly_emi']:
        if t in num_cols:
            num_cols.remove(t)
    # fit encoders
    ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)
    ohe.fit(df_train[cat_cols].fillna('Unknown'))
    scaler = StandardScaler()
    scaler.fit(df_train[num_cols].fillna(0))

    feature_cols = num_cols + list(ohe.get_feature_names_out(cat_cols))
    return dict(ohe=ohe, scaler=scaler, cat_cols=cat_cols, num_cols=num_cols, feature_cols=feature_cols)

def transform(df: pd.DataFrame, pipeline_dict: dict) -> pd.DataFrame:
    df = df.copy()
    ohe = pipeline_dict['ohe']
    scaler = pipeline_dict['scaler']
    cat_cols = pipeline_dict['cat_cols']
    num_cols = pipeline_dict['num_cols']

    num_arr = scaler.transform(df[num_cols].fillna(0))
    cat_arr = ohe.transform(df[cat_cols].fillna('Unknown'))
    import numpy as np
    arr = np.hstack([num_arr, cat_arr])
    cols = num_cols + list(ohe.get_feature_names_out(cat_cols))
    return pd.DataFrame(arr, columns=cols, index=df.index)

if __name__ == '__main__':
    import argparse, joblib, os
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=str, default='data/processed/train.csv')
    parser.add_argument('--out', type=str, default='data/processed/pipeline.joblib')
    args = parser.parse_args()
    os.makedirs('data/processed', exist_ok=True)
    df = pd.read_csv(args.train)
    df = add_financial_ratios(df)
    pipeline = build_pipeline(df)
    joblib.dump(pipeline, args.out)
    print('Saved pipeline to', args.out)