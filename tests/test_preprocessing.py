# tests/test_preprocessing.py
from data_pipeline.preprocess import load_raw, basic_clean
def test_basic_clean():
    df = load_raw('data/raw/emi_prediction_dataset.csv')
    df2 = basic_clean(df)
    assert df2 is not None
    assert 'age' in df2.columns