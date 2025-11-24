import pandas as pd
import os

RAW_DATA_PATH = "data/raw/"
PROCESSED_DATA_PATH = "data/processed/"
SYN_DATA_PATH = "data/synthetic/"

def load_raw(filename):
    return pd.read_csv(os.path.join(RAW_DATA_PATH, filename))

def load_processed(filename):
    return pd.read_csv(os.path.join(PROCESSED_DATA_PATH, filename))

def save_processed(df, filename):
    df.to_csv(os.path.join(PROCESSED_DATA_PATH, filename), index=False)

def load_synthetic(filename):
    return pd.read_csv(os.path.join(SYN_DATA_PATH, filename))
