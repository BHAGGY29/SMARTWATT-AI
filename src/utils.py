import numpy as np
import pandas as pd

def normalize(df):
    return (df - df.min()) / (df.max() - df.min())
