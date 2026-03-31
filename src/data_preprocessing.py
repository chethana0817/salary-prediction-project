import pandas as pd
from sklearn.preprocessing import LabelEncoder
import pickle

def load_and_preprocess(path):
    df = pd.read_csv(path)

    df = df.dropna()

    encoders = {}
    categorical_cols = ['Company Name', 'Job Title', 'Location', 'Employment Status', 'Job Roles']
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    
    # Save encoders
    with open('model/encoders.pkl', 'wb') as f:
        pickle.dump(encoders, f)

    return df