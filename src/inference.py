import pickle
import numpy as np

def predict_salary(input_data):
    with open('../model/salary_model.pkl', 'rb') as f:
        model = pickle.load(f)

    prediction = model.predict([input_data])
    return prediction[0]