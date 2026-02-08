import json
import joblib
import pandas as pd
from azureml.core.model import Model
from sklearn.ensemble import RandomForestClassifier

def init():
    global model
    model_path = Model.get_model_path('random_forest_model')
    model = joblib.load(model_path)

def run(data):
    try:
        data = json.loads(data)
        data = pd.DataFrame.from_dict([data])
        prediction = model.predict(data)
        return json.dumps({'prediction': int(prediction[0])})
    except Exception as e:
        error = str(e)
        return json.dumps({'error': error})
