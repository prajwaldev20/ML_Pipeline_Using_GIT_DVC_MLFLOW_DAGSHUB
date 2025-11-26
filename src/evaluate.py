import pandas as pd
import pickle
from sklearn.metrics import accuracy_score
import yaml
import os
import mlflow
from urllib.parse import urlparse

os.environ['MLFLOW_TRACKING_URI']="https://dagshub.com/prajwaldev20/machinelearningpipeline.mlflow"
os.environ['MLFLOW_TRACKING_USERNAME'] = "prajwaldev20"
os.environ['MLFLOW_TRACKING_PASSWORD'] = "9e8430736de495078537ce3796626d0cd9f65000"


# Load parameters from params.yaml
params = yaml.safe_load(open("params.yaml"))["train"]

def evaluate(data_path, model_path):
    data = pd.read_csv(data_path)
    X = data.drop(columns=["Outcome"])
    y = data["Outcome"]

    mlflow.set_tracking_uri("https://dagshub.com/prajwaldev20/machinelearningpipeline.mlflow")

    # load teh model from the disk 
    model = pickle.load(open(model_path, 'rb'))

    predictions = model.predict(X)
    accuracy = accuracy_score(y, predictions)

    # log mertics to mlflow
    mlflow.log_metric("accuracy", accuracy)
    print(f"Model Accuracy is: {accuracy}")

if __name__=="__main__":
    evaluate(params["data"], params["model"])