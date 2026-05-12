from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import torch
import pandas as pd
import matplotlib.pyplot as plt
import io

from models.model import ECGModel

app = FastAPI()

INPUT_SIZE = 140  


model = ECGModel(INPUT_SIZE)
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()



class InputData(BaseModel):
    data: list[float]


@app.post("/predict")
def predict(input: InputData):
    try:
        if len(input.data) != INPUT_SIZE:
            return {"error": f"Expected {INPUT_SIZE} values, got {len(input.data)}"}

        x = torch.tensor(input.data, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            output = model(x)

        return {"prediction": int(output.argmax().item())}

    except Exception as e:
        return {"error": str(e)}



@app.post("/predict_csv")
def predict_csv(file: UploadFile = File(...)):
    try:
        df = pd.read_csv(file.file)

        print("Original shape:", df.shape)

        #
        if df.shape[1] == INPUT_SIZE + 1:
            df = df.iloc[:, :-1]

        print("After cleaning:", df.shape)

        # Validate
        if df.shape[1] != INPUT_SIZE:
            return {"error": f"Expected {INPUT_SIZE} features, got {df.shape[1]}"}

        
        df = df.dropna()
        df = df.astype(float)

        x = torch.tensor(df.values, dtype=torch.float32)

        with torch.no_grad():
            outputs = model(x)
            preds = outputs.argmax(dim=1).tolist()

        return {
            "predictions": preds,
            "num_samples": len(preds)
        }

    except Exception as e:
        return {"error": str(e)}



@app.post("/predict_csv_visual")
def predict_csv_visual(file: UploadFile = File(...)):
    try:
        df = pd.read_csv(file.file)

        print("Original shape:", df.shape)

        # 🔥 Auto-remove label column
        if df.shape[1] == INPUT_SIZE + 1:
            df = df.iloc[:, :-1]

        print("After cleaning:", df.shape)

        # Validate
        if df.shape[1] != INPUT_SIZE:
            return {"error": f"Expected {INPUT_SIZE} features, got {df.shape[1]}"}

        # Clean data
        df = df.dropna()
        df = df.astype(float)

        x = torch.tensor(df.values, dtype=torch.float32)

        with torch.no_grad():
            preds = model(x).argmax(dim=1).numpy()

        # 📊 Create graph
        plt.figure()
        plt.bar(range(len(preds)), preds)
        plt.xlabel("Sample Index")
        plt.ylabel("Predicted Class")
        plt.title("ECG Predictions")

        buf = io.BytesIO()
        plt.savefig(buf, format="png")
        buf.seek(0)
        plt.close()

        return StreamingResponse(buf, media_type="image/png")

    except Exception as e:
        return {"error": str(e)}