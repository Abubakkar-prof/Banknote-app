import joblib
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List


class BanknoteFeatures(BaseModel):
    """
    Input schema for a single banknote.

    Adjust the field names and types here if your model expects different features.
    Common Banknote Authentication dataset features:
      - variance
      - skewness
      - curtosis
      - entropy
    """

    variance: float
    skewness: float
    curtosis: float
    entropy: float


class BanknoteBatch(BaseModel):
    items: List[BanknoteFeatures]


app = FastAPI(title="Banknote Classifier", version="1.0.0")

# Serve static files (for CSS / JS)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.on_event("startup")
def load_model():
    """
    Load the trained model once when the app starts.
    """
    global model
    model = joblib.load("banknote_model.joblib")


@app.get("/", response_class=HTMLResponse)
def root():
    """
    Serve the main HTML page.
    """
    return FileResponse("index.html")


@app.post("/predict")
def predict(batch: BanknoteBatch):
    """
    Predict authenticity for one or more banknotes.

    Returns 1 for genuine and 0 for forged (convention used in typical datasets).
    """
    feature_matrix = [
        [item.variance, item.skewness, item.curtosis, item.entropy] for item in batch.items
    ]

    preds = model.predict(feature_matrix)
    # If the model has predict_proba, also return probabilities for more insight
    probs = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(feature_matrix).tolist()

    return {
        "predictions": preds.tolist(),
        "probabilities": probs,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)


