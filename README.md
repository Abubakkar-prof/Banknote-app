## Banknote Model API

This is a small FastAPI app that serves predictions from your existing `banknote_model.joblib` file.

### How to set up

1. **Create and activate a virtualenv** (optional but recommended):

```bash
python -m venv .venv
.venv\Scripts\activate  # on Windows PowerShell
```

2. **Install dependencies**:

```bash
pip install -r requirements.txt
```

3. **Run the API server**:

```bash
uvicorn app:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

### Endpoints

- **GET `/`**  
  Health check endpoint. Returns a simple JSON message.

- **POST `/predict`**  
  Predict banknote authenticity for one or more items.

  Example request body:

```json
{
  "items": [
    { "variance": 3.6216, "skewness": 8.6661, "curtosis": -2.8073, "entropy": -0.44699 }
  ]
}
```

Example response:

```json
{
  "predictions": [1],
  "probabilities": [[0.02, 0.98]]
}
```

If your model expects different input features or a different field order, update the `BanknoteFeatures` model and the `feature_matrix` construction in `app.py`.




