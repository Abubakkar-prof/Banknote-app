import requests
import json

# Test the API with sample data
test_data = {
    "items": [
        {"variance": 3.6216, "skewness": 8.6661, "curtosis": -2.8073, "entropy": -0.44699}
    ]
}

try:
    response = requests.post("http://127.0.0.1:8000/predict", json=test_data)
    print("Status Code:", response.status_code)
    print("Response:", response.json())
except Exception as e:
    print(f"Error: {e}")