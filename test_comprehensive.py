import requests
import json

# Test the API with multiple sample data points
test_cases = [
    {
        "name": "Sample from README",
        "data": {"items": [{"variance": 3.6216, "skewness": 8.6661, "curtosis": -2.8073, "entropy": -0.44699}]}
    },
    {
        "name": "Another sample",
        "data": {"items": [{"variance": -2.0, "skewness": 3.0, "curtosis": 0.5, "entropy": -1.2}]}
    },
    {
        "name": "Multiple predictions",
        "data": {"items": [
            {"variance": 3.6216, "skewness": 8.6661, "curtosis": -2.8073, "entropy": -0.44699},
            {"variance": -2.0, "skewness": 3.0, "curtosis": 0.5, "entropy": -1.2}
        ]}
    }
]

print("Testing the Decision Tree Banknote Classifier API...")
print("="*50)

for i, test_case in enumerate(test_cases):
    try:
        print(f"\nTest {i+1}: {test_case['name']}")
        response = requests.post("http://127.0.0.1:8000/predict", json=test_case['data'])
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Predictions: {result['predictions']}")
            if result['probabilities']:
                print(f"Probabilities: {result['probabilities']}")
            
            # Interpret the results
            for j, pred in enumerate(result['predictions']):
                interpretation = "Genuine" if pred == 1 else "Forged"
                print(f"  Sample {j+1}: {interpretation} banknote")
        else:
            print(f"Error: {response.text}")
            
    except Exception as e:
        print(f"Error in test {i+1}: {e}")

print("\n" + "="*50)
print("Test completed!")