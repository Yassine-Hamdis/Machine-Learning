# test_request.py
import requests

url = "http://127.0.0.1:5000/predict"

sample_input = {
    "features": [5.1, 3.5, 1.4, 0.2]  # Example from Iris dataset
}

response = requests.post(url, json=sample_input)

print("Server response:", response.json())
