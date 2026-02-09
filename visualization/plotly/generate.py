import pandas as pd
import numpy as np
from faker import Faker
import random

# Initialize Faker
fake = Faker()

# Set seed for reproducibility
Faker.seed(0)
np.random.seed(0)
random.seed(0)

# Generate a large synthetic dataset
num_records = 5000  # Large dataset

def generate_customer():
    gender = random.choice(["Male", "Female"])
    age = np.random.randint(18, 70)
    income = np.random.randint(15, 150)
    score = np.random.randint(1, 101)
    country = fake.country()
    profession = random.choice(["Engineer", "Doctor", "Artist", "Lawyer", "Teacher", "Student", "Manager", "Developer"])
    return {
        "CustomerID": fake.unique.random_int(min=10000, max=99999),
        "Name": fake.name(),
        "Gender": gender,
        "Age": age,
        "Annual Income (k$)": income,
        "Spending Score (1-100)": score,
        "Country": country,
        "Profession": profession,
    }

# Generate DataFrame
large_df = pd.DataFrame([generate_customer() for _ in range(num_records)])

# Save to CSV
file_path = "/mnt/data/large_customers_dataset.csv"
large_df.to_csv(file_path, index=False)

file_path
