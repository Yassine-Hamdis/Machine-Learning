from faker import Faker
import psycopg2
from psycopg2.extras import execute_values
import random

#pip install Faker psycopg2-binary
fake = Faker()

# Connect to your PostgreSQL database
try :
    conn = psycopg2.connect(
        dbname='db',
        user='postgres',
        password='postgres',
        host='localhost',
        port='5432'
    )
except Exception as e:
        print("Error is here :", e)
    
cur = conn.cursor()

# Generate fake customers
def generate_customers(n=100):
    customers = []
    for _ in range(n):
        first_name = fake.first_name()
        last_name = fake.last_name()
        email = fake.email()
        phone = fake.phone_number()
        signup_date = fake.date_between(start_date='-2y', end_date='today')
        country = fake.country()
        age = random.randint(18, 80)
        is_active = random.choice([True, False])
        customers.append((first_name, last_name, email, phone, signup_date, country, age, is_active))
    return customers

try :
    customers_data = generate_customers(100)
except Exception as e:
        print("Error is here :", e)

# Insert data into the customers table
insert_query = """
    INSERT INTO customers 
    (first_name, last_name, email, phone, signup_date, country, age, is_active) 
    VALUES %s
"""
try :
    execute_values(cur, insert_query, customers_data)
    conn.commit()
    cur.close()
    conn.close()

    print("Inserted 100 fake customers successfully!")

except Exception as e:
        print("Error 3 is here :", e)

