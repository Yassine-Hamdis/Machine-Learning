import pandas as pd
import psycopg2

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
        
query = "SELECT * FROM customers;"

df = pd.read_sql_query(query, conn)

print(df.head())

conn.close()




from sqlalchemy import create_engine

# Create SQLAlchemy engine
engine = create_engine('postgresql+psycopg2://your_username:your_password@localhost/your_database')

data = {
    "customer_id": [101, 102, 103],
    "name": ["Alice", "Bob", "Charlie"],
    "country": ["France", "Germany", "Morocco"]
}

df = pd.DataFrame(data)

# Write DataFrame back to table 'customers_cleaned' (replace or append)
df.to_sql('customers_cleaned', engine, if_exists='replace', index=False)
########################################################
import psycopg2

conn = psycopg2.connect(
    dbname="your_database",
    user="your_user",
    password="your_pass",
    host="localhost",
    port="5432"
)

cur = conn.cursor()

# Delete from customers where customer_id = 101
cur.execute("DELETE FROM customers WHERE customer_id = %s", (101,))

conn.commit()
cur.close()
conn.close()