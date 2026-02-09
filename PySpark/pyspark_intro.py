from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Create SparkSession
spark = SparkSession.builder.appName("TitanicAnalysis").getOrCreate()

# Load CSV with header and infer schema
df = spark.read.csv("titanic.csv", header=True, inferSchema=True)

# Show the dataset
print("Full Dataset:")
df.show()

# Filter passengers older than 30
print("Passengers older than 30:")
df.filter(df.Age > 30).show()

# Average fare paid by survivors
print("Average fare of survivors:")
avg_fare = df.filter(df.Survived == 1).agg(F.avg("Fare").alias("avg_fare"))
avg_fare.show()

# Count by Embarked location
print("Passenger count by Embarked port:")
df.groupBy("Embarked").count().show()

# Stop Spark session
spark.stop()
