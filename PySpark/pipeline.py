from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml import Pipeline

# Start Spark session
spark = SparkSession.builder.appName("TitanicMLPipeline").getOrCreate()

# Load dataset
df = spark.read.csv("titanic.csv", header=True, inferSchema=True)

# Step 1: Handle categorical variable 'Sex'
sex_indexer = StringIndexer(inputCol="Sex", outputCol="SexIndex")

# Step 2: Choose features we want to use
feature_cols = ["Age", "Fare", "SexIndex"]

# Step 3: Assemble features into a single vector column
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

# Step 4: Define the Logistic Regression model
lr = LogisticRegression(labelCol="Survived", featuresCol="features")

# Step 5: Create the pipeline
pipeline = Pipeline(stages=[sex_indexer, assembler, lr])

# Step 6: Train-test split
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

# Step 7: Fit pipeline on training data
model = pipeline.fit(train_df)

# Step 8: Make predictions 
predictions = model.transform(test_df)

# Show predictions
predictions.select("Name", "Survived", "prediction", "probability").show()

# Stop Spark
spark.stop()
