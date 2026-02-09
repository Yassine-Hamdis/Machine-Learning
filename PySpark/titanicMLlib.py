from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import LogisticRegression 
from pyspark.ml.evaluation import BinaryClassificationEvaluator

spark = SparkSession.builder.appName('Titanic_MLlib_Pipeline').getOrCreate()

# Load dataset
df = spark.read.csv("titanic_mock.csv", header=True, inferSchema=True)

# Drop rows with missing target
df = df.dropna(subset=["Survived"])

# Fill missing numeric values
df = df.fillna({"Age": df.agg({"Age": "mean"}).first()[0],
                "Fare": df.agg({"Fare": "mean"}).first()[0]})

# Fill missing categorical values
df = df.fillna({"Embarked": "S"})

# Convert categorical columns to numeric
sex_indexer = StringIndexer(inputCol="Sex", outputCol="SexIndex")
embarked_indexer = StringIndexer(inputCol="Embarked", outputCol="EmbarkedIndex")

# One-hot encode them
encoder = OneHotEncoder(inputCols=["SexIndex", "EmbarkedIndex"],
                        outputCols=["SexVec", "EmbarkedVec"])

# Assemble features into one vector
assembler = VectorAssembler(
    inputCols=["Pclass", "Age", "SibSp", "Parch", "Fare", "SexVec", "EmbarkedVec"],
    outputCol="features"
)

# model
lr = LogisticRegression(featuresCol="features", labelCol="Survived")

# Pipeline 
pipeline = Pipeline(stages=[sex_indexer, embarked_indexer, encoder, assembler, lr])

# Train-test split
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

# train the model
model = pipeline.fit(train_df)

#Evaluate
predictions = model.transform(test_df)
predictions.select("Survived", "prediction", "probability").show(5, truncate=False)

evaluator = BinaryClassificationEvaluator(labelCol="Survived", metricName="areaUnderROC")

roc_auc = evaluator.evaluate(predictions)
print("ROC-AUC:", roc_auc)
