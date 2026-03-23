# Distributed Machine Learning Pipeline with PySpark

from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator

def main():
    # Initialize Spark session
    spark = SparkSession.builder \
        .appName("Distributed ML Pipeline") \
        .getOrCreate()

    # Load dataset
    data = spark.read.csv("data/dataset.csv", header=True, inferSchema=True)

    # Feature engineering
    feature_columns = [col for col in data.columns if col != "label"]
    assembler = VectorAssembler(inputCols=feature_columns, outputCol="features")
    data = assembler.transform(data)

    # Split data into training and testing sets
    train_data, test_data = data.randomSplit([0.8, 0.2], seed=42)

    # Train a Linear Regression model
    lr = LinearRegression(featuresCol="features", labelCol="label")
    model = lr.fit(train_data)

    # Evaluate the model
    predictions = model.transform(test_data)
    evaluator = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse")
    rmse = evaluator.evaluate(predictions)
    print(f"Root Mean Squared Error (RMSE): {rmse}")

    # Stop Spark session
    spark.stop()

if __name__ == "__main__":
    main()
