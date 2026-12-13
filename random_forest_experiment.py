import pandas as pd
import numpy as np

from mysklearn import myevaluation
from mysklearn.myclassifiers import MyRandomForestClassifier


df = pd.read_csv(
    "input_data/diabetes_binary_health_indicators_BRFSS2015.csv"
)

# Select the attributes used to predict diabetes.
features = [
    "Age",
    "Sex",
    "BMI",
    "HighBP",
    "HighChol",
    "GenHlth",
    "PhysActivity",
    "Smoker"
]

# Convert the selected attributes into a list of lists.
X = df[features].astype(int).values.tolist()

# Store the class labels in a separate list.
# 0 means no diabetes, and 1 means prediabetes or diabetes.
y = df["Diabetes_binary"].astype(int).tolist()

# Create three stratified folds.
# Each fold has approximately the same class distribution.
folds = myevaluation.stratified_kfold_split(
    X, y,
    n_splits=3,
    random_state=42,
    shuffle=True
)

# Use the first fold to create the remainder and test sets.
# Two-thirds are used for training and one-third for testing.
train_indices, test_indices = folds[0]

X_train = [X[i] for i in train_indices]
y_train = [y[i] for i in train_indices]

X_test = [X[i] for i in test_indices]
y_test = [y[i] for i in test_indices]

# Check the size of each dataset.
print("Total instances:", len(X))
print("Remainder set:", len(X_train))
print("Test set:", len(X_test))

# Check the class distribution in each set.
print("\nOriginal dataset:")
print("Class 0:", y.count(0))
print("Class 1:", y.count(1))

print("\nRemainder set:")
print("Class 0:", y_train.count(0))
print("Class 1:", y_train.count(1))

print("\nTest set:")
print("Class 0:", y_test.count(0))
print("Class 1:", y_test.count(1))