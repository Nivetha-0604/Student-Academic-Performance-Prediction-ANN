
import pandas as pd
import os

os.makedirs("results", exist_ok=True)

# STEP 1: Load the dataset
data = pd.read_csv("student/student-mat.csv", sep=";")

print("DATASET LOADED SUCCESSFULLY!")

# STEP 2: Display first five rows
print("\nFIRST FIVE ROWS:")
print(data.head())

# STEP 3: Dataset dimensions
print("\nDATASET SHAPE:")
print(data.shape)

# STEP 4: Column names
print("\nCOLUMN NAMES:")
print(data.columns.tolist())

# STEP 5: Data types
print("\nDATA TYPES:")
print(data.dtypes)

# STEP 6: Missing values
print("\nMISSING VALUES:")
print(data.isnull().sum())

# STEP 7: Numerical statistics
print("\nNUMERICAL DATA STATISTICS:")
print(data.describe())

# STEP 8: Categorical values
print("\nSCHOOL DISTRIBUTION:")
print(data["school"].value_counts())

print("\nGENDER DISTRIBUTION:")
print(data["sex"].value_counts())

# STEP 9: Study time distribution
print("\nSTUDY TIME DISTRIBUTION:")
print(data["studytime"].value_counts().sort_index())

# STEP 10: Final grade distribution
print("\nFINAL GRADE DISTRIBUTION (G3):")
print(data["G3"].value_counts().sort_index())


# STEP 11: Separate input features and target
X = data.drop("G3", axis=1)
y = data["G3"]

print("\nINPUT FEATURES SHAPE:")
print(X.shape)

print("\nTARGET SHAPE:")
print(y.shape)


# STEP 12: Identify categorical and numerical columns
categorical_columns = X.select_dtypes(
    include=["object", "str"]
).columns

numerical_columns = X.select_dtypes(
    include=["number"]
).columns

print("\nCATEGORICAL COLUMNS:")
print(categorical_columns.tolist())

print("\nNUMERICAL COLUMNS:")
print(numerical_columns.tolist())


# STEP 13: Split dataset into training and testing data
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAINING DATA SHAPE:")
print(X_train.shape)

print("\nTESTING DATA SHAPE:")
print(X_test.shape)

print("\nTRAINING TARGET SHAPE:")
print(y_train.shape)

print("\nTESTING TARGET SHAPE:")
print(y_test.shape)


# STEP 14: Encode categorical data and scale numerical data
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ("num", StandardScaler(), numerical_columns)
    ]
)


# STEP 15: Fit preprocessing on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Apply the same preprocessing to testing data
X_test_processed = preprocessor.transform(X_test)

print("\nPROCESSED TRAINING DATA SHAPE:")
print(X_train_processed.shape)

print("\nPROCESSED TESTING DATA SHAPE:")
print(X_test_processed.shape)

# ANN MODEL CREATION


# STEP 12: IMPROVED ANN MODEL

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Create ANN model
model = Sequential()

# Input layer
model.add(Input(shape=(X_train_processed.shape[1],)))

# First hidden layer
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.3))

# Second hidden layer
model.add(Dense(32, activation='relu'))
model.add(Dropout(0.2))

# Output layer
model.add(Dense(1))

# Display model architecture
model.summary()


# STEP 13: COMPILE THE IMPROVED MODEL

model.compile(
    optimizer='adam',
    loss='mean_squared_error',
    metrics=['mean_absolute_error']
)

print("\nIMPROVED ANN MODEL COMPILED SUCCESSFULLY!")


# STEP 14: EARLY STOPPING

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True
)


# STEP 15: TRAIN THE IMPROVED ANN MODEL

history = model.fit(
    X_train_processed,
    y_train,
    epochs=100,
    batch_size=16,
    validation_split=0.2,
    callbacks=[early_stopping]
)

print("\nIMPROVED ANN MODEL TRAINING COMPLETED!")


# STEP 10: Evaluate the ANN model

test_loss, test_mae = model.evaluate(
    X_test_processed,
    y_test
)

print("\nANN MODEL EVALUATION RESULTS")
print("Test Loss (MSE):", test_loss)
print("Test Mean Absolute Error (MAE):", test_mae)


# STEP 11: Predict student final grades

import numpy as np
import pandas as pd

# Predict grades using testing data
y_pred = model.predict(X_test_processed)

# Convert predictions into 1D array
y_pred = y_pred.flatten()

# Compare actual and predicted grades
results = pd.DataFrame({
    'Actual Grade': y_test.values,
    'Predicted Grade': np.round(y_pred, 2)
})

print("\nACTUAL VS PREDICTED STUDENT GRADES")
print(results.head(15))


# STEP 16: VISUALIZE TRAINING AND VALIDATION LOSS

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.title('ANN Model - Training vs Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Mean Squared Error')

plt.legend()
plt.grid(True)
plt.savefig("results/training_validation_loss.png", dpi=300, bbox_inches="tight")
plt.show()


# Training vs Validation MAE

plt.figure(figsize=(10, 6))

plt.plot(history.history['mean_absolute_error'],
         label='Training MAE')

plt.plot(history.history['val_mean_absolute_error'],
         label='Validation MAE')

plt.title('ANN Model - Training vs Validation MAE')
plt.xlabel('Epochs')
plt.ylabel('Mean Absolute Error')

plt.legend()
plt.grid(True)
plt.savefig("results/training_validation_mae.png", dpi=300, bbox_inches="tight")
plt.show()


# STEP 18: ACTUAL VS PREDICTED GRADES

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.7, label='Predicted Grades')

# Ideal prediction line
plt.plot(
    [0, 20],
    [0, 20],
    color='red',
    linestyle='--',
    label='Perfect Prediction'
)

plt.title('ANN Model - Actual vs Predicted Student Grades')
plt.xlabel('Actual Grades')
plt.ylabel('Predicted Grades')

plt.legend()
plt.grid(True)
plt.savefig("results/actual_vs_predicted.png", dpi=300, bbox_inches="tight")
plt.show()

# STEP 19: SAVE TRAINED ANN MODEL

model.save("student_performance_ann.keras")

print("ANN Model saved successfully!")