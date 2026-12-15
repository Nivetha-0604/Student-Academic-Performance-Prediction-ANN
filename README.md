# Student Academic Performance Prediction Using Artificial Neural Networks (ANN)

## 📌 Project Overview

This project uses an Artificial Neural Network (ANN) to predict students' final mathematics grades based on their academic, personal and social information.

The model is trained using the Student Performance Dataset and predicts the final grade (G3) using previously recorded student information.

## 🎯 Project Objective

The main objective is to develop an ANN model that can predict student academic performance and understand the relationship between different student-related factors and final grades.

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## 📂 Dataset

**Dataset:** Student Performance Dataset

**Source:** UCI Machine Learning Repository

**File used:** `student-mat.csv`

- Total records: 395 students
- Total original columns: 33
- Target variable: G3 (Final Mathematics Grade)

The dataset contains student information such as age, study time, previous grades, family background and other academic-related factors.

## ⚙️ Project Workflow

1. Dataset loading
2. Data exploration and preprocessing
3. Separation of input features and target variable
4. Encoding categorical features
5. Feature scaling
6. Training and testing data splitting
7. ANN model architecture creation
8. Model training
9. Model evaluation
10. Student grade prediction
11. Model improvement using Dropout and Early Stopping
12. Visualization of results
13. Saving the trained ANN model

## 🧠 ANN Architecture

The project uses a Sequential Artificial Neural Network with the following architecture:

- Input Layer: 58 processed features
- Hidden Layer 1: 64 neurons with ReLU activation
- Dropout: 0.3
- Hidden Layer 2: 32 neurons with ReLU activation
- Dropout: 0.2
- Output Layer: 1 neuron

**Optimizer:** Adam

**Loss Function:** Mean Squared Error (MSE)

**Evaluation Metric:** Mean Absolute Error (MAE)

**Training:** Early Stopping with a patience of 15 epochs.

## 📊 Model Evaluation Results

The improved ANN model achieved the following results on the test dataset:

| Evaluation Metric | Result |
|---|---:|
| Mean Squared Error (MSE) | 6.4652 |
| Mean Absolute Error (MAE) | 1.6995 |

## 📈 Visualizations

The project includes three visualizations:

1. **Training vs Validation Loss** – Shows how the model's loss changes during training.
2. **Training vs Validation MAE** – Compares the mean absolute error during training and validation.
3. **Actual vs Predicted Grades** – Compares actual student grades with the grades predicted by the ANN model.

## 💾 Saved Model

The trained ANN model is saved in Keras format:

`student_performance_ann.keras`

This model can be loaded later without training it again.

## ▶️ How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd Student-Academic-Performance-Prediction-ANN
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Python program

```bash
python train.py
```

The program loads the dataset, preprocesses the data, trains and evaluates the ANN model, displays the visualizations and saves the trained model.

## 🏁 Conclusion

This project demonstrates the use of Artificial Neural Networks for predicting student academic performance.

The model learns patterns from student-related information and predicts final mathematics grades. Dropout and Early Stopping are used to improve the training process.

The project helped demonstrate practical applications of deep learning, data preprocessing, model evaluation and visualization.

---

**Project Type:** Deep Learning

**Algorithm:** Artificial Neural Network (ANN)

**Target:** Student Final Mathematics Grade Prediction
