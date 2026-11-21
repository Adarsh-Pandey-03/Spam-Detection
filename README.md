
# SMS Spam Detection using Machine Learning

## Project Overview

This project focuses on detecting spam and legitimate SMS messages using Machine Learning classification algorithms.

The project uses Natural Language Processing (NLP) techniques to convert text messages into numerical features using TF-IDF (Term Frequency-Inverse Document Frequency).

Four Machine Learning algorithms are implemented and compared:

1. Logistic Regression
2. Naive Bayes (MultinomialNB)
3. Support Vector Machine (SVC)
4. Random Forest Classifier

The project also includes model evaluation, cross-validation, confusion matrices, and feature importance analysis to understand how different algorithms classify SMS messages.

## Dataset

The project uses the SMS Spam Collection dataset.

The dataset contains two columns:

- **Label:** Message category (ham or spam).
- **Message:** Actual SMS text.

Labels:
- Ham: Legitimate messages.
- Spam: Unwanted or promotional messages.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- TF-IDF Vectorization

## Machine Learning Algorithms

### 1. Logistic Regression
A supervised classification algorithm used to classify SMS messages into spam and ham categories.

Feature importance is calculated using model coefficients.

### 2. Naive Bayes
Multinomial Naive Bayes is used for text classification based on word probabilities.

Feature importance is calculated using the difference between spam and ham log probabilities.

### 3. Support Vector Machine (SVC)
SVC is used to find an optimal decision boundary between spam and legitimate messages.

Feature importance can be extracted using coefficients when a linear kernel is used.

### 4. Random Forest Classifier
Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve classification performance.

Feature importance is calculated using the model's built-in feature_importances_ attribute.

## Project Workflow

1. Load the SMS Spam Collection dataset.
2. Perform data exploration.
3. Check missing values and duplicate records.
4. Remove duplicate records.
5. Separate messages and labels.
6. Split the dataset into training and testing sets.
7. Convert text messages into numerical features using TF-IDF.
8. Train four Machine Learning classification models.
9. Predict spam and ham messages.
10. Evaluate model performance.
11. Perform cross-validation.
12. Generate confusion matrices.
13. Calculate and visualize feature importance.

## Model Evaluation Metrics

The following metrics are used to evaluate model performance:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Cross-Validation Score

## Feature Importance Analysis

Feature importance is calculated to identify which words contribute most to spam and ham classification.

Different techniques are used for different algorithms:

| Algorithm | Feature Importance Method |
|---|---|
| Logistic Regression | Absolute coefficients |
| Naive Bayes | Difference in log probabilities |
| Linear SVC | Absolute coefficients |
| Random Forest | Built-in feature importance |

The top 20 important features are extracted for each model.

## Project Structure

SMS-Spam-Detection/
│
├── SMSSpamCollection
├── SMSSpamCollection.csv
├── train.py
├── requirements.txt
└── README.md

## Installation and Setup

### Step 1: Clone the repository

git clone YOUR_REPOSITORY_URL

### Step 2: Navigate to the project folder

cd SMS-Spam-Detection

### Step 3: Install dependencies

pip install -r requirements.txt

### Step 4: Run the project

python main.py

## Results

The project compares four Machine Learning algorithms based on their classification performance.

The evaluation results help identify which algorithm performs best for SMS spam detection.

Feature importance analysis also provides insights into the words that influence spam classification.

## Future Improvements

- Build an interactive web application using Streamlit.
- Add a user input feature for real-time SMS classification.
- Implement SHAP for model explainability.
- Compare additional Machine Learning algorithms.
- Perform hyperparameter tuning.
- Improve feature extraction using advanced NLP techniques.

## Author
Adarsh Pandey
Machine Learning Project - SMS Spam Detection
