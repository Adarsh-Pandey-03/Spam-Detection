# Logistic Regression
# Naive Bayes
# SVM
# Random Forest

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier



# ===================================
# data loading
# ===================================
df=pd.read_csv("SMSSpamCollection",
               sep="\t",
               header=None,
               names=["Label","Message"])
df.to_csv("SMSSpamCollection.csv",
           index=False)

print("First Data:")
print(df.head())

print(f"Rows:{df.shape[0]} Column:{df.shape[1]}")

print("Duplicate rows:", df.duplicated().sum())

df=df.drop_duplicates()

print("After cleaning dataset:")
print("Duplicate rows:", df.duplicated().sum())

print("\nStatistics of data:")
print(df.describe())

print("\nInfo of data:")
print(df.info())

print("\nTotal null values:")
print(df.isnull().sum())

# ============================
# features
# =============================
X=df["Message"]
y=df["Label"]

# ===============================
# Train Test Split
# ===============================
X_train,X_test,y_train,y_test=train_test_split(X,
                                              y,
                                              test_size=0.2,
                                              random_state=42,
                                              stratify=y
                                              )

# =============================================================
# Vectorization and Model using Pipeline
# =============================================================
logistic_model=Pipeline([
    ("TF_IDF_vectorizer",TfidfVectorizer()),
    ("model",LogisticRegression(max_iter=1000))
])

#===========================================================
# MODEL TRAINING AND MODEL EVALUATION
# ==========================================================

# ================================================================
# Model 1: Logistic Regression
# ================================================================

logistic_model.fit(X_train,y_train)
logistic_y_pred=logistic_model.predict(X_test)

print("\n=========================================================")
print("Logistic Regression")
print("===========================================================")

print("Accuracy:",accuracy_score(y_test,logistic_y_pred))
print("Precision:",precision_score(y_test,logistic_y_pred,pos_label="spam"))
print("Recall:",recall_score(y_test,logistic_y_pred,pos_label="spam"))
print("f1:",f1_score(y_test,logistic_y_pred,pos_label="spam"))

# ---------------------------------------------
# Classification Report & Confusion Matrix
# ---------------------------------------------

print("\nClassification Report:")
print(classification_report(y_test,logistic_y_pred))

print("\nConfusion Matrix:")
logistic_conf_matrix=confusion_matrix(y_test,logistic_y_pred)
print(logistic_conf_matrix)

#------------------------------------------------
# Cross Validation
# ----------------------------------------------- 

print("\ncross validation:")
logistic_cross=cross_val_score(
    logistic_model,
    X_train,
    y_train,
    cv=5
)
print(logistic_cross.mean())

# ================================================================
# Model 2: Naive Bayes
# ================================================================
naive_bayes_model=Pipeline([
    ("TF_IDF",TfidfVectorizer()),
    ("model",MultinomialNB())
    ])
naive_bayes_model.fit(X_train,y_train)
naive_y_pred=naive_bayes_model.predict(X_test)

print("\n============================================================")
print("Naive Bayes")
print("==============================================================")

print("Accuracy:", accuracy_score(y_test,naive_y_pred))
print("Precision:", precision_score(y_test,naive_y_pred,pos_label="spam"))
print("Recall:", recall_score(y_test,naive_y_pred,pos_label="spam"))
print("F1:", f1_score(y_test,naive_y_pred,pos_label="spam"))

# ---------------------------------------------
# Classification Report & Confusion Matrix
# ---------------------------------------------

print("\nclassification report:")
print(classification_report(y_test,naive_y_pred))

print("\nconfusion matrix:")
naive_confo_matrix=confusion_matrix(y_test,naive_y_pred)
print(naive_confo_matrix)

#------------------------------------------------
# Cross Validation
# ----------------------------------------------- 

print("\ncross validation:")
naive_score=cross_val_score(
    naive_bayes_model,
    X_train,
    y_train,
    cv=5
)
print(naive_score.mean())

# =================================================================
# 3.Support Vector Machine
# =================================================================

suppor_vector_model=Pipeline([
    ("TF_IDF", TfidfVectorizer()),
    ("model", SVC(kernel="linear"))
])

suppor_vector_model.fit(X_train,y_train)
svc_y_pred=suppor_vector_model.predict(X_test)

print("\n===========================================================")
print("Support Vector Machine")
print("=============================================================")

print("Accuracy:",accuracy_score(y_test,svc_y_pred))
print("Precision:",precision_score(y_test,svc_y_pred,pos_label="spam"))
print("Recall:",recall_score(y_test,svc_y_pred,pos_label="spam"))
print("F1 score:",f1_score(y_test,svc_y_pred,pos_label="spam"))

# ---------------------------------------------
# Classification Report & Confusion Matrix
# ---------------------------------------------

print("classification report:")
print(classification_report(y_test,svc_y_pred))

print("confusion matix:")
svc_confo_matrix=confusion_matrix(y_test,svc_y_pred)
print(svc_confo_matrix)

#------------------------------------------------
# Cross Validation
# ----------------------------------------------- 

print("\ncross validation:")
svc_cross=cross_val_score(
    suppor_vector_model,
    X_train,
    y_train,
    cv=5
)
print(svc_cross.mean())

# ===============================================
# 4. Random Forest
# ===============================================

random_forest_model=Pipeline([
    ("TF_IDF",TfidfVectorizer()),
    ("model",RandomForestClassifier())
])

random_forest_model.fit(X_train,y_train)
random_y_pred=random_forest_model.predict(X_test)

print("\n=======================================")
print("Random Forest Classifier")
print("=======================================")

print("Accuracy:", accuracy_score(y_test,random_y_pred))
print("Precision:", precision_score(y_test,random_y_pred,pos_label="spam"))
print("Recall:", recall_score(y_test,random_y_pred,pos_label="spam"))
print("F1:", f1_score(y_test,random_y_pred,pos_label="spam"))

# ---------------------------------------------
# Classification Report & Confusion Matrix
# ---------------------------------------------

print("classification report:")
print(classification_report(y_test,random_y_pred))

print("Confusion Matrix:")
random_confo_matrix=confusion_matrix(y_test,random_y_pred)
print(random_confo_matrix)

# =====================================
# Cross validation
# =====================================

print("\n Cross validation:")
random_cross=cross_val_score(
    random_forest_model,
    X_train,
    y_train,
    cv=5
)
print(random_cross.mean())

# ==============================================================
# Confusion Matrix Graph Representaion 
# ==============================================================

# ------------------------------------
# 1. logistic regression
# ------------------------------------
fig,axes=plt.subplots(1,4,figsize=(18,6))
sns.heatmap(
    logistic_conf_matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Spam","Spam"],
    yticklabels=["Not Spam","Spam"],
    ax=axes[0]
)
axes[0].set_title("Logistic Regression")
axes[0].set_xlabel("predicted value")
axes[0].set_ylabel("Actual value")

# ------------------------------------
# 2. Naive Bayes 
# ------------------------------------

sns.heatmap(
    naive_confo_matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Spam","Spam"],
    yticklabels=["Not Spam","Spam"],
    ax=axes[1]
)
axes[1].set_title("Naive Bayes")
axes[1].set_xlabel("Predicted Value")
axes[1].set_ylabel("Actual value")

# ------------------------------------
# 3. Support Vector Classifier 
# ------------------------------------

sns.heatmap(
    svc_confo_matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Spam","Spam"],
    yticklabels=["Not Spam","Spam"],
    ax=axes[2]
)
axes[2].set_title("Support vector")
axes[2].set_xlabel("Predicted value")
axes[2].set_ylabel("Actual value")

# ---------------------------------- 
# 4. Random Forest Classifier
# ----------------------------------

sns.heatmap(
    random_confo_matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Spam", "Spam"],
    yticklabels=["Not Spam", "Spam"],
    ax=axes[3]
)
axes[3].set_title("Random forest")
axes[3].set_xlabel("Prediction value")
axes[3].set_ylabel("Actual value")

plt.tight_layout()
# plt.show()

# ============================================================
# Feature Importance
# ============================================================

print("\n==============================================================")
print("Feature Importance")
print("================================================================")

# 1. Logistic regression
# ----------------------------------

print("\n============================================================")
print("Logistic regression")
print("============================================================")

# getting logistic model and vectorizer from pipeline

lr=logistic_model.named_steps["model"]
tfidf=logistic_model.named_steps["TF_IDF_vectorizer"]

logistic_feature_importance = pd.DataFrame({
    "Feature": tfidf.get_feature_names_out(),
    "Importance": np.abs(lr.coef_[0])
})
logistic_feature_importance=logistic_feature_importance.sort_values(
    by="Importance",
    ascending=False
)
print(logistic_feature_importance.head(20))

# 2. Naive Bayes
# --------------------------------------

print("\n============================================")
print("Naive Bayes")
print("============================================")

# getting naive bayes model and vectorizer from pipeline

nb=naive_bayes_model.named_steps["model"]
tfidf_naive=naive_bayes_model.named_steps["TF_IDF"]

naive_bayes_feature_importance=pd.DataFrame({
    "Feature": tfidf_naive.get_feature_names_out(),
    "Spam_Probability": np.exp(nb.feature_log_prob_[1]),
    "Ham_Probability": np.exp(nb.feature_log_prob_[0]),
    "Importance": np.abs(
        nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
    )
})
naive_bayes_feature_importance = naive_bayes_feature_importance.sort_values(
    by="Importance",
    ascending=False
)
print(naive_bayes_feature_importance.head(20))

# 3. Support vector classifier
# -------------------------------------

print("\n============================================")
print("Support vector classifier")
print("============================================")

# getting naive bayes model and vectorizer from pipeline

svc=suppor_vector_model.named_steps["model"]
tfidf_svc=suppor_vector_model.named_steps["TF_IDF"]

svc_coefficients = svc.coef_.toarray().flatten()
svc_feature_importance=pd.DataFrame({
    "Feature":tfidf_svc.get_feature_names_out(),
    "Importance":np.abs(svc_coefficients)
})
svc_feature_importance=svc_feature_importance.sort_values(
    by="Importance",
    ascending=False
)
print(svc_feature_importance.head(20))

# 4. Random Forest Classifier
# ------------------------------------

print("\n============================================")
print("Random Forest Classifier")
print("============================================")

# getting naive bayes model and vectorizer from pipeline

rf=random_forest_model.named_steps["model"]
tfidf_rf=random_forest_model.named_steps["TF_IDF"]

random_forest_feature_importance = pd.DataFrame({
    "Feature": tfidf_rf.get_feature_names_out(),
    "Importance": rf.feature_importances_
})
random_forest_feature_importance = random_forest_feature_importance.sort_values(
    by="Importance",
    ascending=False
)
print(random_forest_feature_importance.head(20))