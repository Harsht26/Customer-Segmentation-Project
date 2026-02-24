# 📊 Customer Segmentation using Machine Learning

## 📌 Project Overview
This project performs customer segmentation using unsupervised machine learning techniques. 
The objective is to group customers based on purchasing behavior and demographic information to help businesses design targeted marketing strategies.

---

## 🚀 Features
- Data Cleaning & Preprocessing
- Feature Engineering (TotalSpend, TotalPurchases, Age)
- Data Scaling using StandardScaler
- Dimensionality Reduction using PCA
- Clustering using KMeans (Model Selected after comparison)
- Cluster Evaluation using Silhouette Score
- Interactive Web App using Streamlit
- CSV/Excel Upload & Cluster Prediction
- Downloadable Output File

---

## 🛠 Technologies Used
- Python
- Pandas & NumPy
- Scikit-learn
- Matplotlib & Seaborn
- Streamlit
- Joblib

---

## 🧠 Machine Learning Approach
Three clustering algorithms were tested:
- KMeans
- DBSCAN
- Hierarchical Clustering

After evaluating performance using Silhouette Score and cluster separation analysis, 
KMeans was selected as the final model due to better cluster stability and interpretability.

---

## 📊 Output
- Each customer is assigned a Predicted_Cluster label.
- Cluster distribution visualization.
- PCA-based 2D cluster visualization.
- Downloadable clustered dataset.

---

## ▶️ How to Run the Project

1. Install dependencies:
