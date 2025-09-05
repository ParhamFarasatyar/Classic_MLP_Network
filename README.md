# 🧠 Classic MLP Classifier (PyTorch)

This project implements a **Multi-Layer Perceptron (MLP)** using **PyTorch** to perform classification tasks on a custom dataset.  
It covers the entire pipeline from data preprocessing to training, evaluation, and visualization.

---

## 📊 Overview

The MLP consists of:
- **Input Layer:** Size equal to the number of features in the dataset  
- **Hidden Layer:** 16 neurons with Tanh activation  
- **Output Layer:** Matches the number of classes in the dataset  

The model is trained using **Cross-Entropy Loss** and the **Adam optimizer**.  

---

## 📂 Dataset

The dataset (`Dataset.csv`) contains labeled data with multiple features (numeric).  
It is split into **training (70%)** and **test (30%)** subsets, and features are normalized using `StandardScaler`.

---

## ⚙️ Features

✅ **PyTorch MLP implementation**  
✅ **Data Preprocessing** (Normalization + Train/Test split)  
✅ **Training Loop** with Backpropagation  
✅ **Loss Function:** Cross-Entropy  
✅ **Optimizer:** Adam (configurable)  
✅ **Model Evaluation** with Accuracy Metric  
✅ **Decision Boundary Visualization** using Matplotlib  

---
