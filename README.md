@'
# AIC354 - Machine Learning Fundamentals (Assignment 03)

**Course:** Machine Learning Fundamentals (AIC354)  
**Institution:** COMSATS University Islamabad, Sahiwal Campus  
**Instructor:** Raheela Shahzadi  
**Student:** Syed Moosa Raza  

---

## Overview

This repository contains the completed **Assignment 03** for *Machine Learning Fundamentals (AIC354)*, covering scenario-based analysis of **Unsupervised Clustering Algorithms** and **Artificial Neural Networks (ANN) with Backpropagation**.

- **Full Assignment Report:** [`Assignment-03.pdf`](./Assignment-03.pdf)

---

## 1. Introduction to Clustering

Clustering is an unsupervised machine learning technique that groups unlabeled data points based on similarity or spatial density without predefined class labels:

- **K-Means Clustering (Customer Segmentation):** Partitions data into K centroid-based clusters, using the Elbow Method and Silhouette Score to select K.
- **DBSCAN (Geographic Waste Complaint Hotspots):** Detects arbitrarily shaped dense regions using Epsilon and MinPts while isolating outliers as noise.
- **Hierarchical Clustering (Student Academic Grouping):** Builds nested cluster hierarchies visualized through a dendrogram, highlighting Single vs. Complete Linkage differences.

![Clustering Comparison Diagram](./Images/Clustering.png)

---

## 2. Introduction to Artificial Neural Networks & Backpropagation

Artificial Neural Networks (ANNs) learn complex non-linear patterns across input, hidden, and output layers:

- **Forward Propagation:** Input features are multiplied by weights, shifted by biases, and passed through non-linear activation functions to produce predictions.
- **Loss Calculation:** A loss function quantifies the error between predicted and actual outcomes.
- **Backpropagation & Gradient Descent:** Errors propagate backward via the chain rule to compute gradients and iteratively update weights and biases using a balanced learning rate.

![ANN and Backpropagation Diagram](./Images/ANN-Backpropagation.png)

---

## Key Concepts Learned

1. Selecting the right clustering algorithm based on cluster shape, outlier presence, and whether K is known in advance.
2. Interpreting Elbow curves, DBSCAN point types (core, border, noise), and dendrogram cut lines.
3. Solving credit assignment across hidden layers via forward propagation, loss functions, and backpropagation.
4. Tuning the learning rate to avoid slow convergence or unstable overshooting.

---

## Repository Structure

```text
AIC354-ML-Assignment/
├── README.md
├── Assignment-03.pdf
└── Images/
    ├── Clustering.png
    └── ANN-Backpropagation.png