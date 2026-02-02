# MNIST CNN Deployment with Docker

This repository demonstrates an **end-to-end machine learning workflow**:
training a CNN model on the MNIST dataset (via a Kaggle competition) and deploying
the trained model locally using **Docker** for inference.

---

## 📌 Project Overview

- **Dataset**: MNIST handwritten digits  
- **Training source**: Kaggle competition  
  👉 https://www.kaggle.com/competitions/digit-recognizer
- **Model**: Convolutional Neural Network (CNN)
- **Framework**: PyTorch
- **Deployment**: Local Docker container
- **Inference**: Python-based prediction interface

---

## 🧠 Model Training

The model is trained using the Kaggle *Digit Recognizer* competition dataset.

Training details:
- Input: 28×28 grayscale images
- Task: Digit classification (0–9)
- Loss: Cross-entropy
- Optimizer: Adam
- Output: Trained CNN weights saved for inference

The full training pipeline and experiments are documented in:

