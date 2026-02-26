# Early Disease Detection using LSTM Networks 🩺

This project demonstrates an approach to **early disease detection** using Long Short-Term Memory (LSTM) neural networks on simulated physiological time-series data (heart rate and SpO₂). The model is trained on "normal" patterns and then used to detect anomalies that could indicate potential health issues.[page:49]

It conceptually aligns with **Oracle Cloud Infrastructure (OCI) 2025** topics by showcasing how AI/ML workloads for healthcare can be prepared for cloud deployment (data preparation, model training, monitoring).[page:49]

---

## ✨ Key Features

- **Simulated physiological data**  
  Synthetic time-series data for heart rate and SpO₂ with trends, seasonality, noise, and injected anomalies (e.g., abnormal spikes or drops).[page:49]

- **Data preprocessing**  
  Uses `MinMaxScaler` to normalize features and prepares sliding time windows suitable for LSTM input.[page:49]

- **LSTM-based anomaly detection**  
  Sequential Keras LSTM model learns normal behavior and uses **reconstruction error** (difference between predicted and actual values) to flag anomalies.[page:49]

- **Feature engineering**  
  Simple temporal features like rolling means/minimums to provide more context to the model.[page:49]

- **Evaluation & visualization**  
  Plots training/validation loss, actual vs. predicted signals, and highlights anomaly regions.[page:49]

---

## 🛠️ Technologies Used

- **Python**  
- **Jupyter Notebook** (`Early_Disease_Detection.ipynb`)[page:49]  
- **Pandas** – Data manipulation and time-series handling[page:49]  
- **NumPy** – Numerical operations[page:49]  
- **Matplotlib** – Visualizations[page:49]  
- **Scikit-learn** – Preprocessing (`MinMaxScaler`, `train_test_split`)[page:49]  
- **TensorFlow / Keras** – LSTM model building and training[page:49]

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/rshambhavipillai/Early-Disease-Detection.git
cd Early-Disease-Detection
