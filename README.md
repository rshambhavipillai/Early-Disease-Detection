Early Disease Detection using LSTM Networks 🩺

This project demonstrates an approach to early disease detection by leveraging Long Short-Term Memory (LSTM) neural networks to identify anomalies in simulated physiological time-series data. The core idea is to train an LSTM model on "normal" physiological patterns and then flag significant deviations (anomalies) as potential indicators of health issues.

✨ Features


Simulated Physiological Data: Generates synthetic time-series data for heart rate and SpO2 with built-in trends, seasonality, and discrete anomalies.

Data Preprocessing: Includes steps for feature scaling (MinMaxScaler) to normalize data for neural network input.

Feature Engineering: Demonstrates simple temporal feature engineering (e.g., rolling means/mins) to provide context to the LSTM model.

LSTM Model for Anomaly Detection: Builds and trains a sequential LSTM model to learn the patterns of normal physiological data. Anomalies are detected based on the reconstruction error (difference between predicted and actual values).

Model Evaluation & Visualization: Provides metrics for model performance and visualizations of actual vs. predicted values, highlighting detected anomalies.

🛠️ Technologies Used
Python

Pandas: For data manipulation and time-series handling.

NumPy: For numerical operations.

Matplotlib: For data visualization.

Scikit-learn: For data preprocessing (e.g., MinMaxScaler, train_test_split).

TensorFlow / Keras: For building and training the LSTM neural network.

🚀 Getting Started
To run this project, you'll need Python installed along with the necessary libraries.

Clone the Repository:

git clone https://github.com/your-username/early-disease-detection.git
cd early-disease-detection

Install Dependencies:
It's recommended to use a virtual environment.

pip install pandas numpy matplotlib scikit-learn tensorflow

Run the Jupyter Notebook:
Open the Early_Disease_Detection (1).ipynb notebook in a Jupyter environment (e.g., Jupyter Lab, Jupyter Notebook, or Google Colab) and run all cells.

jupyter notebook "Early_Disease_Detection (1).ipynb"

📊 Data Simulation
The notebook begins by simulating physiological data:

num_samples: Defines the total number of data points (e.g., 5000 minutes of data).

time_index: Creates a minute-level timestamp for the data.

normal_hr & normal_spo2: Generates baseline heart rate and SpO2 readings with some natural variance and seasonality.

Synthetic Anomalies: Specific segments of the heart_rate and spo2 data are intentionally altered to simulate anomalous readings (e.g., sudden spikes in HR or drops in SpO2).

This simulated data allows for a controlled environment to test the anomaly detection capabilities of the model.

🧠 Model Architecture & Anomaly Detection
Data Preprocessing:

Missing values are checked (though not expected in simulated data).

MinMaxScaler is applied to heart_rate and spo2 to normalize values between 0 and 1.

Feature Engineering:

Simple rolling window features (e.g., 60-minute rolling mean for HR, 30-minute rolling min for SpO2) are created to add temporal context.

Sequence Creation for LSTM:

A create_sequences function is used to transform the time-series data into sequences suitable for LSTM input. Each sequence represents a timesteps (e.g., 120 minutes/2 hours) window of data, used to predict the next value.

LSTM Model:

A Sequential Keras model is built with two LSTM layers and Dropout for regularization.

The model is compiled with the adam optimizer and mse (Mean Squared Error) loss, as it's performing a regression-like task (predicting the next physiological reading).

EarlyStopping is used during training to prevent overfitting.

Anomaly Detection:

The model predicts future physiological values.

Reconstruction Error: The absolute difference between the actual and predicted values (np.abs(y_test - y_pred)) is calculated. Large errors indicate that the model struggled to predict the value, suggesting an unusual pattern.

Thresholding: A simple conceptual threshold (mean error + 2 * standard deviation of error) is applied to identify potential anomalies. Any reconstruction error exceeding this threshold is flagged.

📈 Results and Visualizations
The notebook includes plots to visualize:

The training and validation loss over epochs.

A segment of actual vs. predicted heart rate, with the shaded area representing the reconstruction error, visually indicating where anomalies might occur.

The console output provides the test loss and the total number of conceptual anomalies detected based on the defined threshold.

💡 Future Enhancements
Real-world Data: Apply the model to actual physiological datasets (e.g., from wearables or medical devices).

Advanced Anomaly Scoring: Implement more sophisticated anomaly detection techniques beyond simple thresholding (e.g., Isolation Forest, One-Class SVM on reconstruction errors, or statistical process control).

Multivariate Anomalies: Extend the model to detect anomalies that involve the interplay of multiple physiological parameters.

Explainable AI: Explore methods to understand why the model flagged certain data points as anomalous.

Real-time Monitoring: Adapt the model for real-time streaming data analysis.

📄 License

This project is open-sourced under the MIT License.
