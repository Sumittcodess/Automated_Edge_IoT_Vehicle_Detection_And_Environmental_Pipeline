import os
import urllib.request
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
 
DATA_URL = "https://raw.githubusercontent.com/ncl-iot-team/CSC8112/main/data/PM2.5_labelled_data.csv"
CSV_FILE = "PM2.5_labelled_data.csv"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
 
# 1. Download labelled dataset if not present
if not os.path.exists(CSV_FILE):
    print("[Task 4] Downloading labeled air quality dataset...", flush=True)
    urllib.request.urlretrieve(DATA_URL, CSV_FILE)
 
df = pd.read_csv(CSV_FILE)
print(f"[Task 4] Dataset loaded. Shape: {df.shape}, Columns: {list(df.columns)}", flush=True)
 
# Trim column names
df.columns = df.columns.str.strip()
 
# Identify target and feature columns
label_col = None
val_col = None
 
for col in df.columns:
    # Check if column contains string representations of classes
    sample_vals = df[col].astype(str).str.strip().str.lower().unique()
    if any(k in sample_vals for k in ["green", "yellow", "red"]):
        label_col = col
    elif pd.api.types.is_numeric_dtype(df[col]):
        val_col = col
 
# Fallback column detection
if label_col is None:
    label_col = df.columns[-1]
if val_col is None:
    val_col = df.columns[0]
 
print(f"[Task 4] Using feature column: '{val_col}', target column: '{label_col}'", flush=True)
 
# Clean and normalize labels
y_series = df[label_col].astype(str).str.strip().str.lower()
mapping = {
    "green": 0, "0": 0, 0: 0,
    "yellow": 1, "1": 1, 1: 1,
    "red": 2, "2": 2, 2: 2
}
 
valid_mask = y_series.isin(["green", "yellow", "red", "0", "1", "2"])
if not valid_mask.any():
    # If the column was purely integer/float
    y_raw = df[label_col].values
    y = np.clip(y_raw.astype(int), 0, 2)
    X = df[[val_col]].values.astype(np.float32)
else:
    df_clean = df[valid_mask].copy()
    y = df_clean[label_col].astype(str).str.strip().str.lower().map(mapping).values.astype(np.int32)
    X = df_clean[[val_col]].values.astype(np.float32)
 
print(f"[Task 4] Total training samples: {len(X)}", flush=True)
 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
 
# 2. Build Feedforward Neural Network
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1,)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(3, activation="softmax")
])
 
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
 
print("[Task 4] Training Keras Neural Network...", flush=True)
model.fit(X_train, y_train, epochs=25, batch_size=32, validation_split=0.1, verbose=1)
 
# 3. Model Evaluation
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)
 
print("\n--- MODEL PERFORMANCE ---", flush=True)
print(classification_report(y_test, y_pred, target_names=["Green", "Yellow", "Red"], zero_division=0), flush=True)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred), flush=True)
 
# Save original Keras model
keras_model_path = "saved_model_keras.keras"
model.save(keras_model_path)
 
# 4. Quantize to TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_quant_model = converter.convert()
 
TFLITE_MODEL_FILE = "air_quality_model.tflite"
with open(TFLITE_MODEL_FILE, "wb") as f:
    f.write(tflite_quant_model)
 
# 5. Model Size Comparison Graph
keras_size_kb = os.path.getsize(keras_model_path) / 1024.0
tflite_size_kb = os.path.getsize(TFLITE_MODEL_FILE) / 1024.0
print(f"\n[Compression] Keras: {keras_size_kb:.2f} KB | TFLite: {tflite_size_kb:.2f} KB", flush=True)
 
plt.figure(figsize=(6, 4))
bars = plt.bar(["Original (Keras)", "Quantized (TFLite)"], [keras_size_kb, tflite_size_kb], color=["#3498db", "#2ecc71"])
plt.ylabel("Model Size (KB)")
plt.title("Model Size Comparison: Original vs Quantized TFLite")
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 1, f"{yval:.1f} KB", ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "model_size_comparison.png"))
plt.close()
 
print(f"[Task 4] Training complete. Saved as {TFLITE_MODEL_FILE}", flush=True)