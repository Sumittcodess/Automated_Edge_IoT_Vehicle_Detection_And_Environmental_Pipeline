import os
import urllib.request
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
 
DATA_URL = "https://raw.githubusercontent.com/ncl-iot-team/CSC8112/main/data/PM2.5_labelled_data.csv"
CSV_FILE = "PM2.5_labelled_data.csv"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
 
if not os.path.exists(CSV_FILE):
    print("[Task 4] Downloading labeled air quality dataset...", flush=True)
    urllib.request.urlretrieve(DATA_URL, CSV_FILE)
 
df = pd.read_csv(CSV_FILE)
df.columns = df.columns.str.strip()
 
label_col = None
val_col = None
 
for col in df.columns:
    sample_vals = df[col].astype(str).str.strip().str.lower().unique()
    if any(k in sample_vals for k in ["green", "yellow", "red"]):
        label_col = col
    elif pd.api.types.is_numeric_dtype(df[col]):
        val_col = col
 
if label_col is None:
    label_col = df.columns[-1]
if val_col is None:
    val_col = df.columns[0]
 
y_series = df[label_col].astype(str).str.strip().str.lower()
mapping = {"green": 0, "0": 0, "yellow": 1, "1": 1, "red": 2, "2": 2}
 
valid_mask = y_series.isin(["green", "yellow", "red", "0", "1", "2"])
if not valid_mask.any():
    y = np.clip(df[label_col].values.astype(int), 0, 2)
    X = df[[val_col]].values.astype(np.float32)
else:
    df_clean = df[valid_mask].copy()
    y = df_clean[label_col].astype(str).str.strip().str.lower().map(mapping).values.astype(np.int32)
    X = df_clean[[val_col]].values.astype(np.float32)
 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
 
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1,)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(3, activation="softmax")
])
 
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=25, batch_size=32, validation_split=0.1, verbose=1)
 
y_pred = np.argmax(model.predict(X_test), axis=1)
print("\n--- MODEL PERFORMANCE ---", flush=True)
print(classification_report(y_test, y_pred, target_names=["Green", "Yellow", "Red"], zero_division=0), flush=True)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred), flush=True)
 
keras_model_path = "saved_model_keras.keras"
model.save(keras_model_path)
 
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_quant_model = converter.convert()
 
TFLITE_MODEL_FILE = "air_quality_model.tflite"
with open(TFLITE_MODEL_FILE, "wb") as f:
    f.write(tflite_quant_model)
 
keras_size_kb = os.path.getsize(keras_model_path) / 1024.0
tflite_size_kb = os.path.getsize(TFLITE_MODEL_FILE) / 1024.0
 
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