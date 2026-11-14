import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import paho.mqtt.client as mqtt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MQTT_BROKER = os.getenv("MQTT_BROKER", "127.0.0.1")
MQTT_PORT = int(os.getenv("MQTT_PORT", 1883))
MODEL_PATH = "air_quality_model.tflite"
OUTPUT_DIR = "output"
TARGET_COUNT = 8706
os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL_MAP = {0: "Green", 1: "Yellow", 2: "Red"}

# Load TFLite Model
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

records = {}
final_plot_saved = False

def generate_4panel_plot(data_dict):
    df = pd.DataFrame(list(data_dict.values())).sort_values("timestamp").reset_index(drop=True)
    total = len(df)
    vals = df["value"].values
    preds = df["predicted_quality"].values

    counts = {
        "GREEN": int(np.sum(preds == "Green")),
        "YELLOW": int(np.sum(preds == "Yellow")),
        "RED": int(np.sum(preds == "Red"))
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # Panel 1: Bar chart of classification counts
    ax1 = axes[0, 0]
    active_labels = [k for k, v in counts.items() if v > 0] or ["GREEN", "YELLOW", "RED"]
    active_vals = [counts[k] for k in active_labels]
    color_lookup = {"GREEN": "#4daf4a", "YELLOW": "#ffc107", "RED": "#e41a1c"}
    bars = ax1.bar(active_labels, active_vals, color=[color_lookup[k] for k in active_labels], edgecolor="black")
    ax1.set_title("PM2.5 Classification Distribution", fontweight="bold")
    ax1.set_ylabel("Count")
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, h + (max(active_vals) * 0.015), f"{int(h)}", ha="center", va="bottom")

    # Panel 2: Time series scatter plot colored by predicted class
    ax2 = axes[0, 1]
    for cls_name, col_hex in [("Green", "#4daf4a"), ("Yellow", "#ffc107"), ("Red", "#e41a1c")]:
        mask = (preds == cls_name)
        if np.any(mask):
            ax2.scatter(np.where(mask)[0], vals[mask], c=col_hex, s=10, label=cls_name, alpha=0.8)
    ax2.set_title("PM2.5 Time Series (colour = predicted class)", fontweight="bold")
    ax2.set_xlabel("Reading sequence (time ordered)")
    ax2.set_ylabel("PM2.5 (ug/m3)")

    # Panel 3: PM2.5 Value Distribution Histogram
    ax3 = axes[1, 0]
    ax3.hist(vals, bins=40, color="#8c8c8c", edgecolor="#4d4d4d")
    ax3.axvline(10, color="orange", linestyle="--", label="Green/Yellow (10)")
    ax3.axvline(30, color="red", linestyle="--", label="Yellow/Red (30)")
    ax3.set_title("PM2.5 Value Distribution", fontweight="bold")
    ax3.set_xlabel("PM2.5 (ug/m3)")
    ax3.set_ylabel("Frequency")
    ax3.legend()

    # Panel 4: Statistics Summary Text
    ax4 = axes[1, 1]
    ax4.axis("off")
    summary_text = (
        f"STATISTICS SUMMARY\n"
        f"===========================\n\n"
        f"Total PM2.5 readings: {total}\n\n"
        f"PM2.5 statistics:\n"
        f"    Mean:   {np.mean(vals):.2f}\n"
        f"    Median: {np.median(vals):.2f}\n"
        f"    Min:    {np.min(vals):.2f}\n"
        f"    Max:    {np.max(vals):.2f}\n"
        f"    Std:    {np.std(vals):.2f}\n\n"
        f"Classification breakdown:\n"
        f"    GREEN:  {counts['GREEN']} ({counts['GREEN']/total*100:.1f}%)\n"
        f"    YELLOW: {counts['YELLOW']} ({counts['YELLOW']/total*100:.1f}%)\n"
        f"    RED:    {counts['RED']} ({counts['RED']/total*100:.1f}%)"
    )
    ax4.text(0.1, 0.5, summary_text, fontsize=11, family="monospace", va="center")

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "task4_visualisation.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[Task 4] Saved 4-panel visualization to {out_path} ({total} readings)", flush=True)

client = mqtt.Client(client_id="air_quality_classifier")

def on_connect(c, userdata, flags, rc):
    print(f"[Task 4] Connected to MQTT broker (rc={rc}). Subscribing to 'pm25/raw'...", flush=True)
    client.subscribe("pm25/raw")

def on_message(c, userdata, msg):
    global final_plot_saved
    try:
        data = json.loads(msg.payload.decode("utf-8"))
        val = float(data["value"])
        ts = int(data["timestamp"])

        # Prepare input tensor
        input_data = np.array([[val]], dtype=np.float32)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()

        # Extract prediction
        output_data = interpreter.get_tensor(output_details[0]['index'])
        pred_idx = int(np.argmax(output_data))
        quality_label = LABEL_MAP[pred_idx]

        payload = {
            "timestamp": ts,
            "value": val,
            "predicted_quality": quality_label
        }

        client.publish("air_quality/classified", json.dumps(payload))

        if ts not in records:
            records[ts] = payload
            count = len(records)
            if count % 1000 == 0:
                print(f"[Task 4 Edge Inference] Classified {count}/{TARGET_COUNT} | Latest PM2.5: {val} -> {quality_label}", flush=True)
                if not final_plot_saved:
                    generate_4panel_plot(records)
            if count >= TARGET_COUNT and not final_plot_saved:
                generate_4panel_plot(records)
                final_plot_saved = True

    except Exception as e:
        print(f"[Task 4] Inference error: {e}", flush=True)

client.on_connect = on_connect
client.on_message = on_message

if __name__ == "__main__":
    print(f"[Task 4] Connecting to broker at {MQTT_BROKER}:{MQTT_PORT}...", flush=True)
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_forever()