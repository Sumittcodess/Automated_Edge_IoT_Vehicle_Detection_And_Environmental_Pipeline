import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
import paho.mqtt.client as mqtt
 
MQTT_BROKER = os.getenv("MQTT_BROKER", "127.0.0.1")
MQTT_PORT = int(os.getenv("MQTT_PORT", 1883))
TARGET_COUNT = 8706
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
 
records = []
client = mqtt.Client(client_id="task3_predictor")
 
def execute_pipeline():
    print(f"\n[Task 3] Collected {TARGET_COUNT} data points. Processing pipeline...", flush=True)
    df = pd.DataFrame(records)
 
    # 1. Deduplicate & sort chronologically
    df.drop_duplicates(subset=["timestamp"], inplace=True)
    df.sort_values(by="timestamp", ascending=True, inplace=True)
    df.reset_index(drop=True, inplace=True)
 
    print(f"[Task 3] Total unique sorted points: {len(df)}", flush=True)
 
    # Specification verification check
    last_two = df['value'].tail(2).tolist()
    print(f"[Task 3 Check] Specification Check -> Last 2 PM2.5 values: {last_two}", flush=True)
 
    # 2. Reformat timestamp to YYYY-MM-DD HH:MM:SS
    # Timestamps are in milliseconds
    df['ds'] = pd.to_datetime(df['timestamp'], unit='ms')
    df['formatted_time'] = df['ds'].dt.strftime('%Y-%m-%d %H:%M:%S')
 
    print("\n--- Sample Reformatted Timestamps ---", flush=True)
    for _, row in df.tail(5).iterrows():
        print(f"Timestamp: {row['formatted_time']} | PM2.5: {row['value']}", flush=True)
 
    # 3. 10-Minute Averaging
    df_resampled = df.set_index('ds').resample('10min').mean(numeric_only=True).dropna().reset_index()
    df_resampled.rename(columns={'value': 'y'}, inplace=True)
 
    # 4. Matplotlib line chart of averaged PM2.5
    plt.figure(figsize=(10, 4))
    plt.plot(df_resampled['ds'], df_resampled['y'], color='#1f77b4', linewidth=1.5, label='10-min Avg PM2.5')
    plt.title("Averaged PM2.5 Time-Series Trend (10-Minute Intervals)")
    plt.xlabel("Datetime")
    plt.ylabel("PM2.5 (ug/m3)")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    chart1_path = os.path.join(OUTPUT_DIR, "pm25_10min_average.png")
    plt.savefig(chart1_path)
    plt.close()
    print(f"[Task 3] Saved averaged trend graph to {chart1_path}", flush=True)
 
    # 5. Prophet ML Forecast (2 hours ahead = 12 x 10-minute intervals)
    print("[Task 3] Training Prophet time-series model...", flush=True)
    model = Prophet(daily_seasonality=True, yearly_seasonality=False, weekly_seasonality=True)
    model.fit(df_resampled[['ds', 'y']])
 
    future = model.make_future_dataframe(periods=12, freq='10min')
    forecast = model.predict(future)
 
    # 6. Plot and save prediction
    fig = model.plot(forecast)
    plt.title("PM2.5 2-Hour Future Trend Forecast (Prophet)")
    plt.xlabel("Datetime")
    plt.ylabel("PM2.5")
    chart2_path = os.path.join(OUTPUT_DIR, "pm25_prophet_forecast.png")
    fig.savefig(chart2_path)
    plt.close(fig)
    print(f"[Task 3] Saved prediction plot to {chart2_path}", flush=True)
 
    print("[Task 3] Pipeline complete! Output plots saved successfully.", flush=True)
    client.disconnect()
 
def on_connect(c, userdata, flags, rc):
    print(f"[Task 3] Connected to broker (rc={rc}). Subscribing to 'pm25/raw'...", flush=True)
    client.subscribe("pm25/raw")
 
def on_message(c, userdata, msg):
    try:
        data = json.loads(msg.payload.decode("utf-8"))
        ts = int(data["timestamp"])
        val = float(data["value"])
 
        # Maintain unique records by timestamp
        if not any(d["timestamp"] == ts for d in records):
            records.append({"timestamp": ts, "value": val})
            count = len(records)
            if count % 1000 == 0 or count == TARGET_COUNT:
                print(f"[Task 3 Ingestion] Progress: {count}/{TARGET_COUNT} unique points", flush=True)
            if count >= TARGET_COUNT:
                client.unsubscribe("pm25/raw")
                execute_pipeline()
    except Exception as e:
        print(f"[Task 3] Ingestion error: {e}", flush=True)
 
client.on_connect = on_connect
client.on_message = on_message
 
if __name__ == "__main__":
    print(f"[Task 3] Connecting to broker at {MQTT_BROKER}:{MQTT_PORT}...", flush=True)
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_forever()