import os
import json
import requests
from datetime import datetime
from flask import Flask, render_template_string, Response
import paho.mqtt.client as mqtt
 
MQTT_BROKER = os.getenv("MQTT_BROKER", "127.0.0.1")
MQTT_PORT = int(os.getenv("MQTT_PORT", 1883))
DASHBOARD_URL = os.getenv("DASHBOARD_URL", "http://dashboard.cloud.ncl.ac.uk:8000/api/records")
 
app = Flask(__name__)
os.makedirs("alerts_log", exist_ok=True)
 
latest_state = {
    "vehicle_count": 0,
    "pm25_value": 0.0,
    "timestamp_raw": None,
    "air_quality": "Unknown",
    "last_updated": "Never",
    "alert_triggered": False,
    "alert_message": "All conditions normal."
}  # <-- Fixed syntax error
 
latest_frame = None
 
def push_to_cloud_dashboard(v_count, frame_bytes, pm_val, pm_ts, air_qual):
    if frame_bytes is None or pm_ts is None:
        return
    try:
        # Convert ms to Unix seconds as specified
        ts_seconds = int(pm_ts / 1000) if pm_ts > 10_000_000_000 else int(pm_ts)
        files = {
            "image": ("frame.jpg", frame_bytes, "image/jpeg")
        }
        data = {
            "timestamp": str(ts_seconds),
            "value": str(pm_val),
            "predicted_quality": str(air_qual),
            "vehicle_count": str(v_count)
        }
        res = requests.post(DASHBOARD_URL, data=data, files=files, timeout=4)
        print(f"[Task 5 Cloud Push] Sent to Dashboard | Status: {res.status_code}", flush=True)
    except Exception as e:
        print(f"[Task 5 Cloud Push] Error pushing to cloud dashboard: {e}", flush=True)
 
def evaluate_decision():
    global latest_state, latest_frame
    v_count = latest_state["vehicle_count"]
    aq = latest_state["air_quality"]
    val = latest_state["pm25_value"]
    ts = latest_state["timestamp_raw"]
 
    # Coursework condition: vehicle count > 5
    if v_count > 5:
        latest_state["alert_triggered"] = True
        log_entry = f"[{datetime.now().isoformat()}] ALERT TRIGGERED: Vehicles={v_count}, PM2.5_Class={aq}, Value={val}\n"
        with open("alerts_log/decision_alerts.log", "a") as f:
            f.write(log_entry)
        print(f"[Task 5 Decision Engine] {log_entry.strip()}", flush=True)
        # Post to University Cloud Dashboard
        push_to_cloud_dashboard(v_count, latest_frame, val, ts, aq)
    else:
        latest_state["alert_triggered"] = False
 
def on_connect(client, userdata, flags, rc):
    print(f"[Task 5] Connected to MQTT broker (rc={rc}). Subscribing...", flush=True)
    client.subscribe([
        ("camera/annotated", 0),
        ("camera/vehicle_count", 0),
        ("pm25/raw", 0),
        ("air_quality/classified", 0)
    ])
 
def on_message(client, userdata, msg):
    global latest_frame, latest_state
    try:
        if msg.topic == "camera/annotated":
            latest_frame = msg.payload
        elif msg.topic == "camera/vehicle_count":
            latest_state["vehicle_count"] = int(msg.payload.decode("utf-8"))
            evaluate_decision()
        elif msg.topic == "pm25/raw":
            data = json.loads(msg.payload.decode("utf-8"))
            latest_state["pm25_value"] = float(data.get("value", 0.0))
            latest_state["timestamp_raw"] = data.get("timestamp")
            latest_state["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        elif msg.topic == "air_quality/classified":
            data = json.loads(msg.payload.decode("utf-8"))
            latest_state["air_quality"] = data.get("predicted_quality", "Unknown")
            if "value" in data:
                latest_state["pm25_value"] = float(data["value"])
            if "timestamp" in data:
                latest_state["timestamp_raw"] = data["timestamp"]
    except Exception as e:
        print(f"[Task 5] Telemetry error: {e}", flush=True)
 
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
<title>Smart City IoT Edge Dashboard</title>
<meta http-equiv="refresh" content="3">
<style>
        body { font-family: sans-serif; background: #0f172a; color: #f8fafc; padding: 24px; }
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; max-width: 1000px; margin: 0 auto; }
        .card { background: #1e293b; padding: 20px; border-radius: 8px; }
        .stat-val { font-size: 2rem; font-weight: bold; margin-top: 8px; }
        .alert { background: #dc2626; color: white; padding: 12px; border-radius: 6px; margin-bottom: 20px; }
        .normal { background: #15803d; color: white; padding: 12px; border-radius: 6px; margin-bottom: 20px; }
        .stream-img { width: 100%; border-radius: 6px; }
</style>
</head>
<body>
<div style="max-width: 1000px; margin: 0 auto;">
<h2>IoT Environmental & Traffic Edge Monitoring</h2>
        {% if alert_triggered %}
<div class="alert">⚠️ ALERT: High Traffic Congestion (Vehicles > 5)</div>
        {% else %}
<div class="normal">✅ Normal Operations</div>
        {% endif %}
</div>
<div class="grid">
<div class="card">
<h3>Annotated Camera Stream</h3>
<img class="stream-img" src="/video_feed" alt="Awaiting camera/annotated frames..." />
</div>
<div class="card">
<h3>Telemetry</h3>
<p>Vehicles: <span class="stat-val">{{ vehicle_count }}</span></p>
<p>PM2.5: <span class="stat-val">{{ pm25_value }} µg/m³</span></p>
<p>Air Quality: <span class="stat-val">{{ air_quality }}</span></p>
<small>Updated: {{ last_updated }}</small>
</div>
</div>
</body>
</html>
"""
 
@app.route("/")
def index():
    return render_template_string(HTML_PAGE, **latest_state)
 
def generate_frames():
    global latest_frame
    while True:
        if latest_frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + latest_frame + b'\r\n')
 
@app.route("/video_feed")
def video_feed():
    if latest_frame is None:
        return "Waiting for frames...", 503
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')
 
if __name__ == "__main__":
    mqtt_client = mqtt.Client(client_id="task5_decision_dashboard")
    mqtt_client.on_connect = on_connect
    mqtt_client.on_message = on_message
    mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
    mqtt_client.loop_start()
    app.run(host="0.0.0.0", port=5000, debug=False)
 
print(f"[Task 4] Training complete. Saved as {TFLITE_MODEL_FILE}", flush=True)