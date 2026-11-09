import os
import json
import base64
from datetime import datetime
from flask import Flask, render_template_string, Response
import paho.mqtt.client as mqtt
 
MQTT_BROKER = os.getenv("MQTT_BROKER", "127.0.0.1")
MQTT_PORT = int(os.getenv("MQTT_PORT", 1883))
 
app = Flask(__name__)
 
# State tracking
latest_state = {
    "vehicle_count": 0,
    "pm25_value": 0.0,
    "air_quality": "Unknown",
    "last_updated": "Never",
    "alert_triggered": False,
    "alert_message": "All conditions normal."
}
 
latest_frame = None
 
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
<title>Smart City IoT Edge Dashboard</title>
<meta http-equiv="refresh" content="3">
<style>
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0f172a; color: #f8fafc; padding: 24px; }
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; max-width: 1100px; margin: 0 auto; }
        .card { background: #1e293b; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.3); }
        .stat-val { font-size: 2.2rem; font-weight: bold; margin-top: 8px; }
        .alert { background: #dc2626; color: white; padding: 14px; border-radius: 8px; font-weight: bold; margin-bottom: 20px; text-align: center; }
        .normal { background: #15803d; color: white; padding: 14px; border-radius: 8px; font-weight: bold; margin-bottom: 20px; text-align: center; }
        .stream-img { width: 100%; border-radius: 8px; border: 2px solid #334155; }
        .tag-Green { color: #4ade80; }
        .tag-Yellow { color: #facc15; }
        .tag-Red { color: #f87171; }
</style>
</head>
<body>
<div style="max-width: 1100px; margin: 0 auto;">
<h2>IoT Environmental & Traffic Monitoring Edge Station</h2>
        {% if alert_triggered %}
<div class="alert">⚠️ ALERT: High Congestion & Poor Air Quality Detected! (Vehicles > 5 & Air Quality Red)</div>
        {% else %}
<div class="normal">✓ Normal Operations - Air Quality & Traffic within Acceptable Thresholds</div>
        {% endif %}
</div>
 
    <div class="grid">
<div class="card">
<h3>Live YOLOv8 Annotated Stream</h3>
<img class="stream-img" src="/video_feed" alt="Awaiting frames from camera/annotated..." />
</div>
<div class="card">
<h3>Telemetry & Analytics</h3>
<div style="margin-bottom: 20px;">
<div>Active Vehicle Count (YOLOv8):</div>
<div class="stat-val">{{ vehicle_count }}</div>
</div>
<div style="margin-bottom: 20px;">
<div>Latest PM2.5 Concentration:</div>
<div class="stat-val">{{ pm25_value }} µg/m³</div>
</div>
<div style="margin-bottom: 20px;">
<div>Quantized TFLite Classification:</div>
<div class="stat-val tag-{{ air_quality }}">{{ air_quality }}</div>
</div>
<div style="font-size: 0.85rem; color: #94a3b8; margin-top: 24px;">
                Last Updated: {{ last_updated }}
</div>
</div>
</div>
</body>
</html>
"""
 
def evaluate_decision():
    global latest_state
    v_count = latest_state["vehicle_count"]
    aq = latest_state["air_quality"]
    # Decision rule: High traffic density and severe air pollution
    if v_count > 5 and aq == "Red":
        latest_state["alert_triggered"] = True
        log_entry = f"[{datetime.now().isoformat()}] ALERT TRIGGERED: Vehicles={v_count}, PM2.5_Class={aq}\n"
        with open("alerts_log/decision_alerts.log", "a") as f:
            f.write(log_entry)
        print(f"[Task 5 Decision Engine] {log_entry.strip()}", flush=True)
    else:
        latest_state["alert_triggered"] = False
 
def on_connect(client, userdata, flags, rc):
    print(f"[Task 5] Connected to MQTT broker (rc={rc}). Subscribing to telemetry topics...", flush=True)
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
            latest_state["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        elif msg.topic == "air_quality/classified":
            data = json.loads(msg.payload.decode("utf-8"))
            latest_state["air_quality"] = data.get("predicted_quality", "Unknown")
            evaluate_decision()
    except Exception as e:
        print(f"[Task 5] Telemetry error: {e}", flush=True)
 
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
 
    print("[Task 5] Dashboard server starting on http://0.0.0.0:5000...", flush=True)
    app.run(host="0.0.0.0", port=5000, debug=False)