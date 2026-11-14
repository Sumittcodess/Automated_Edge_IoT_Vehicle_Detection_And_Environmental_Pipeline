import os
import json
import base64
import requests
from datetime import datetime
import paho.mqtt.client as mqtt

MQTT_BROKER = os.getenv("MQTT_BROKER", "127.0.0.1")
MQTT_PORT = int(os.getenv("MQTT_PORT", 1883))
DASHBOARD_URL = os.getenv("DASHBOARD_URL", "http://dashboard.cloud.ncl.ac.uk:8000/api/records")

os.makedirs("alerts_log", exist_ok=True)

latest_frame = None
latest_pm25 = None  # {"timestamp": ms, "value": float, "predicted_quality": str}

def push_to_cloud_dashboard(v_count, frame_bytes, pm25_data):
    if frame_bytes is None or pm25_data is None:
        print("[Task 5] Skipping push: waiting for both annotated image and classified PM2.5 result.", flush=True)
        return

    try:
        raw_ts = pm25_data["timestamp"]
        # Convert milliseconds to Unix seconds as specified (ts / 1000)
        ts_seconds = raw_ts / 1000.0 if raw_ts > 10_000_000_000 else float(raw_ts)

        fields = {
            "timestamp": ts_seconds,
            "value": float(pm25_data["value"]),
            "predicted_quality": str(pm25_data["predicted_quality"])
        }
        files = {
            "image": ("frame.jpg", frame_bytes, "image/jpeg")
        }

        res = requests.post(DASHBOARD_URL, data=fields, files=files, timeout=5)

        # Fallback if the university API expects JSON with a base64-encoded image
        if res.status_code in (415, 422):
            json_payload = {
                **fields,
                "image": base64.b64encode(frame_bytes).decode("utf-8")
            }
            res = requests.post(DASHBOARD_URL, json=json_payload, timeout=5)

        print(
            f"[Task 5 Cloud Push] Vehicles={v_count} (>5) | ts={ts_seconds:.2f} | "
            f"PM2.5={fields['value']} ({fields['predicted_quality']}) | "
            f"HTTP {res.status_code}: {res.text[:120]}",
            flush=True
        )
    except Exception as e:
        print(f"[Task 5 Cloud Push] Error pushing to university dashboard: {e}", flush=True)

def on_connect(client, userdata, flags, rc):
    print(f"[Task 5] Connected to MQTT broker (rc={rc}). Subscribing...", flush=True)
    client.subscribe([
        ("camera/annotated", 0),
        ("camera/vehicle_count", 0),
        ("air_quality/classified", 0)
    ])

def on_message(client, userdata, msg):
    global latest_frame, latest_pm25
    try:
        if msg.topic == "camera/annotated":
            latest_frame = msg.payload

        elif msg.topic == "air_quality/classified":
            latest_pm25 = json.loads(msg.payload.decode("utf-8"))

        elif msg.topic == "camera/vehicle_count":
            v_count = int(msg.payload.decode("utf-8"))
            if v_count > 5:
                aq = latest_pm25["predicted_quality"] if latest_pm25 else "Unknown"
                val = latest_pm25["value"] if latest_pm25 else 0.0
                log_entry = f"[{datetime.now().isoformat()}] ALERT TRIGGERED: Vehicles={v_count}, PM2.5_Class={aq}, Value={val}\n"
                with open("alerts_log/decision_alerts.log", "a") as f:
                    f.write(log_entry)
                print(f"[Task 5 Decision Engine] {log_entry.strip()}", flush=True)
                push_to_cloud_dashboard(v_count, latest_frame, latest_pm25)

    except Exception as e:
        print(f"[Task 5] Telemetry error: {e}", flush=True)

if __name__ == "__main__":
    mqtt_client = mqtt.Client(client_id="task5_decision_module")
    mqtt_client.on_connect = on_connect
    mqtt_client.on_message = on_message
    mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
    mqtt_client.loop_forever()