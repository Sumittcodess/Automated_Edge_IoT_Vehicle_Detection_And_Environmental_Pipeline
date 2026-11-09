import time
import json
import requests
import paho.mqtt.client as mqtt
 
MQTT_BROKER = "127.0.0.1"
MQTT_PORT = 1883
 
SENSOR_URL = "http://smartcam.uo.ncl.ac.uk:8001/sensor"
CAMERA_URL = "http://smartcam.uo.ncl.ac.uk:8001/camera"
 
client = mqtt.Client(client_id="data_collector")
 
def connect_broker():
    while True:
        try:
            client.connect(MQTT_BROKER, MQTT_PORT, 60)
            client.loop_start()
            print("[Task 1] Connected to MQTT broker successfully.", flush=True)
            break
        except Exception as e:
            print(f"[Task 1] Waiting for broker ({e})... retrying in 3s", flush=True)
            time.sleep(3)
 
def fetch_and_publish():
    # 1. Fetch Air Quality Sensor Readings
    try:
        res = requests.get(SENSOR_URL, timeout=5)
        if res.status_code == 200:
            readings = res.json()
            pm_count = 0
            for record in readings:
                # Match metric field variations
                metric_name = record.get("Variable") or record.get("metric") or record.get("name") or record.get("Sensor Name") or ""
                if "PM2.5" not in str(metric_name) and "pm2.5" not in str(metric_name).lower():
                    continue
 
                raw_val = record.get("Value")
                raw_ts = record.get("Timestamp")
                if raw_val is None or raw_ts is None:
                    continue
 
                try:
                    val = float(raw_val)
                    ts = int(raw_ts)
                except ValueError:
                    continue
 
                # Filter outliers
                if val > 50.0:
                    print(f"[OUTLIER DROPPED] PM2.5 > 50 -> Timestamp: {ts}, Value: {val}", flush=True)
                else:
                    payload = json.dumps({"timestamp": ts, "value": val})
                    client.publish("pm25/raw", payload)
                    pm_count += 1
            print(f"[Task 1] Published {pm_count} PM2.5 readings to 'pm25/raw'", flush=True)
        else:
            print(f"[Task 1] Sensor returned status: {res.status_code}", flush=True)
    except Exception as e:
        print(f"[Task 1] Sensor poll error: {e}", flush=True)
 
    # 2. Fetch Camera Frame
    try:
        cam_res = requests.get(CAMERA_URL, timeout=5)
        if cam_res.status_code == 200:
            client.publish("camera/raw", cam_res.content)
            print(f"[Task 1] Published camera frame ({len(cam_res.content)} bytes) to 'camera/raw'", flush=True)
        else:
            print(f"[Task 1] Camera returned status: {cam_res.status_code}", flush=True)
    except Exception as e:
        print(f"[Task 1] Camera poll error: {e}", flush=True)
 
if __name__ == "__main__":
    print("[Task 1] Starting Data Collector...", flush=True)
    connect_broker()
    print("[Task 1] Collector service active. Polling endpoints every 5 seconds...", flush=True)
    while True:
        fetch_and_publish()
        time.sleep(5)
