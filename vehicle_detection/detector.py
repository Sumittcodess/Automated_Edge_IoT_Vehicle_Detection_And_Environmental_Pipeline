import os
import time
import cv2
import numpy as np
import paho.mqtt.client as mqtt
from ultralytics import YOLO
 
MQTT_BROKER = os.getenv("MQTT_BROKER", "127.0.0.1")
MQTT_PORT = int(os.getenv("MQTT_PORT", 1883))
 
# COCO vehicle classes: 2: car, 3: motorcycle, 5: bus, 7: truck
VEHICLE_CLASS_IDS = {2, 3, 5, 7}
 
print("[Task 2] Loading YOLOv8 model...", flush=True)
model = YOLO("yolov8n.pt")
print("[Task 2] YOLOv8 model loaded successfully.", flush=True)
 
client = mqtt.Client(client_id="vehicle_detector")
 
def on_connect(c, userdata, flags, rc):
    print(f"[Task 2] Connected to MQTT broker (rc={rc}). Subscribing to 'camera/raw'...", flush=True)
    client.subscribe("camera/raw")
 
def on_message(c, userdata, msg):
    try:
        img_buffer = np.frombuffer(msg.payload, dtype=np.uint8)
        frame = cv2.imdecode(img_buffer, cv2.IMREAD_COLOR)
        if frame is None:
            return
 
        results = model(frame, verbose=False)[0]
        vehicle_count = 0
 
        # Draw red bounding boxes (BGR format: 0, 0, 255)
        for box in results.boxes:
            cls_id = int(box.cls[0].item())
            if cls_id in VEHICLE_CLASS_IDS:
                vehicle_count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, "Vehicle", (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
 
        # Encode annotated frame back to JPEG bytes
        success, encoded_frame = cv2.imencode(".jpg", frame)
        if success:
            frame_bytes = encoded_frame.tobytes()
            client.publish("camera/annotated", frame_bytes)
            client.publish("camera/vehicle_count", str(vehicle_count))
            print(f"[Task 2] Processed frame | Detected vehicles: {vehicle_count} | Published to MQTT", flush=True)
 
    except Exception as e:
        print(f"[Task 2] Detection error: {e}", flush=True)
 
client.on_connect = on_connect
client.on_message = on_message
 
def connect_broker():
    while True:
        try:
            print(f"[Task 2] Connecting to broker on {MQTT_BROKER}:{MQTT_PORT}...", flush=True)
            client.connect(MQTT_BROKER, MQTT_PORT, 60)
            break
        except Exception as e:
            print(f"[Task 2] Broker not ready ({e}). Retrying in 3 seconds...", flush=True)
            time.sleep(3)
 
if __name__ == "__main__":
    connect_broker()
    client.loop_forever()