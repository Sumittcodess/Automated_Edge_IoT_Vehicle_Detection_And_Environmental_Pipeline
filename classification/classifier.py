import os
import json
import numpy as np
import tensorflow as tf
import paho.mqtt.client as mqtt
 
MQTT_BROKER = os.getenv("MQTT_BROKER", "127.0.0.1")
MQTT_PORT = int(os.getenv("MQTT_PORT", 1883))
MODEL_PATH = "air_quality_model.tflite"
 
LABEL_MAP = {0: "Green", 1: "Yellow", 2: "Red"}
 
# Load TFLite Model
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
 
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
 
client = mqtt.Client(client_id="air_quality_classifier")
 
def on_connect(c, userdata, flags, rc):
    print(f"[Task 4] Connected to MQTT broker (rc={rc}). Subscribing to 'pm25/raw'...", flush=True)
    client.subscribe("pm25/raw")
 
def on_message(c, userdata, msg):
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
        print(f"[Task 4 Edge Inference] Timestamp: {ts} | PM2.5: {val} -> Air Quality: {quality_label}", flush=True)
 
    except Exception as e:
        print(f"[Task 4] Inference error: {e}", flush=True)
 
client.on_connect = on_connect
client.on_message = on_message
 
if __name__ == "__main__":
    print(f"[Task 4] Connecting to broker at {MQTT_BROKER}:{MQTT_PORT}...", flush=True)
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_forever()