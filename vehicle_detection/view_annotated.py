import paho.mqtt.client as mqtt
 
MQTT_BROKER = "127.0.0.1"
MQTT_PORT = 1883
SAVE_COUNT = 3
saved = 0
 
def on_connect(client, userdata, flags, rc):
    print("[Viewer] Connected to MQTT broker. Waiting for annotated frames...", flush=True)
    client.subscribe("camera/annotated")
 
def on_message(client, userdata, msg):
    global saved
    saved += 1
    filename = f"detected_cars_{saved}.jpg"
    with open(filename, "wb") as f:
        f.write(msg.payload)
    print(f"[Viewer] Saved frame #{saved} as '{filename}'!", flush=True)
    if saved >= SAVE_COUNT:
        print("[Viewer] Finished saving preview samples. Disconnecting...", flush=True)
        client.disconnect()
 
client = mqtt.Client(client_id="image_viewer_helper")
client.on_connect = on_connect
client.on_message = on_message
client.connect(MQTT_BROKER, MQTT_PORT, 60)
client.loop_forever()
