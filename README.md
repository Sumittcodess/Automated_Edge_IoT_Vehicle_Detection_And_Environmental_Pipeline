# Automated Edge IoT Vehicle Detection & Environmental Pipeline

An end-to-end, containerized Edge-to-Cloud IoT telemetry and machine learning pipeline built with **Docker Compose**, **Eclipse Mosquitto (MQTT)**, **YOLOv8**, **TensorFlow Lite**, and **Facebook Prophet**.

The system ingests live urban traffic camera frames and particulate matter ($PM_{2.5}$) sensor streams, performs real-time computer vision, quantized neural network classification, and time-series forecasting directly at the edge, and selectively pushes high-congestion events (`vehicle_count > 5`) to a remote cloud dashboard—reducing outbound cloud network traffic by **~92.6%**.

---

## System Architecture

```text
[Urban Observatory REST APIs]
   ├── GET /camera (5s) ──► [data_collector] ──► MQTT (camera/raw)
   └── GET /sensor (5s) ──► [data_collector] ──► MQTT (pm25/raw)
                                                       │
         ┌─────────────────────────────────────────────┼─────────────────────────────┐
         ▼                                             ▼                             ▼
[vehicle_detection]                             [prediction]                  [classification]
  • YOLOv8n inference                             • Collects 8,706 pts          • Quantized TFLite (4.7 KB)
  • Red bounding boxes                            • 10-min resampling           • Green / Yellow / Red
  ├──► MQTT (camera/annotated)                    • Prophet 2-hr forecast       └──► MQTT (air_quality/classified)
  └──► MQTT (camera/vehicle_count)                └──► Trend & Forecast PNGs         └──► 4-Panel Summary PNG
         │                                                                                   │
         └──────────────────────────► [decision_module] ◄────────────────────────────────────┘
                                        • Stateful in-memory stream sync
                                        • Triggers when vehicle_count > 5
                                        • Converts ms epoch → Unix seconds
                                        └──► HTTP POST (multipart) ──► [Cloud Monitoring Dashboard]
