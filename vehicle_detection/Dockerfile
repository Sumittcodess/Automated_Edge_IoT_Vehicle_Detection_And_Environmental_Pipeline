FROM python:3.10-slim
 
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
&& rm -rf /var/lib/apt/lists/*
 
WORKDIR /app
 
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
 
# Download model weights into the image layer
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
 
COPY detector.py .
 
CMD ["python", "-u", "detector.py"]