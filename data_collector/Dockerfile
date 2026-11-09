FROM python:3.10-slim
 
WORKDIR /app
 
RUN pip install --no-cache-dir requests "paho-mqtt<2.0.0"
 
COPY collector.py .
 
CMD ["python", "-u", "collector.py"]