FROM python:3.10-slim
 
WORKDIR /app
 
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
 
# Run the training and quantization inside the image build
COPY train_and_convert.py .
RUN python train_and_convert.py
 
COPY classifier.py .
 
CMD ["python", "-u", "classifier.py"]