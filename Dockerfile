FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY model.py app.py samples.py texture.pt baseline.py grid.py detect.pt svm.npz grid.json ./
COPY static static
COPY results results
CMD ["python","-m","uvicorn","app:app","--host","0.0.0.0","--port","8000"]
