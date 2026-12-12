# Expense Claim Audit - Streamlit UI
#   docker build -t expense-audit .
#   docker run -p 8501:8501 --env-file .env -v %cd%/data:/app/data -v %cd%/reports:/app/reports expense-audit
# (Linux / EC2: use $(pwd) instead of %cd%). Open http://<host>:8501
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# data/ (SQLite claims + checkpoints), reports/ and faiss_index/ should be volumes so they survive restarts
VOLUME ["/app/data", "/app/reports"]
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
