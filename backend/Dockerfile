# HF Spaces (Docker) 배포용 — Space SDK: docker, port 7860
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# 모델 가중치가 크면 레포에 직접 넣지 말고 HF Hub에서 시작 시 다운로드
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "7860"]
