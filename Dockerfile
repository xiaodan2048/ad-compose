FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 预下载抠图模型，避免首次请求超时
ENV U2NET_HOME=/app/.u2net
RUN python -c "from rembg import new_session; new_session('isnet-general-use')"

COPY app.py .

ENV RMBG_MODEL=isnet-general-use
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-keep-alive", "120"]
