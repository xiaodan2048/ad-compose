FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

# 抠图模型改为运行时下载到可写目录，不在构建阶段拉取。
# 构建阶段下载 179MB 容易触发平台的构建超时或磁盘限制。
ENV U2NET_HOME=/tmp/.u2net
ENV RMBG_MODEL=isnet-general-use
ENV PORT=8000

EXPOSE 8000

# Railway 会注入 PORT 环境变量，必须监听它，否则健康检查永远失败
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000} --timeout-keep-alive 120"]
