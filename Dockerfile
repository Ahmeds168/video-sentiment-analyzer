FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces run containers as uid 1000; works the same everywhere else.
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
# CPU-only PyTorch keeps the image ~2 GB smaller. For a GPU image use an nvidia/cuda base instead.
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
RUN mkdir -p /app/data && chown -R user:user /app/data

USER user
ENV HOME=/home/user HF_HOME=/app/data/hf-cache VSA_DATA_DIR=/app/data PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
