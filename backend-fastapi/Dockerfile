FROM python:3.11-slim

WORKDIR /app

ARG INSTALL_ML=false
ARG TORCH_INDEX=cpu

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements.txt

RUN if [ "$INSTALL_ML" = "true" ]; then \
      pip install --no-cache-dir --extra-index-url "https://download.pytorch.org/whl/${TORCH_INDEX}" -r requirements-ml.txt; \
    fi

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
