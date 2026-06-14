FROM python:3.11-slim

WORKDIR /app

# Build tools needed by some Python wheels.
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install the CPU-only build of torch first to keep the image small, then the rest.
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy the app code and the fine-tuned model folder (app/model).
# Train the model with train.py before building so app/model exists.
COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
