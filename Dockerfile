FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

# data/ and outputs/ are mounted at runtime (see README) rather than baked
# into the image, since the dataset is provided alongside the code, not
# downloaded, and results should land back on the host.
ENTRYPOINT ["python", "src/main.py"]
CMD ["--tier", "eval"]
