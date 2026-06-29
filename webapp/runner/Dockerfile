FROM python:3.12-slim

# Non-root user for the sandbox.
RUN useradd --create-home --uid 1001 runner

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY runner.py .

USER runner
EXPOSE 8001
CMD ["uvicorn", "runner:app", "--host", "0.0.0.0", "--port", "8001"]
