FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY configs ./configs
COPY tests ./tests
ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg
ENTRYPOINT ["python", "-m", "src.main"]
