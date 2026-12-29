FROM python:3.13-slim
WORKDIR /app
# LightGBM (the trained stockout model) needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt
COPY retail_inventory ./retail_inventory
COPY app.py main.py ./
# run as a normal user (uid 1000, the usual first user on Linux, so a mounted ./data folder is readable and writable)
RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app
# data is mounted, not baked in:  docker run -v $PWD/data:/app/data --env-file .env -p 8010:8010 <image>
EXPOSE 8010
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8010/health', timeout=4)" || exit 1
CMD ["python", "main.py", "serve", "--host", "0.0.0.0", "--port", "8010"]
