FROM python:3.11-slim

# Pure standard-library service: no pip dependencies, no network at build.
WORKDIR /app

COPY model.py stream_engine.py analysis.py server.py ./
COPY static ./static

ENV PORT=8000 \
    HOST=0.0.0.0 \
    PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=3s --retries=6 \
    CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:${PORT}/api/health', timeout=5); sys.exit(0 if r.status==200 else 1)"

CMD ["python", "server.py"]
