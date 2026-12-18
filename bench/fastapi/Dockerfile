# FastAPI twin of the decision service, for the speed comparison only.
# Build from the repository root:
#   docker build -f bench/fastapi/Dockerfile -t verdict-bench-py .
FROM python:3.13-slim
WORKDIR /app
COPY bench/fastapi/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY bench/fastapi/bench_service ./bench_service
COPY models ./models
USER 10001:10001
ENV WORKERS=1
EXPOSE 8080
# uvicorn[standard]: uvloop + httptools, the usual production setup.
CMD ["sh", "-c", "exec uvicorn --factory bench_service.app:main --host 0.0.0.0 --port 8080 --workers ${WORKERS} --no-access-log --log-level warning"]
