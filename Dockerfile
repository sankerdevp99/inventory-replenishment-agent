FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[app]"
COPY app ./app
EXPOSE 8501
# docker run -e GEMINI_API_KEY=... -p 8501:8501 replenish-agent
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0"]
