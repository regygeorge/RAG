## Build stage for the React frontend
FROM node:18 AS frontend
WORKDIR /app
# Install dependencies and build the React app
COPY rag_ui/frontend/package.json ./
# If a package-lock file exists it can be copied here, but the file isn't
# included by default.  Running `npm install` will generate the lock file.
RUN npm install
COPY rag_ui/frontend .
RUN npm run build

## Final stage
FROM python:3.11-slim
WORKDIR /app

# Install Python dependencies; these include FastAPI and the
# libraries used by the RAG pipeline.  You may wish to pin
# versions and download models ahead of time for offline use.


RUN pip install --no-cache-dir \
    fastapi uvicorn \
    sentence-transformers faiss-cpu transformers torch \
    python-multipart accelerate

RUN pip install python-multipart pdfplumber python-docx


# Install system dependencies
RUN apt-get update && apt-get install -y git ffmpeg

# Now install Whisper (requires git)
RUN pip install git+https://github.com/openai/whisper.git

 

# Copy the backend and RAG code
COPY rag_offline.py ./
COPY rag_ui/backend ./backend

# Copy the compiled frontend from the previous stage
COPY --from=frontend /app/build ./frontend/build

# Expose port 8001 and run the application with uvicorn
ENV PORT=8001
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8001"]