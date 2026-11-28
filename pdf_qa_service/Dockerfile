FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pdf_qa_service/ ./pdf_qa_service/

EXPOSE 7860
CMD ["python3", "-m", "pdf_qa_service.chatbot"]
