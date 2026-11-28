from __future__ import annotations

from pathlib import Path

import gradio as gr

from pdf_qa_service.rag_engine import PDFVectorRAGEngine, load_pdf_chunks


def query_uploaded_pdf(pdf_file: str | None, question: str) -> str:
    if not pdf_file:
        return "Please upload a PDF file first."
    if not question or not question.strip():
        return "Please enter a question."
    chunks = load_pdf_chunks(Path(pdf_file))
    if not chunks:
        return "Could not extract readable text from the uploaded PDF."
    engine = PDFVectorRAGEngine(chunks)
    result = engine.answer(question.strip())
    cite_lines = "\n".join(
        f"- [Page {page}] ({cid}): {preview}..." for cid, page, preview in result.citations
    )
    return f"{result.answer}\n\nSources:\n{cite_lines}" if cite_lines else result.answer


def build_interface() -> gr.Interface:
    return gr.Interface(
        fn=query_uploaded_pdf,
        inputs=[
            gr.File(label="Upload PDF Document", file_count="single", file_types=[".pdf"], type="filepath"),
            gr.Textbox(label="Question", lines=2, placeholder="Ask a question grounded in your PDF..."),
        ],
        outputs=gr.Textbox(label="Grounded Answer & Citations", lines=10),
        title="PDF Document Q&A Chatbot (RAG + Grounded Citations)",
        description="Upload any PDF document and ask questions with page-level citations.",
    )


if __name__ == "__main__":
    build_interface().launch(server_name="0.0.0.0", server_port=7860)
