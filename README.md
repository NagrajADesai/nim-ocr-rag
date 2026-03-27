# Intelligent OCR and RAG System

A robust system that extracts structured text from documents (PDFs and images) and allows you to chat with your knowledge base using an advanced RAG (Retrieval-Augmented Generation) pipeline.

## Architecture

This project is cleanly decoupled into three main layers:
- **Frontend**: A Streamlit application (`app.py`) for uploading documents, visualizing bounding boxes, and chatting with data.
- **Backend API**: A FastAPI server (`main.py`) exposing endpoints for document processing, vector storage, and semantic search.
- **Database Layer**: Qdrant running in a Docker container to store text embeddings for fast and accurate similarity searches.

**AI Integration** (Powered by Nvidia APIs):
- **OCR**: `Nemotron-OCR-v1` for accurate document text extraction.
- **Embeddings**: `Llama 3.2 Nemoretriever` for vectorising the text.
- **Chat/Reasoning**: `Llama 3.1 8B Instruct` for generating user answers based on context.

## Project Structure

- `app.py`: Streamlit frontend application.
- `main.py`: FastAPI backend entry point.
- `config.py`: Centralized configuration (API keys, ports, model settings, constants).
- `src/`: Core logic and helper modules.
  - `document_processor.py`: PDF rendering, image processing, and text chunking logic.
  - `nvidia_api.py`: Integrations with Nvidia Nim endpoints (OCR, Embeddings, Chat).
  - `qdrant_db.py`: Qdrant vector database connection and queries.

## Setup Instructions

1. **Clone the repository** and navigate to the project directory.

2. **Setup virtual environment**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # On Windows
   # source .venv/bin/activate  # On macOS/Linux
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**:
   Create a `.env` file in the root directory and add your Nvidia API keys:
   ```env
   NVIDIA_API_KEY=your_primary_api_key
   OCR_MODEL=your_ocr_model_api_key
   EMBEDDING=your_embedding_model_api_key
   ```

5. **Start Qdrant via Docker**:
   Ensure Docker is running, then run the Qdrant instance on port 6333:
   ```bash
   docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant
   ```

## Running the Application

**1. Start the FastAPI Backend**
Open a terminal and run:
```bash
python main.py
```
*The backend will be available at http://localhost:8000.*

**2. Start the Streamlit Frontend**
Open a second terminal and run:
```bash
streamlit run app.py
```
*This will open the web interface in your default browser.*

## Features
- **Accurate OCR**: Extracts text chunks and visual bounding boxes from uploaded PDFs and images.
- **Side-by-side Preview**: View original uploaded documents next to the structured OCR results.
- **Semantic Search**: Ask questions and get relevant answers based on document content retrieved from Qdrant.
