from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from src.nvidia_api import extract_text_from_image, create_embedding, create_embeddings, generate_rag_response
from src.document_processor import convert_pdf_to_images, chunk_text
from src.qdrant_db import store_chunks, search_chunks
from config import API_TITLE, API_HOST, API_PORT

# Initialize FastAPI application
app = FastAPI(title=API_TITLE)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AddToDbRequest(BaseModel):
    text: str
    source_name: str

class SearchRequest(BaseModel):
    query: str

@app.post("/extract")
async def extract_documents(file: UploadFile = File(...)):
    if not file:
        raise HTTPException(status_code=400, detail="No file uploaded")
    
    try:
        file_bytes = await file.read()
        extracted_text = ""
        all_detections = []
        
        if file.filename.lower().endswith(".pdf"):
            images = convert_pdf_to_images(file_bytes)
            for img in images:
                text, dets = extract_text_from_image(img)
                extracted_text += text + "\n\n"
                all_detections.extend(dets)
        elif file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            text, dets = extract_text_from_image(file_bytes)
            extracted_text = text
            all_detections = dets
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")
            
        return {"text": extracted_text.strip(), "filename": file.filename, "detections": all_detections}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/add_to_db")
async def add_to_db(req: AddToDbRequest):
    try:
        chunks = chunk_text(req.text)
        if not chunks:
            return {"status": "success", "message": "No text to save"}
            
        embeddings = create_embeddings(chunks)
        store_chunks(chunks, embeddings, req.source_name)
        return {"status": "success", "message": f"Saved {len(chunks)} chunks to vector database."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search")
async def search_db(req: SearchRequest):
    try:
        query_emb = create_embedding(req.query)
        results = search_chunks(query_emb)
        answer = generate_rag_response(req.query, results)
        return {"answer": answer, "results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # Run the server using configuration
    uvicorn.run(app, host=API_HOST, port=API_PORT)
