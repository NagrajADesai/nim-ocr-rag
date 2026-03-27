import fitz  # PyMuPDF
import io
from config import CHUNK_SIZE, CHUNK_OVERLAP, PDF_RENDER_DPI

def convert_pdf_to_images(pdf_bytes: bytes) -> list[bytes]:
    """Convert a PDF document into a list of image bytes."""
    doc = fitz.open("pdf", pdf_bytes)
    images = []
    for page in doc:
        pix = page.get_pixmap(dpi=PDF_RENDER_DPI)
        img_bytes = pix.tobytes("jpeg")
        images.append(img_bytes)
    return images

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Basic character-based chunking."""
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + chunk_size
        chunks.append(text[start:end])
        start += (chunk_size - overlap)
        
    return chunks
