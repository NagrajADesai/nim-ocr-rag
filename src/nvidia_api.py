import os
import requests
import base64
from openai import OpenAI
import io
from PIL import Image

import config

# ==========================================
# API Clients Initialization
# ==========================================
embedding_client = OpenAI(
    api_key=config.EMBEDDING_API_KEY,
    base_url=config.NVIDIA_BASE_URL
)

chat_client = OpenAI(
    api_key=config.NVIDIA_API_KEY,
    base_url=config.NVIDIA_BASE_URL
)

def optimize_image(image_bytes: bytes, max_b64_len: int = config.MAX_IMAGE_B64_LEN) -> bytes:
    """Optimize image size to fit within API constraints before sending."""
    max_size_bytes = (max_b64_len * 3) // 4
    if len(image_bytes) <= max_size_bytes:
        return image_bytes
    
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    scale = 1.0
    quality = 85
    
    while True:
        buf = io.BytesIO()
        if scale < 1.0:
            new_size = (int(img.width * scale), int(img.height * scale))
            temp_img = img.resize(new_size, Image.Resampling.LANCZOS)
        else:
            temp_img = img
            
        temp_img.save(buf, format='JPEG', quality=quality)
        new_bytes = buf.getvalue()
        
        if len(new_bytes) <= max_size_bytes or scale < 0.3:
            return new_bytes
            
        if quality > 40:
            quality -= 15
        else:
            scale *= 0.8
            quality = 70

def parse_ocr_blocks(detections: list) -> str:
    """Parse OCR text blocks into structured text lines by grouping Y values."""
    lines = []
    for det in detections:
        if 'text_prediction' in det and 'text' in det['text_prediction'] and 'bounding_box' in det:
            text = det['text_prediction']['text']
            points = det['bounding_box']['points']
            if points:
                cy = sum(p['y'] for p in points) / len(points)
                cx = sum(p['x'] for p in points) / len(points)
                lines.append((cy, cx, text))
            
    if not lines:
        return ""
        
    lines.sort(key=lambda item: item[0])
    rows = []
    current_row = [lines[0]]
    # Group by Y coordinate (1.5% vertical tolerance)
    y_threshold = 0.015 
    
    for item in lines[1:]:
        if abs(item[0] - current_row[0][0]) < y_threshold:
            current_row.append(item)
        else:
            rows.append(current_row)
            current_row = [item]
    rows.append(current_row)
    
    output = []
    for row in rows:
        row.sort(key=lambda item: item[1]) # Sort left-to-right
        output.append(" | ".join(item[2] for item in row))
        
    return "\n".join(output)

def extract_text_from_image(image_bytes: bytes) -> tuple[str, list]:
    """Send image to Nvidia Nemotron OCR API to extract texts and bounding boxes."""
    image_bytes = optimize_image(image_bytes)
    invoke_url = config.OCR_INVOKE_URL
    image_b64 = base64.b64encode(image_bytes).decode('utf-8')

    headers = {
        "Authorization": f"Bearer {config.OCR_API_KEY}",
        "Accept": "application/json"
    }

    payload = {
        "input": [
            {
                "type": "image_url",
                "url": f"data:image/png;base64,{image_b64}"
            }
        ]
    }

    response = requests.post(invoke_url, headers=headers, json=payload)
    response.raise_for_status()
    res = response.json()
    
    # Handle response format flexibility
    if isinstance(res, dict) and 'choices' in res:
        return res['choices'][0]['message']['content'], []
    elif isinstance(res, dict) and 'data' in res:
        if isinstance(res['data'], list) and len(res['data']) > 0:
            if 'text_detections' in res['data'][0]:
                dets = res['data'][0]['text_detections']
                return parse_ocr_blocks(dets), dets
            if 'content' in res['data'][0]: return res['data'][0]['content'], []
            if 'text' in res['data'][0]: return res['data'][0]['text'], []
    
    return str(res), []

def create_embeddings(text_chunks: list[str]) -> list[list[float]]:
    """Create vector embeddings for a list of text chunks using Llama embedding API"""
    if not text_chunks: return []
    response = embedding_client.embeddings.create(
        input=text_chunks,
        model=config.EMBEDDING_MODEL_NAME,
        encoding_format="float",
        extra_body={"input_type": "query", "truncate": "NONE"}
    )
    return [data.embedding for data in response.data]

def create_embedding(text: str) -> list[float]:
    return create_embeddings([text])[0]

def generate_rag_response(query: str, context_chunks: list[str]) -> str:
    if not context_chunks:
        return "I couldn't find any relevant information in the documents to answer your question."
        
    context_text = "\n\n---\n\n".join(context_chunks)
    
    prompt = f"""You are a helpful analytical assistant answering a user's question based strictly on the extracted document context provided. 
If the context does not contain the answer, clearly state "I don't know based on the provided documents."

DOCUMENT CONTEXT:
{context_text}

USER QUESTION:
{query}
"""
    
    response = chat_client.chat.completions.create(
        model=config.CHAT_MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=config.CHAT_TEMPERATURE,
        max_tokens=config.CHAT_MAX_TOKENS,
    )
    
    return response.choices[0].message.content
