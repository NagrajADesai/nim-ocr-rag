import streamlit as st
import requests
import base64
import io
from PIL import Image, ImageDraw
from config import API_URL

# ==========================================
# Utility Functions
# ==========================================
def draw_bboxes(image_bytes, detections):
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        draw = ImageDraw.Draw(img)
        width, height = img.size
        
        for i, det in enumerate(detections):
            if 'bounding_box' in det and 'points' in det['bounding_box']:
                points = det['bounding_box']['points']
                if len(points) == 4:
                    xy = [(p['x'] * width, p['y'] * height) for p in points]
                    draw.polygon(xy, outline="#0047AB", width=3)
                    
                    min_x = min(p['x'] for p in points) * width
                    min_y = min(p['y'] for p in points) * height
                    draw.rectangle([min_x, min_y - 15, min_x + 18, min_y], fill="#0047AB")
                    draw.text((min_x + 2, min_y - 14), str(i+1), fill="white")
                    
        return img
    except Exception:
        return None

# ==========================================
# Streamlit App Configuration
# ==========================================
st.set_page_config(page_title="Intelligent OCR", layout="wide", page_icon="📄")

# Define custom CSS for a premium look
st.markdown("""
<style>
    .stApp { background-color: #f6f8fb; }
    h1, h2, h3 { color: #1e293b; }
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);
    }
    .css-1d391kg { padding-top: 2rem; }
    div[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    .stTextArea textarea {
        border-radius: 8px;
        border: 1px solid #cbd5e1;
        font-family: 'Courier New', monospace;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/2/21/Nvidia_logo.svg/1024px-Nvidia_logo.svg.png", width=120)
    st.title("Intelligent OCR")
    st.markdown("Extract text using **Nvidia Nemotron** and search using **Llama 3.2 Embedding**.")
    st.markdown("---")
    
    nav_mode = st.radio("Navigation", ["🔍 Extraction & Save", "💬 AI Chat & Search"])
    st.markdown("---")
    
    if nav_mode != "🔍 Extraction & Save":
        st.info("Switch to **Extraction & Save** to upload new documents to your knowledge base.")


# ----------------- MAIN AREA -----------------
if nav_mode == "🔍 Extraction & Save":
    st.header("Document Extraction")
    
    st.subheader("Document Upload")
    uploaded_file = st.file_uploader("Upload PDF or Image", type=["pdf", "png", "jpg", "jpeg"], label_visibility="collapsed")
    
    if uploaded_file is not None:
        if st.button("🚀 Extract Text", type="primary"):
            with st.spinner("Extracting with Nemotron-OCR..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                try:
                    res = requests.post(f"{API_URL}/extract", files=files)
                    if res.status_code == 200:
                        data = res.json()
                        st.session_state["extracted_text"] = data["text"]
                        st.session_state["filename"] = data["filename"]
                        st.session_state["detections"] = data.get("detections", [])
                        st.success("Extraction Complete!")
                    else:
                        st.error(f"Error: {res.text}")
                except requests.exceptions.ConnectionError:
                    st.error("Failed to connect to backend on port 8000.")
    else:
        # Clear state when file is removed
        for key in ["extracted_text", "filename", "detections"]:
            if key in st.session_state:
                del st.session_state[key]
    
    st.markdown("---")

    if "extracted_text" in st.session_state and uploaded_file is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📄 Input Document")
            if uploaded_file.type == "application/pdf":
                base64_pdf = base64.b64encode(uploaded_file.getvalue()).decode('utf-8')
                pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="650" style="border:1px solid #ddd; border-radius: 8px;"></iframe>'
                st.markdown(pdf_display, unsafe_allow_html=True)
            else:
                st.image(uploaded_file, use_column_width=True)
                
        with col2:
            st.subheader("📝 Structured Output")
            if uploaded_file.type in ["image/png", "image/jpeg", "image/jpg"] and st.session_state.get("detections"):
                img_with_boxes = draw_bboxes(uploaded_file.getvalue(), st.session_state["detections"])
                if img_with_boxes:
                    st.image(img_with_boxes, use_column_width=True, caption="Detected Elements")

            st.markdown("**Review Extracted Text**")
            text_preview = st.text_area("Extracted Text", value=st.session_state["extracted_text"], height=300, label_visibility="collapsed")
            
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("💾 Save to Vector Database", type="primary"):
                with st.spinner("Chunking & embedding via Llama 3.2..."):
                    payload = {"text": text_preview, "source_name": st.session_state["filename"]}
                    try:
                        save_res = requests.post(f"{API_URL}/add_to_db", json=payload)
                        if save_res.status_code == 200:
                            st.success("✅ Successfully vectorized and saved to Qdrant!")
                            del st.session_state["extracted_text"]
                        else:
                            st.error(f"Failed to save: {save_res.text}")
                    except requests.exceptions.ConnectionError:
                        st.error("Failed to connect to backend.")
    else:
        st.write("👆 Please upload a document above and click **Extract Text** to view the structured OCR preview here.")

elif nav_mode == "💬 AI Chat & Search":
    st.header("Knowledge Base Search")
    st.write("Chat with your extracted semantics. **Llama 3.2 Nemoretriever** will find the best contextual matches from Qdrant!")
    st.markdown("---")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
        
    # Render chat interface utilizing newer Streamlit capabilities gently where available
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("View Retrieved Source Documents"):
                    for i, ctx in enumerate(msg["sources"]):
                        st.markdown(f"**Source {i+1}:**\n> {ctx}\n---")
            
    if query := st.chat_input("Ask a question about your documents..."):
        # Add to history
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)
            
        with st.chat_message("assistant"):
            with st.spinner("Reasoning with Llama 3.1..."):
                try:
                    res = requests.post(f"{API_URL}/search", json={"query": query})
                    if res.status_code == 200:
                        data = res.json()
                        answer = data.get("answer", "No response generated.")
                        results = data.get("results", [])
                        
                        st.markdown(answer)
                        if results:
                            with st.expander("View Retrieved Source Documents"):
                                for i, ctx in enumerate(results):
                                    st.markdown(f"**Source {i+1}:**\n> {ctx}\n---")
                                    
                        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": results})
                    else:
                        st.error(f"Generate failed: {res.text}")
                except requests.exceptions.ConnectionError:
                    st.error("Failed to connect to backend.")
