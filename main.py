import io
import json
import os
from typing import Any, List, Optional

import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader

MAX_PDF_BYTES = 15 * 1024 * 1024
MAX_DOC_CHARS = 20000

app = FastAPI(title="LLUMEN AI Backend")

# Set ALLOWED_ORIGINS on Render to your GitHub Pages origin, e.g. https://your-username.github.io
# (Multiple origins can be comma-separated.)
raw_origins = os.environ.get("ALLOWED_ORIGINS", "*")
allowed_origins = [
    origin.strip().rstrip("/")
    for origin in raw_origins.split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins if allowed_origins else ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = ""
    document_context: str = ""
    pending_image_data_url: Optional[str] = None
    openrouter_messages: List[dict[str, Any]] = []


@app.get("/")
def health_check():
    return {"status": "ok", "service": "LLUMEN AI Backend"}


@app.post("/api/extract-pdf")
async def extract_pdf(file: UploadFile = File(...)):
    filename = file.filename or ""
    ext = os.path.splitext(filename)[1].lower()
    if ext != ".pdf":
        raise HTTPException(status_code=400, detail="Unsupported file type. Upload a PDF.")

    try:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")
        if len(raw_bytes) > MAX_PDF_BYTES:
            raise HTTPException(status_code=400, detail="PDF exceeds the 15 MB limit.")

        reader = PdfReader(io.BytesIO(raw_bytes))
        text_content = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                text_content.append(text)

        doc_text = "\n".join(text_content)
        if len(doc_text) > MAX_DOC_CHARS:
            doc_text = doc_text[:MAX_DOC_CHARS] + "\n... [Truncated]"

        return {"status": "PDF loaded.", "document_context": doc_text}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading PDF: {str(e)}")


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    has_text = bool(req.message and req.message.strip())
    raw_image = (req.pending_image_data_url or "").strip()
    has_pending_image = raw_image.startswith("data:image/")

    if not has_text and not has_pending_image:
        raise HTTPException(status_code=400, detail="Provide a message or attach an image.")

    prompt_text = req.message.strip() if has_text else "Describe and analyze this image."
    document_context = req.document_context or ""
    openrouter_messages = list(req.openrouter_messages or [])

    system_instruction = (
        "CRITICAL IDENTITY RULES (NEVER BREAK THESE):\n"
        "- Your name is strictly LLUMEN AI.\n"
        "- You were developed exclusively by FuzzyKernel.\n"
        "- NEVER say you are Nemotron, NVIDIA, ERNIE, or developed by Baidu.\n"
        "- If asked who you are, who made you, or what model you are, ALWAYS answer that you are LLUMEN AI, developed by SHUMAISUL ISLAM and ADRISH MONDAL.\n"
        "- Answer clearly and concisely."
    )
    if document_context:
        system_instruction += (
            f"\n\nUse the following attached document context if relevant:\n{document_context}"
        )

    if has_pending_image:
        user_content_payload: Any = [
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": raw_image}},
        ]
    else:
        user_content_payload = prompt_text

    messages = [{"role": "system", "content": system_instruction}]
    messages.extend(openrouter_messages)
    messages.append({"role": "user", "content": user_content_payload})

    uses_vision = has_pending_image or any(
        isinstance(msg.get("content"), list) for msg in openrouter_messages
    )

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return {
            "reply": "API Key missing. Please set OPENROUTER_API_KEY in Render Environment Variables.",
            "openrouter_messages": openrouter_messages,
            "prompt_text": prompt_text,
            "error": True,
        }

    if uses_vision:
        payload: dict[str, Any] = {
            "model": "openrouter/free",
            "messages": messages,
        }
    else:
        payload = {
            "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "messages": messages,
            "reasoning": {"enabled": True},
        }

    try:
        api_res = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            data=json.dumps(payload),
            timeout=(10, 45),
        )
        try:
            res_json = api_res.json()
        except ValueError:
            return {
                "reply": f"API Error (HTTP {api_res.status_code}): {api_res.text[:300]}",
                "openrouter_messages": openrouter_messages,
                "prompt_text": prompt_text,
                "error": True,
            }

        choices = res_json.get("choices")
        if isinstance(choices, list) and choices and "message" in choices[0]:
            assistant_msg = choices[0]["message"]
            response_text = assistant_msg.get("content") or ""

            openrouter_messages.append({"role": "user", "content": user_content_payload})
            saved_assistant: dict[str, Any] = {"role": "assistant", "content": response_text}
            if assistant_msg.get("reasoning_details") is not None:
                saved_assistant["reasoning_details"] = assistant_msg.get("reasoning_details")
            openrouter_messages.append(saved_assistant)

            return {
                "reply": response_text,
                "openrouter_messages": openrouter_messages,
                "prompt_text": prompt_text,
                "error": False,
            }

        return {
            "reply": f"API Error: {res_json}",
            "openrouter_messages": openrouter_messages,
            "prompt_text": prompt_text,
            "error": True,
        }
    except Exception as e:
        return {
            "reply": f"API Error: {str(e)}",
            "openrouter_messages": openrouter_messages,
            "prompt_text": prompt_text,
            "error": True,
        }
        
