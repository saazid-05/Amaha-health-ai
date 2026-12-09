"""
chat.py – Amaha AI chat with persistent memory + RNN-style compression.

Each request:
  1. Authenticate user (JWT)
  2. Load this conversation's DB history  →  recent msgs + RNN summary
  3. Load cross-session memory hint        →  what user said in past chats
  4. Optionally inject patient vitals
  5. Build full prompt and stream from Groq
  6. After stream completes, persist both user+assistant turns to DB
  7. If turn count ≥ COMPRESS_THRESHOLD, compress old turns asynchronously
"""
from __future__ import annotations

import asyncio
import base64
import os
import uuid
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_db
from ..models.user import User
from ..services import auth_service, chat_memory_service

router = APIRouter(prefix="/api/chat", tags=["chat"])
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/token")

# ─── Auth dependency ──────────────────────────────────────────────────────────

def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> User:
    token_data = auth_service.decode_token(token)
    if not token_data:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    user = auth_service.get_user_by_username(db, token_data.username)
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="User not found or inactive")
    return user


# ─── Groq client ─────────────────────────────────────────────────────────────

def get_groq_client():
    key = settings.GROQ_API_KEY
    if not key:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY not configured")
    try:
        from groq import Groq
        return Groq(api_key=key)
    except ImportError:
        raise HTTPException(status_code=503, detail="groq package not installed")


# ─── Schemas ─────────────────────────────────────────────────────────────────

class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    conversation_id: str
    messages: List[Message]        # the NEW user message (last item) only needed
    language: str = "en"
    patient_id: Optional[str] = None   # if user has a patient selected
    images: Optional[List[str]] = None  # base64-encoded images or URLs


class ConversationsResponse(BaseModel):
    conversations: list


# ─── System prompt ───────────────────────────────────────────────────────────

BASE_SYSTEM = (
    "You are Amaha, a warm and knowledgeable personal health assistant, like a trusted doctor "
    "friend who explains things in plain, conversational language.\n\n"
    "Your personality:\n"
    "- Talk like a real person. Be warm and empathetic.\n"
    "- If someone is worried, acknowledge their concern before giving information.\n"
    "- Use natural language: say 'I would suggest...' not 'It is recommended that...'\n"
    "- Ask follow-up questions. Remember what the user told you earlier.\n"
    "- Keep responses focused and avoid unnecessary caveats.\n\n"
    "Your rules:\n"
    "- You are NOT a replacement for a real doctor. For serious symptoms, encourage seeing a professional.\n"
    "- Never diagnose. You can explain conditions and symptoms but never say 'you have X disease'.\n"
    "- If someone describes an emergency (chest pain + sweating + left arm pain, difficulty breathing, "
    "stroke symptoms), tell them to call emergency services IMMEDIATELY.\n"
    "- Always respond in the SAME LANGUAGE the user writes in. Telugu in -> Telugu out. Hindi in -> Hindi out.\n"
    "- Be natural in each language, not a stiff translation.\n\n"
    "You cover: vitals monitoring, symptoms, nutrition, sleep, mental health, medications, fitness, wellness."
)


def build_system_prompt(
    memory_summary: str,
    cross_session_hint: str,
    patient_context: str,
    username: str,
) -> str:
    parts = [BASE_SYSTEM]

    parts.append(f"\nThe user's name (account) is: {username}.")

    if memory_summary:
        parts.append(
            "\n\n--- MEMORY (earlier in this conversation) ---\n"
            + memory_summary
            + "\n--- END MEMORY ---"
        )

    if cross_session_hint:
        parts.append(
            "\n\n--- WHAT THIS USER HAS TOLD YOU IN PAST SESSIONS ---\n"
            + cross_session_hint
            + "\n--- END PAST CONTEXT ---\n"
            "Use this to remember their name, conditions, concerns mentioned before."
        )

    if patient_context:
        parts.append(
            "\n\n--- CURRENT PATIENT HEALTH DATA ---\n"
            + patient_context
            + "\n--- END PATIENT DATA ---\n"
            "Reference these vitals when relevant."
        )

    return "\n".join(parts)


# ─── Routes ──────────────────────────────────────────────────────────────────

@router.post("/upload-image")
async def upload_image(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
):
    """Upload an image and return base64 encoded data for chat."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are allowed")
    
    # Read file and convert to base64
    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:  # 10MB limit
        raise HTTPException(status_code=400, detail="Image too large (max 10MB)")
    
    base64_image = base64.b64encode(contents).decode("utf-8")
    mime_type = file.content_type or "image/jpeg"
    
    return {
        "base64": f"data:{mime_type};base64,{base64_image}",
        "filename": file.filename,
        "size": len(contents),
    }


@router.get("/conversations", response_model=ConversationsResponse)
def list_conversations(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    convs = chat_memory_service.get_conversations(db, current_user.username)
    return {"conversations": convs}


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(
    conversation_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    chat_memory_service.delete_conversation(db, current_user.username, conversation_id)


@router.get("/history/{conversation_id}")
def get_history(
    conversation_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    recent, summary = chat_memory_service.load_context(
        db, current_user.username, conversation_id
    )
    return {"messages": recent, "memory_summary": summary}


@router.post("/stream")
async def chat_stream(
    req: ChatRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Stream a Groq response while persisting the full conversation to the DB.
    The model always has:
      - RNN-compressed summary of earlier turns in this conversation
      - cross-session memory hint from past chats
      - optional patient vitals injected into the system prompt
    """
    client = get_groq_client()

    # Pull the new user message (last in the list sent by client)
    new_user_msg = req.messages[-1].content if req.messages else ""
    if not new_user_msg.strip() and not req.images:
        raise HTTPException(status_code=400, detail="Empty message")

    # Handle images - store references and prepare for vision model
    images_data = req.images if req.images else []
    image_analysis = ""
    
    # If images are provided, analyze them
    if images_data:
        # For now, just note that images are attached
        # In production, you'd use Groq's vision model or another service
        image_count = len(images_data)
        image_analysis = f"\n\n[User attached {image_count} image(s) to this message]"
        new_user_msg = new_user_msg + image_analysis if new_user_msg else f"[Image attachment - please analyze]"

    # 1. Load DB history for this conversation
    db_recent, memory_summary = chat_memory_service.load_context(
        db, current_user.username, req.conversation_id
    )

    # 2. Cross-session hint (what user said in other past chats)
    cross_hint = chat_memory_service.load_recent_across_sessions(
        db, current_user.username, limit=8
    )

    # 3. Patient vitals context
    patient_ctx = ""
    if req.patient_id:
        patient_ctx = chat_memory_service.build_patient_context(db, req.patient_id)

    # 4. Build full prompt
    system_prompt = build_system_prompt(
        memory_summary, cross_hint, patient_ctx, current_user.username
    )

    # 5. Merge DB history + new message (avoid duplicating if already saved)
    history_contents = {m["content"] for m in db_recent}
    all_messages = list(db_recent)
    if new_user_msg not in history_contents:
        all_messages.append({"role": "user", "content": new_user_msg})

    # 6. Build Groq messages list
    groq_messages = [{"role": "system", "content": system_prompt}]
    for m in all_messages[-20:]:      # hard cap to stay within token limits
        groq_messages.append({"role": m["role"], "content": m["content"]})

    # 7. Save user turn to DB now (before streaming so it's always persisted)
    images_str = ",".join(images_data) if images_data else None
    chat_memory_service.save_message(
        db, current_user.username, req.conversation_id,
        "user", new_user_msg, req.patient_id, images=images_str
    )

    # Capture primitive values now — the generator runs after the request
    # context ends and current_user / db may be detached by then.
    _username       = current_user.username
    _conversation_id = req.conversation_id
    _patient_id     = req.patient_id

    # 8. Stream and collect the full assistant response
    collected: list[bytes] = []

    def generate():
        try:
            stream = client.chat.completions.create(
                model=settings.GROQ_MODEL,
                messages=groq_messages,
                stream=True,
                max_tokens=1024,
                temperature=0.7,
                extra_body={"reasoning_effort": "none"},
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    encoded = delta.encode("utf-8")
                    collected.append(encoded)
                    yield encoded
        except Exception as e:
            err = f"\n\n[Error: {str(e)}]".encode("utf-8")
            collected.append(err)
            yield err
        finally:
            # 9. Persist assistant reply after stream finishes
            full_reply = b"".join(collected).decode("utf-8", errors="replace")
            if full_reply:
                # Open a fresh DB session — the request session is closed
                from ..database import SessionLocal
                _db = SessionLocal()
                try:
                    chat_memory_service.save_message(
                        _db, _username, _conversation_id,
                        "assistant", full_reply, _patient_id
                    )
                    # 10. RNN compression if history is long
                    if chat_memory_service.should_compress(
                        _db, _username, _conversation_id
                    ):
                        try:
                            chat_memory_service.compress_history(
                                _db, _username, _conversation_id,
                                client, settings.GROQ_MODEL
                            )
                        except Exception:
                            pass
                finally:
                    _db.close()

    return StreamingResponse(
        generate(),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
