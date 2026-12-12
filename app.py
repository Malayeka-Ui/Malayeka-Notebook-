import io
import json
import re
import uuid
from datetime import datetime, timedelta
from urllib.parse import parse_qs, urlparse

import requests
import streamlit as st
from bs4 import BeautifulSoup
from docx import Document
from groq import Groq
from pypdf import PdfReader

try:
    from youtube_transcript_api import YouTubeTranscriptApi

    YT_AVAILABLE = True
except ImportError:
    YT_AVAILABLE = False

try:
    from gtts import gTTS

    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False

# ==============================================================================
# Page Config & Styling
# ==============================================================================
MODEL_ID = "openai/gpt-oss-20b"
MAX_CONTEXT_CHARS = 240_000

st.set_page_config(
    page_title="Note AI — Intelligent Research Notebook",
    page_icon="📓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        .note-banner {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
            padding: 1rem 1.4rem;
            border-radius: 14px;
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #f8fafc;
            margin-bottom: 1.1rem;
            border: 1px solid rgba(148, 163, 184, 0.22);
        }
        .note-banner h1 {
            margin: 0;
            font-size: 1.5rem;
            font-weight: 700;
            color: #ffffff;
        }
        .note-banner p {
            margin: 0.15rem 0 0 0;
            font-size: 0.86rem;
            color: #cbd5e1;
        }
        .model-badge {
            background: rgba(56, 189, 248, 0.15);
            color: #7dd3fc;
            border: 1px solid rgba(56, 189, 248, 0.35);
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            font-family: monospace;
        }
        .card-box {
            background: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.85rem;
        }
        .scene-card {
            background: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-left: 4px solid #3b82f6;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.85rem;
        }
        .scene-meta {
            font-size: 0.78rem;
            font-weight: 700;
            color: #3b82f6;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.4rem;
        }
        .type-pill {
            display: inline-block;
            padding: 0.12rem 0.55rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            background: rgba(59, 130, 246, 0.15);
            color: #3b82f6;
            margin-right: 0.4rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# Session State
# ==============================================================================
def init_state() -> None:
    defaults = {
        "notebook_title": "Note AI Workspace",
        "sources": [],
        "messages": [],
        "guide_summary": "",
        "suggested_questions": [],
        "studio_artifacts": [],
        "video_storyboard": None,
        "pending_prompt": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()


# ==============================================================================
# Groq API Client & Helpers
# ==============================================================================
def get_api_key() -> str:
    try:
        for key_name in ("GROQ_API_KEY", "groq_api_key", "API_KEY"):
            val = st.secrets.get(key_name, "")
            if isinstance(val, str) and val.strip():
                return val.strip()
        if "groq" in st.secrets and isinstance(st.secrets["groq"], dict):
            val = st.secrets["groq"].get("api_key", "")
            if isinstance(val, str) and val.strip():
                return val.strip()
    except Exception:
        pass
    return ""


def get_groq_client():
    api_key = get_api_key()
    if not api_key:
        return None
    return Groq(api_key=api_key)


def get_active_sources() -> list:
    return [s for s in st.session_state.sources if s.get("active", True)]


def build_context(sources: list, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    if not sources:
        return ""
    blocks = []
    used = 0
    for idx, src in enumerate(sources, start=1):
        header = f"\n--- [Source {idx}: {src['title']} ({src['type']})] ---\n"
        body = src["content"].strip()
        remaining = max_chars - used - len(header)
        if remaining <= 200:
            break
        if len(body) > remaining:
            body = body[:remaining] + "\n...[truncated]"
        blocks.append(header + body)
        used += len(header) + len(body)
    return "\n".join(blocks)


def groq_complete(
    messages: list,
    temperature: float = 0.4,
    max_tokens: int = 4096,
    reasoning_effort: str = "medium",
) -> str:
    client = get_groq_client()
    if client is None:
        raise RuntimeError(
            "GROQ_API_KEY not found in Streamlit Secrets. Add GROQ_API_KEY in App Settings -> Secrets."
        )
    try:
        resp = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            stream=False,
        )
    except TypeError:
        resp = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )
    return resp.choices[0].message.content or ""


def groq_stream(
    messages: list,
    temperature: float = 0.4,
    max_tokens: int = 4096,
    reasoning_effort: str = "medium",
):
    client = get_groq_client()
    if client is None:
        raise RuntimeError(
            "GROQ_API_KEY not found in Streamlit Secrets. Add GROQ_API_KEY in App Settings -> Secrets."
        )
    try:
        stream = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            stream=True,
        )
    except TypeError:
        stream = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


# ==============================================================================
# Multi-Source Ingestion Functions
# ==============================================================================
def add_source(title: str, source_type: str, content: str) -> None:
    cleaned = re.sub(r"\n{3,}", "\n\n", content.strip())
    if not cleaned:
        raise ValueError("No readable text could be extracted from this source.")
    st.session_state.sources.append(
        {
            "id": str(uuid.uuid4())[:8],
            "title": title.strip() or f"Untitled {source_type}",
            "type": source_type,
            "content": cleaned,
            "words": len(cleaned.split()),
            "active": True,
            "added_at": datetime.now().strftime("%H:%M"),
        }
    )


def extract_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        txt = page.extract_text() or ""
        if txt.strip():
            pages.append(f"[Page {i}]\n{txt.strip()}")
    return "\n\n".join(pages)


def extract_docx(file_bytes: bytes) -> str:
    doc = Document(io.BytesIO(file_bytes))
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_txt = " | ".join(
                c.text.strip() for c in row.cells if c.text.strip()
            )
            if row_txt:
                parts.append(row_txt)
    return "\n\n".join(parts)


def extract_txt(file_bytes: bytes) -> str:
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1", errors="ignore")


def extract_web_url(url: str) -> tuple:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else url
    for tag in soup(
        ["script", "style", "noscript", "header", "footer", "nav", "aside"]
    ):
        tag.decompose()
    lines = [ln.strip() for ln in soup.get_text(separator="\n").splitlines()]
    text = "\n".join(ln for ln in lines if len(ln) > 2)
    return title, text


def extract_youtube_id(url: str):
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if host in ("youtu.be", "www.youtu.be"):
        return parsed.path.lstrip("/").split("/")[0] or None
    if "youtube.com" in host:
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0] in ("embed", "shorts", "live", "v"):
            return parts[1]
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url.strip()):
        return url.strip()
    return None


def extract_youtube_transcript(url: str) -> tuple:
    if not YT_AVAILABLE:
        raise RuntimeError("youtube-transcript-api is not installed.")
    video_id = extract_youtube_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL or 11-character video ID.")
    ytt_api = YouTubeTranscriptApi()
    if hasattr(ytt_api, "fetch"):
        segments = ytt_api.fetch(video_id).to_raw_data()
    else:
        segments = YouTubeTranscriptApi.get_transcript(video_id)
    lines = []
    for seg in segments:
        ts = str(timedelta(seconds=int(seg.get("start", 0))))
        txt = seg.get("text", "").replace("\n", " ").strip()
        if txt:
            lines.append(f"[{ts}] {txt}")
    return f"YouTube ({video_id})", "\n".join(lines)


def generate_tts_audio(script_text: str):
    if not GTTS_AVAILABLE:
        return None
    clean_lines = []
    for line in script_text.splitlines():
        line = re.sub(r"^\*\*?[A-Za-z0-9 _-]+:\*\*?\s*", "", line.strip())
        line = re.sub(r"\[.*?\]|\(.*?\)", "", line)
        line = line.replace("*", "").replace("#", "").strip()
        if line:
            clean_lines.append(line)
    spoken = " ".join(clean_lines)[:12000]
    if not spoken:
        return None
    buf = io.BytesIO()
    gTTS(text=spoken, lang="en", slow=False).write_to_fp(buf)
    buf.seek(0)
    return buf.read()


def load_sample_source() -> None:
    sample_text = (
        "Title: The Shift Toward Local & Hybrid AI Research Workflows\n\n"
        "Modern knowledge workers increasingly rely on grounded AI notebooks to synthesize "
        "PDFs, lecture slides, web articles, and video transcripts without losing track of "
        "citations. Unlike open-ended chatbots that rely solely on pretraining memory, "
        "source-grounded notebooks restrict answers to user-supplied materials and attach "
        "inline source references to every claim.\n\n"
        "Key benefits include faster literature review, automated study guides, two-host "
        "audio briefings for passive listening, and structured video storyboards for "
        "presentations. High-speed inference engines like Groq make multi-document synthesis "
        "near-instantaneous, enabling interactive exploration across tens of thousands of words."
    )
    add_source("Sample Note — Grounded AI Workflows", "TEXT", sample_text)


# ==============================================================================
# Reusable Source Uploader Component
# ==============================================================================
def render_uploader(prefix: str, compact: bool = False) -> None:
    modes = [
        "📄 Upload PDF / DOCX / TXT",
        "🌐 Web URL",
        "▶️ YouTube Transcript",
        "📝 Paste Text",
    ]
    if compact:
        mode = st.selectbox(
            "Choose source type",
            modes,
            key=f"{prefix}_mode",
            label_visibility="collapsed",
        )
    else:
        mode = st.radio(
            "Choose source type",
            modes,
            horizontal=True,
            key=f"{prefix}_mode",
            label_visibility="collapsed",
        )

    if mode == "📄 Upload PDF / DOCX / TXT":
        files = st.file_uploader(
            "Drop PDF, DOCX, TXT, or MD files here",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
            key=f"{prefix}_files",
        )
        if st.button(
            "📥 Add Files to Notebook",
            type="primary",
            use_container_width=True,
            key=f"{prefix}_add_files",
        ):
            if not files:
                st.warning("Please select at least one file first.")
            else:
                added = 0
                for uf in files:
                    try:
                        data = uf.read()
                        ext = uf.name.lower().rsplit(".", 1)[-1]
                        if ext == "pdf":
                            text, stype = extract_pdf(data), "PDF"
                        elif ext == "docx":
                            text, stype = extract_docx(data), "DOCX"
                        else:
                            text, stype = extract_txt(data), "TXT"
                        add_source(uf.name, stype, text)
                        added += 1
                    except Exception as e:
                        st.error(f"Could not read `{uf.name}`: {e}")
                if added:
                    st.toast(f"Added {added} file(s)!", icon="✅")
                    st.rerun()

    elif mode == "🌐 Web URL":
        url = st.text_input(
            "Webpage URL",
            placeholder="https://en.wikipedia.org/wiki/Artificial_intelligence",
            key=f"{prefix}_url",
        )
        if st.button(
            "🌐 Fetch & Add Webpage",
            type="primary",
            use_container_width=True,
            key=f"{prefix}_add_url",
        ):
            if not url.strip():
                st.warning("Enter a valid URL first.")
            else:
                with st.spinner("Fetching webpage..."):
                    try:
                        title, text = extract_web_url(url.strip())
                        add_source(title, "WEB", text)
                        st.toast(f"Added: {title}", icon="🌐")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to fetch URL: {e}")

    elif mode == "▶️ YouTube Transcript":
        yt_url = st.text_input(
            "YouTube URL or Video ID",
            placeholder="https://www.youtube.com/watch?v=...",
            key=f"{prefix}_yt",
        )
        if st.button(
            "▶️ Fetch YouTube Transcript",
            type="primary",
            use_container_width=True,
            key=f"{prefix}_add_yt",
        ):
            if not yt_url.strip():
                st.warning("Enter a YouTube link or video ID first.")
            else:
                with st.spinner("Fetching transcript..."):
                    try:
                        title, text = extract_youtube_transcript(yt_url.strip())
                        add_source(title, "YOUTUBE", text)
                        st.toast(f"Added: {title}", icon="▶️")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Transcript unavailable: {e}")

    elif mode == "📝 Paste Text":
        p_title = st.text_input(
            "Title",
            placeholder="Lecture Notes / Article Excerpt",
            key=f"{prefix}_ptitle",
        )
        p_body = st.text_area(
            "Content",
            height=130 if compact else 200,
            placeholder="Paste any text here...",
            key=f"{prefix}_pbody",
        )
        if st.button(
            "📝 Add Pasted Text",
            type="primary",
            use_container_width=True,
            key=f"{prefix}_add_paste",
        ):
            if not p_body.strip():
                st.warning("Paste some text first.")
            else:
                try:
                    add_source(p_title or "Pasted Note", "TEXT", p_body)
                    st.toast("Added text note!", icon="📝")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))


# ==============================================================================
# Sidebar
# ==============================================================================
with st.sidebar:
    st.markdown("## 📓 Note AI")
    st.session_state.notebook_title = st.text_input(
        "Notebook Title",
        value=st.session_state.notebook_title,
        label_visibility="collapsed",
    )

    client_ready = get_groq_client() is not None
    if client_ready:
        st.success(f"Groq Connected (`{MODEL_ID}`)", icon="✅")
    else:
        st.error("Missing `GROQ_API_KEY` in Secrets", icon="🔑")

    st.divider()
    st.markdown("### ➕ Quick Add Source")
    render_uploader(prefix="sb", compact=True)

    if len(st.session_state.sources) == 0:
        if st.button("✨ Load Sample Source", use_container_width=True):
            load_sample_source()
            st.rerun()

    st.divider()
    active_sources = get_active_sources()
    total_words = sum(s["words"] for s in active_sources)
    m1, m2 = st.columns(2)
    m1.metric("Sources", f"{len(active_sources)}/{len(st.session_state.sources)}")
    m2.metric("Words", f"{total_words:,}")

    st.divider()
    reasoning_effort = st.select_slider(
        "Reasoning Effort",
        options=["low", "medium", "high"],
        value="medium",
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.35, 0.05)

    b1, b2 = st.columns(2)
    if b1.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if b2.button("Reset All", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()


# ==============================================================================
# Header Banner
# ==============================================================================
st.markdown(
    f"""
    <div class="note-banner">
        <div>
            <h1>📓 {st.session_state.notebook_title}</h1>
            <p>Multi-Source Research • Grounded Chat • Audio & Study Studio • Video Script & Storyboard</p>
        </div>
        <div class="model-badge">{MODEL_ID}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not client_ready:
    st.warning(
        'Add `GROQ_API_KEY = "gsk_..."
