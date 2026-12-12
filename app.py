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
from youtube_transcript_api import YouTubeTranscriptApi

try:
    from gtts import gTTS

    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False

# ==============================================================================
# Configuration & Styling
# ==============================================================================
MODEL_ID = "openai/gpt-oss-20b"
MAX_CONTEXT_CHARS = 280_000  # Fits comfortably within the 131K token window

st.set_page_config(
    page_title="Note AI — Intelligent Research Notebook",
    page_icon="📓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    .note-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 1rem 1.4rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
        margin-bottom: 1.2rem;
        border: 1px solid rgba(148, 163, 184, 0.2);
    }
    .note-header h1 {
        margin: 0;
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .note-header p {
        margin: 0.15rem 0 0 0;
        font-size: 0.88rem;
        color: #cbd5e1;
    }
    .model-pill {
        background: rgba(56, 189, 248, 0.15);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        font-family: monospace;
    }

    .surface-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.9rem;
    }
    .scene-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-left: 4px solid #3b82f6;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.9rem;
    }
    .scene-meta {
        font-size: 0.78rem;
        font-weight: 600;
        color: #3b82f6;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.35rem;
    }
    .source-badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        background: rgba(59, 130, 246, 0.14);
        color: #3b82f6;
        margin-right: 0.4rem;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.2);
        padding-bottom: 0.25rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==============================================================================
# Session State Initialization
# ==============================================================================
def init_session_state() -> None:
    defaults = {
        "notebook_title": "Untitled Research Notebook",
        "sources": [],
        "messages": [],
        "guide_summary": "",
        "suggested_questions": [],
        "studio_artifacts": [],
        "video_storyboard": None,
        "pending_prompt": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


# ==============================================================================
# Groq Client & LLM Helpers
# ==============================================================================
@st.cache_resource
def get_groq_client():
    try:
        api_key = st.secrets.get("GROQ_API_KEY", "").strip()
    except Exception:
        api_key = ""
    if not api_key:
        return None
    return Groq(api_key=api_key)


def get_active_sources() -> list:
    return [s for s in st.session_state.sources if s.get("active", True)]


def build_sources_context(sources: list, max_chars: int = MAX_CONTEXT_CHARS) -> str:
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
            body = body[:remaining] + "\n...[truncated due to context limit]"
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
        raise RuntimeError("GROQ_API_KEY is missing from Streamlit secrets.")
    resp = client.chat.completions.create(
        model=MODEL_ID,
        messages=messages,
        temperature=temperature,
        max_completion_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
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
        raise RuntimeError("GROQ_API_KEY is missing from Streamlit secrets.")
    stream = client.chat.completions.create(
        model=MODEL_ID,
        messages=messages,
        temperature=temperature,
        max_completion_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


# ==============================================================================
# Multi-Source Ingestion Parsers (PDF, DOCX, TXT, Web URL, YouTube, Pasted Text)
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
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[Page {i}]\n{text.strip()}")
    return "\n\n".join(pages)


def extract_docx(file_bytes: bytes) -> str:
    doc = Document(io.BytesIO(file_bytes))
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip() for cell in row.cells if cell.text.strip()
            )
            if row_text:
                parts.append(row_text)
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
    lines = [line.strip() for line in soup.get_text(separator="\n").splitlines()]
    text = "\n".join(line for line in lines if len(line) > 2)
    return title, text


def extract_youtube_video_id(url: str):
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
    video_id = extract_youtube_video_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL or video ID.")

    ytt_api = YouTubeTranscriptApi()
    if hasattr(ytt_api, "fetch"):
        fetched = ytt_api.fetch(video_id)
        segments = fetched.to_raw_data()
    else:
        segments = YouTubeTranscriptApi.get_transcript(video_id)

    lines = []
    for seg in segments:
        ts = str(timedelta(seconds=int(seg.get("start", 0))))
        text = seg.get("text", "").replace("\n", " ").strip()
        if text:
            lines.append(f"[{ts}] {text}")
    return f"YouTube: {video_id}", "\n".join(lines)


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
    tts = gTTS(text=spoken, lang="en", slow=False)
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()


# ==============================================================================
# Reusable Source Uploader UI (Used in both Sidebar and Sources Tab)
# ==============================================================================
def render_source_uploader(prefix: str, compact: bool = False) -> None:
    options = [
        "📄 Files (PDF, DOCX, TXT)",
        "🌐 Web URL",
        "▶️ YouTube",
        "📝 Paste Text",
    ]
    if compact:
        src_mode = st.selectbox(
            "Source Type",
            options,
            key=f"{prefix}_src_mode",
            label_visibility="collapsed",
        )
    else:
        src_mode = st.radio(
            "Source Type",
            options,
            horizontal=True,
            key=f"{prefix}_src_mode",
            label_visibility="collapsed",
        )

    if src_mode == "📄 Files (PDF, DOCX, TXT)":
        uploaded_files = st.file_uploader(
            "Upload PDF, DOCX, TXT, or MD files",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
            key=f"{prefix}_file_uploader",
        )
        if st.button(
            "📥 Add Uploaded Files",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
            key=f"{prefix}_btn_files",
        ):
            added = 0
            for uf in uploaded_files:
                try:
                    raw_bytes = uf.read()
                    ext = uf.name.lower().rsplit(".", 1)[-1]
                    if ext == "pdf":
                        text = extract_pdf(raw_bytes)
                        stype = "PDF"
                    elif ext == "docx":
                        text = extract_docx(raw_bytes)
                        stype = "DOCX"
                    else:
                        text = extract_txt(raw_bytes)
                        stype = "TXT"
                    add_source(uf.name, stype, text)
                    added += 1
                except Exception as e:
                    st.error(f"Failed to parse `{uf.name}`: {e}")
            if added:
                st.toast(f"Added {added} file(s)!", icon="✅")
                st.rerun()

    elif src_mode == "🌐 Web URL":
        web_url = st.text_input(
            "Article or Webpage URL",
            placeholder="https://example.com/article",
            key=f"{prefix}_web_url",
        )
        if st.button(
            "🌐 Fetch & Add URL",
            type="primary",
            use_container_width=True,
            disabled=not web_url.strip(),
            key=f"{prefix}_btn_web",
        ):
            with st.spinner("Scraping webpage text..."):
                try:
                    title, text = extract_web_url(web_url.strip())
                    add_source(title, "WEB", text)
                    st.toast(f"Added: {title}", icon="🌐")
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not fetch URL: {e}")

    elif src_mode == "▶️ YouTube":
        yt_url = st.text_input(
            "YouTube Video URL or ID",
            placeholder="https://www.youtube.com/watch?v=...",
            key=f"{prefix}_yt_url",
        )
        if st.button(
            "▶️ Fetch Transcript",
            type="primary",
            use_container_width=True,
            disabled=not yt_url.strip(),
            key=f"{prefix}_btn_yt",
        ):
            with st.spinner("Fetching YouTube transcript..."):
                try:
                    title, text = extract_youtube_transcript(yt_url.strip())
                    add_source(title, "YOUTUBE", text)
                    st.toast(f"Added: {title}", icon="▶️")
                    st.rerun()
                except Exception as e:
                    st.error(
                        f"Could not fetch transcript (ensure captions are enabled): {e}"
                    )

    elif src_mode == "📝 Paste Text":
        paste_title = st.text_input(
            "Note Title",
            placeholder="Meeting Notes / Excerpt",
            key=f"{prefix}_paste_title",
        )
        paste_body = st.text_area(
            "Paste your text here",
            height=140 if compact else 220,
            placeholder="Paste articles, notes, or transcripts...",
            key=f"{prefix}_paste_body",
        )
        if st.button(
            "📝 Add Pasted Text",
            type="primary",
            use_container_width=True,
            disabled=not paste_body.strip(),
            key=f"{prefix}_btn_paste",
        ):
            try:
                add_source(paste_title or "Pasted Note", "TEXT", paste_body)
                st.toast("Added text source!", icon="📝")
                st.rerun()
            except Exception as e:
                st.error(str(e))


# ==============================================================================
# Sidebar (Always-accessible Add Sources + Model Controls)
# ==============================================================================
with st.sidebar:
    st.markdown("### 📓 Note AI")
    st.caption("NotebookLM-style workspace powered by Groq")

    st.session_state.notebook_title = st.text_input(
        "Notebook Title",
        value=st.session_state.notebook_title,
        label_visibility="collapsed",
        placeholder="Name your notebook...",
    )

    client_ready = get_groq_client() is not None
    if client_ready:
        st.success(f"Connected: `{MODEL_ID}`", icon="✅")
    else:
        st.error("Missing `GROQ_API_KEY` in Streamlit Secrets", icon="🔑")

    st.divider()

    # Quick Add Sources right in the sidebar
    with st.expander(
        "➕ Add Sources (PDF, DOCX, URL, YouTube)",
        expanded=(len(st.session_state.sources) == 0),
    ):
        render_source_uploader(prefix="sb", compact=True)

    st.divider()

    active_sources = get_active_sources()
    total_words = sum(s["words"] for s in active_sources)
    est_tokens = int(total_words * 1.33)

    col_m1, col_m2 = st.columns(2)
    col_m1.metric(
        "Active Sources", f"{len(active_sources)}/{len(st.session_state.sources)}"
    )
    col_m2.metric("Est. Tokens", f"{est_tokens:,}")

    st.divider()
    st.markdown("**Model Settings**")
    reasoning_effort = st.select_slider(
        "Reasoning Effort",
        options=["low", "medium", "high"],
        value="medium",
        help="Controls depth of reasoning for openai/gpt-oss-20b.",
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.35, 0.05)

    st.divider()
    c_btn1, c_btn2 = st.columns(2)
    if c_btn1.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if c_btn2.button("Reset All", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()


# ==============================================================================
# Top Header
# ==============================================================================
st.markdown(
    f"""
    <div class="note-header">
        <div>
            <h1>📓 {st.session_state.notebook_title}</h1>
            <p>Grounded Q&A • Studio Synthesis • Multi-Source Library • Video Script & Storyboard</p>
        </div>
        <div class="model-pill">{MODEL_ID}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not client_ready:
    st.warning(
        "**Setup Required:** Add your Groq API key to `.streamlit/secrets.toml` "
        "(or Streamlit Community Cloud → *App Settings → Secrets*):\n\n"
        '```toml\nGROQ_API_KEY = "gsk_your_api_key_here"\n```'
    )

# ==============================================================================
# Main Navigation Tabs
# ==============================================================================
tab_chat, tab_studio, tab_sources, tab_video = st.tabs(
    [
        "💬 Chat & Guide",
        "🎙️ Studio",
        f"📚 Sources ({len(st.session_state.sources)})",
        "🎬 Video Overview Script & Storyboard",
    ]
)

# ==============================================================================
# TAB 1: CHAT & GUIDE
# ==============================================================================
with tab_chat:
    active_sources = get_active_sources()

    with st.expander(
        "🧭 Notebook Guide — Executive Summary & Suggested Questions", expanded=True
    ):
        if not active_sources:
            st.info(
                "👈 Upload a **PDF, DOCX, TXT, Web URL, YouTube link, or pasted text** using the **➕ Add Sources** panel in the left sidebar (or in the **📚 Sources** tab) to get started."
            )
        else:
            col_g1, col_g2 = st.columns([4, 1])
            with col_g1:
                st.caption(
                    f"Grounded across **{len(active_sources)}** active source(s) ({total_words:,} words)."
                )
            with col_g2:
                gen_guide = st.button(
                    "✨ Refresh Guide",
                    use_container_width=True,
                    disabled=not client_ready,
                )

            if gen_guide:
                with st.spinner("Synthesizing Notebook Guide..."):
                    ctx = build_sources_context(active_sources)
 
