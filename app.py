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
# Page Config & Custom CSS
# ==============================================================================
MODEL_ID = "openai/gpt-oss-20b"
MAX_CONTEXT_CHARS = 240_000

st.set_page_config(
    page_title="Note AI - Research Notebook",
    page_icon="📓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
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
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==============================================================================
# Session State
# ==============================================================================
def init_state():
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
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_state()


# ==============================================================================
# Groq API Client & Helpers
# ==============================================================================
def get_api_key():
    try:
        for name in ("GROQ_API_KEY", "groq_api_key", "API_KEY"):
            val = st.secrets.get(name, "")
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


def get_active_sources():
    return [s for s in st.session_state.sources if s.get("active", True)]


def build_context(sources, max_chars=MAX_CONTEXT_CHARS):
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


def groq_complete(messages, temperature=0.4, max_tokens=4096, reasoning_effort="medium"):
    client = get_groq_client()
    if client is None:
        raise RuntimeError("GROQ_API_KEY is missing from Streamlit Secrets.")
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


def groq_stream(messages, temperature=0.4, max_tokens=4096, reasoning_effort="medium"):
    client = get_groq_client()
    if client is None:
        raise RuntimeError("GROQ_API_KEY is missing from Streamlit Secrets.")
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
# Multi-Source Ingestion Parsers
# ==============================================================================
def add_source(title, source_type, content):
    cleaned = re.sub(r"\n{3,}", "\n\n", content.strip())
    if not cleaned:
        raise ValueError("No readable text could be extracted.")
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


def extract_pdf(file_bytes):
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        txt = page.extract_text() or ""
        if txt.strip():
            pages.append(f"[Page {i}]\n{txt.strip()}")
    return "\n\n".join(pages)


def extract_docx(file_bytes):
    doc = Document(io.BytesIO(file_bytes))
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_txt = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
            if row_txt:
                parts.append(row_txt)
    return "\n\n".join(parts)


def extract_txt(file_bytes):
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1", errors="ignore")


def extract_web_url(url):
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/126.0.0.0 Safari/537.36"
        )
    }
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else url
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
        tag.decompose()
    lines = [ln.strip() for ln in soup.get_text(separator="\n").splitlines()]
    text = "\n".join(ln for ln in lines if len(ln) > 2)
    return title, text


def extract_youtube_id(url):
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


def extract_youtube_transcript(url):
    if not YT_AVAILABLE:
        raise RuntimeError("youtube-transcript-api is not installed.")
    video_id = extract_youtube_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL or 11-char video ID.")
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


def generate_tts_audio(script_text):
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


def load_sample_source():
    sample_text = (
        "Title: Grounded AI Research Notebooks\n\n"
        "Modern researchers and students use source-grounded AI notebooks "
        "to analyze PDFs, DOCX files, web articles, and YouTube lectures "
        "without losing track of citations. Unlike general chatbots, "
        "grounded notebooks restrict answers to uploaded sources and "
        "attach inline references such as [Source 1].\n\n"
        "Key workflows include rapid Q&A, study guides, executive briefings, "
        "two-host audio overviews for passive listening, and structured "
        "video storyboards for presentations."
    )
    add_source("Sample Note - Grounded AI Workflows", "TEXT", sample_text)


# ==============================================================================
# Reusable Source Uploader UI
# ==============================================================================
def render_uploader(prefix, compact=False):
    modes = [
        "📄 Upload PDF / DOCX / TXT",
        "🌐 Web URL",
        "▶️ YouTube Transcript",
        "📝 Paste Text",
    ]
    if compact:
        mode = st.selectbox("Source Type", modes, key=f"{prefix}_mode", label_visibility="collapsed")
    else:
        mode = st.radio("Source Type", modes, horizontal=True, key=f"{prefix}_mode", label_visibility="collapsed")

    if mode == "📄 Upload PDF / DOCX / TXT":
        files = st.file_uploader(
            "Upload PDF, DOCX, TXT, or MD files",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
            key=f"{prefix}_files",
        )
        if st.button("📥 Add Files to Notebook", type="primary", use_container_width=True, key=f"{prefix}_add_files"):
            if not files:
                st.warning("Select at least one file first.")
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
                        st.error(f"Could not read {uf.name}: {e}")
                if added:
                    st.toast(f"Added {added} file(s)!", icon="✅")
                    st.rerun()

    elif mode == "🌐 Web URL":
        url = st.text_input("Webpage URL", placeholder="https://example.com/article", key=f"{prefix}_url")
        if st.button("🌐 Fetch & Add Webpage", type="primary", use_container_width=True, key=f"{prefix}_add_url"):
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
        yt_url = st.text_input("YouTube URL or Video ID", placeholder="https://www.youtube.com/watch?v=...", key=f"{prefix}_yt")
        if st.button("▶️ Fetch YouTube Transcript", type="primary", use_container_width=True, key=f"{prefix}_add_yt"):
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
        p_title = st.text_input("Title", placeholder="Lecture Notes / Excerpt", key=f"{prefix}_ptitle")
        p_body = st.text_area("Content", height=130 if compact else 200, placeholder="Paste any text here...", key=f"{prefix}_pbody")
        if st.button("📝 Add Pasted Text", type="primary", use_container_width=True, key=f"{prefix}_add_paste"):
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
        st.success(f"Groq Ready ({MODEL_ID})", icon="✅")
    else:
        st.error("Missing GROQ_API_KEY in Secrets", icon="🔑")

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
    reasoning_effort = st.select_slider("Reasoning Effort", options=["low", "medium", "high"], value="medium")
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
banner_html = (
    '<div class="note-banner">'
    f"<div><h1>📓 {st.session_state.notebook_title}</h1>"
    "<p>Multi-Source Research • Grounded Chat • Studio • Video Storyboard</p>"
    "</div>"
    f'<div class="model-badge">{MODEL_ID}</div>'
    "</div>"
)
st.markdown(banner_html, unsafe_allow_html=True)

if not client_ready:
    st.warning("Add GROQ_API_KEY in Streamlit Community Cloud -> Settings -> Secrets (or local .streamlit/secrets.toml).")

# ==============================================================================
# 4 Interactive Tabs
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

    if not active_sources:
        with st.container(border=True):
            c_info, c_demo = st.columns([3, 1])
            c_info.markdown(
                "**No sources loaded yet.** Add PDFs, DOCX, TXT, Web URLs, YouTube links, "
                "or pasted notes in the **Sources** tab or sidebar — or click **Load Sample Source**."
            )
            if c_demo.button("✨ Load Sample Source", key="chat_demo", use_container_width=True):
                load_sample_source()
                st.rerun()

    with st.expander("🧭 Notebook Guide — Summary & Suggested Questions", expanded=True):
        col_g1, col_g2 = st.columns([4, 1])
        col_g1.caption(f"Active sources: **{len(active_sources)}** ({total_words:,} words)")
        if col_g2.button("✨ Generate Guide", use_container_width=True):
            if not active_sources:
                st.warning("Add at least one source first.")
            elif not client_ready:
                st.error("Add GROQ_API_KEY in Streamlit Secrets first.")
            else:
                with st.spinner("Synthesizing Notebook Guide..."):
                    ctx = build_context(active_sources)
                    prompt = (
                        "You are Note AI. Based ONLY on the sources below, return a valid JSON object with two keys:\n"
                        '1. "summary": 4-5 sentence executive summary with [Source N] citations.\n'
                        '2. "questions": array of 4 follow-up questions.\n'
                        "Return ONLY valid JSON without markdown fences.\n\n"
                        f"SOURCES:\n{ctx}"
                    )
                    raw = ""
                    try:
                        raw = groq_complete(
                            [{"role": "user", "content": prompt}],
                            temperature=0.3,
                            max_tokens=1024,
                            reasoning_effort="low",
                        )
                        cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
                        parsed = json.loads(cleaned)
                        st.session_state.guide_summary = parsed.get("summary", raw)
                        st.session_state.suggested_questions = parsed.get("questions", [])[:4]
                    except Exception as e:
                        st.session_state.guide_summary = raw or f"Error: {e}"
                        st.session_state.suggested_questions = []

        if st.session_state.guide_summary:
            st.markdown(st.session_state.guide_summary)

        if st.session_state.suggested_questions:
            st.markdown("**Suggested Questions:**")
            q_cols = st.columns(2)
            for idx, q in enumerate(st.session_state.suggested_questions):
                if q_cols[idx % 2].button(f"💡 {q}", key=f"sug_q_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = q
                    st.rerun()

    st.markdown("---")

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if st.button("📌 Save to Studio", key=f"save_msg_{idx}"):
                    now_hm = datetime.now().strftime("%H:%M")
                    now_full = datetime.now().strftime("%Y-%m-%d %H:%M")
                    st.session_state.studio_artifacts.insert(
                        0,
                        {
                            "id": str(uuid.uuid4())[:8],
                            "kind": "Saved Note",
                            "title": f"Chat Note ({now_hm})",
                            "content": msg["content"],
                            "created_at": now_full,
                            "audio_bytes": None,
                        },
                    )
                    st.toast("Saved to Studio!", icon="📌")

    user_input = st.chat_input("Ask a question about your sources...")

    if st.session_state.pending_prompt:
        user_input = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if user_input:
        if not active_sources:
            st.warning("Add at least one source first (Sidebar or Sources tab).")
        elif not client_ready:
            st.error("GROQ_API_KEY is missing from Streamlit Secrets.")
        else:
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            with st.chat_message("assistant"):
                ctx = build_context(active_sources)
                sys_prompt = (
                    "You are Note AI, a research assistant like NotebookLM.\n"
                    "1. Answer strictly using the provided SOURCES.\n"
                    "2. Cite facts inline using [Source 1], [Source 2], etc.\n"
                    "3. If missing from sources, clearly state what is missing.\n\n"
                    f"SOURCES:\n{ctx}"
                )
                history = [{"role": "system", "content": sys_prompt}]
                for m in st.session_state.messages[-8:]:
                    history.append({"role": m["role"], "content": m["content"]})

                try:
                    response_text = st.write_stream(
                        groq_stream(
                            history,
                            temperature=temperature,
                            max_tokens=4096,
                            reasoning_effort=reasoning_effort,
                        )
                    )
                    st.session_state.messages.append({"role": "assistant", "content": response_text})
                except Exception as e:
                    st.error(f"Groq API error: {e}")


# ==============================================================================
# TAB 2: STUDIO
# ==============================================================================
with tab_studio:
    active_sources = get_active_sources()
    col_left, col_right = st.columns([1.15, 1.35], gap="large")

    with col_left:
        st.subheader("🎧 Audio Overview (Deep Dive)")
        st.caption("Generate a two-host podcast script and optional MP3 audio.")

        podcast_focus = st.text_input("Custom Focus (optional)", placeholder="e.g., Focus on practical takeaways")
        podcast_length = st.selectbox("Podcast Length", ["Short (~2 min)", "Standard (~4 min)", "Deep Dive (~7 min)"], index=1)
        include_tts = st.checkbox("Generate playable MP3 audio (gTTS)", value=GTTS_AVAILABLE, disabled=not GTTS_AVAILABLE)

        if st.button("🎙️ Generate Audio Overview", type="primary", use_container_width=True):
            if not active_sources:
                st.warning("Add at least one source first.")
            elif not client_ready:
                st.error("GROQ_API_KEY is missing from Streamlit Secrets.")
            else:
                with st.spinner("Creating two-host Deep Dive podcast..."):
                    ctx = build_context(active_sources)
                    focus_text = podcast_focus or "Key insights, surprises, and practical takeaways."
                    prompt = (
                        f"Write an engaging two-host podcast script ({podcast_length}) between **Alex** and **Jordan** "
                        "discussing the sources below.\n"
                        f"Focus: {focus_text}\n"
                        "Use clear speaker labels (**Alex:**, **Jordan:**) and stay strictly grounded in the sources.\n\n"
                        f"SOURCES:\n{ctx}"
                    )
                    try:
                        script = groq_complete(
                            [{"role": "user", "content": prompt}],
                            temperature=0.6,
                            max_tokens=4096,
                            reasoning_effort=reasoning_effort,
                        )
                        audio_bytes = generate_tts_audio(script) if include_tts else None
                        now_full = datetime.now().strftime("%Y-%m-%d %H:%M")
                        st.session_state.studio_artifacts.insert(
                            0,
                            {
                                "id": str(uuid.uuid4())[:8],
                                "kind": "Audio Overview",
                                "title": f"Deep Dive Podcast - {st.session_state.notebook_title}",
                                "content": script,
                                "created_at": now_full,
                                "audio_bytes": audio_bytes,
                            },
                        )
                        st.success("Audio Overview created!")
                    except Exception as e:
                        st.error(f"Error: {e}")

        st.divider()
        st.subheader("⚡ One-Click Studio Guides")
        STUDIO_PROMPTS = {
            "📚 Study Guide": (
                "Create a Study Guide grounded in the sources: 1) Core Concepts & Glossary, "
                "2) 10 Quiz Questions, 3) Answer Key with [Source N] citations, 4) 3 Essay Prompts."
            ),
            "📄 Briefing Doc": (
                "Write an executive Briefing Document: 1) Executive Summary, 2) Key Themes & Evidence "
                "with [Source N] citations, 3) Notable Data/Quotes, 4) Actionable Takeaways."
            ),
            "❓ FAQ": (
                "Create an FAQ with 8-12 key questions and concise, cited answers grounded in the sources."
            ),
            "⏳ Timeline": (
                "Extract a chronological Timeline of events, dates, or stages from the sources "
                "as a Markdown table plus key entities."
            ),
            "🧠 Concept Map": (
                "Create a hierarchical Mind Map in nested Markdown bullets mapping the main thesis, "
                "branches, and relationships."
            ),
        }

        btn_cols = st.columns(2)
        for idx, (label, instruction) in enumerate(STUDIO_PROMPTS.items()):
            if btn_cols[idx % 2].button(label, use_container_width=True):
                if not active_sources:
                    st.warning("Add at least one source first.")
                elif not client_ready:
                    st.error("GROQ_API_KEY is missing from Streamlit Secrets.")
                else:
                    with st.spinner(f"Generating {label}..."):
                        ctx = build_context(active_sources)
                        try:
                            out = groq_complete(
                                [{"role": "user", "content": f"{instruction}\n\nSOURCES:\n{ctx}"}],
                                temperature=0.35,
                                max_tokens=4096,
                                reasoning_effort=reasoning_effort,
                            )
                            now_full = datetime.now().strftime("%Y-%m-%d %H:%M")
                            st.session_state.studio_artifacts.insert(
                                0,
                                {
                                    "id": str(uuid.uuid4())[:8],
                                    "kind": label,
                                    "title": f"{label} - {st.session_state.notebook_title}",
                                    "content": out,
                                    "created_at": now_full,
                                    "audio_bytes": None,
                                },
                            )
                            st.toast(f"{label} ready!", icon="✨")
                        except Exception as e:
                            st.error(f"Error: {e}")

    with col_right:
        art_count = len(st.session_state.studio_artifacts)
        st.subheader(f"🗂️ Studio Output ({art_count})")
        if art_count == 0:
            st.markdown(
                '<div class="card-box"><strong>Studio Output Area</strong><br>'
                "Click any generator on the left to build an Audio Overview, Study Guide, "
                "Briefing Doc, FAQ, Timeline, or Concept Map.</div>",
                unsafe_allow_html=True,
            )
        else:
            for i, art in enumerate(st.session_state.studio_artifacts):
                with st.expander(f"{art['title']} · {art['created_at']}", expanded=(i == 0)):
                    if art.get("audio_bytes"):
                        st.audio(art["audio_bytes"], format="audio/mp3")
                        st.download_button(
                            "⬇️ Download MP3",
                            data=art["audio_bytes"],
                            file_name=f"note_ai_audio_{art['id']}.mp3",
                            mime="audio/mpeg",
                            key=f"dl_mp3_{art['id']}",
                        )
                    st.markdown(art["content"])
                    c1, c2 = st.columns([2, 1])
                    safe_name = re.sub(r"[^a-z0-9_]+", "_", art["kind"].lower()).strip("_")
                    c1.download_button(
                        "⬇️ Download Markdown",
                        data=art["content"],
                        file_name=f"{safe_name}_{art['id']}.md",
                        mime="text/markdown",
                        key=f"dl_md_{art['id']}",
                        use_container_width=True,
                    )
                    if c2.button("🗑️ Delete", key=f"del_art_{art['id']}", use_container_width=True):
                        st.session_state.studio_artifacts.pop(i)
                        st.rerun()


# ==============================================================================
# TAB 3: SOURCES
# ==============================================================================
with tab_sources:
    col_add, col_lib = st.columns([1.05, 1.35], gap="large")

    with col_add:
        st.subheader("➕ Add Sources")
        render_uploader(prefix="tab", compact=False)

    with col_lib:
        src_count = len(st.session_state.sources)
        st.subheader(f"📚 Source Library ({src_count})")
        if src_count == 0:
            st.markdown(
                '<div class="card-box"><strong>No sources added yet.</strong><br>'
                "Upload PDFs, Word docs, text files, web links, YouTube transcripts, "
                "or pasted notes on the left.</div>",
                unsafe_allow_html=True,
            )
            if st.button("✨ Load Sample Source", key="src_demo"):
                load_sample_source()
                st.rerun()
        else:
            b_all, b_none = st.columns(2)
            if b_all.button("Select All", use_container_width=True):
                for s in st.session_state.sources:
                    s["active"] = True
                st.rerun()
            if b_none.button("Deselect All", use_container_width=True):
                for s in st.session_state.sources:
                    s["active"] = False
                st.rerun()

            for i, src in enumerate(st.session_state.sources):
                with st.container(border=True):
                    c1, c2, c3 = st.columns([0.1, 0.75, 0.15])
                    st.session_state.sources[i]["active"] = c1.checkbox(
                        "Active",
                        value=src["active"],
                        key=f"chk_src_{src['id']}",
                        label_visibility="collapsed",
                    )
                    meta_html = (
                        f"<span class='type-pill'>{src['type']}</span> "
                        f"**Source {i + 1}: {src['title']}**<br>"
                        "<span style='font-size:0.8rem; opacity:0.75;'>"
                        f"{src['words']:,} words · Added {src['added_at']}</span>"
                    )
                    c2.markdown(meta_html, unsafe_allow_html=True)
                    if c3.button("🗑️", key=f"del_src_{src['id']}", help="Delete source"):
                        st.session_state.sources.pop(i)
                        st.rerun()

                    with st.expander("Preview extracted text"):
                        suffix = "..." if len(src["content"]) > 4000 else ""
                        st.text(src["content"][:4000] + suffix)


# ==============================================================================
# TAB 4: VIDEO OVERVIEW SCRIPT & STORYBOARD
# ==============================================================================
with tab_video:
    active_sources = get_active_sources()
    st.subheader("🎬 Video Overview Script & Storyboard")
    st.caption("Turn your sources into a narrated script and visual storyboard.")

    vc1, vc2, vc3 = st.columns(3)
    video_style = vc1.selectbox(
        "Video Style",
        [
            "Explainer / Educational",
            "YouTube Deep-Dive Essay",
            "Executive Pitch / Briefing",
            "Documentary Mini-Feature",
            "Short-Form Reel / TikTok",
        ],
    )
    video_duration = vc2.selectbox(
        "Target Duration",
        ["60 seconds (5 scenes)", "2-3 minutes (8 scenes)", "5 minutes (12 scenes)"],
        index=1,
    )
    target_audience = vc3.text_input("Target Audience", value="Curious professionals & learners")
    video_angle = st.text_input("Creative Direction / Hook (optional)", placeholder="e.g., Open with a bold hook")

    if st.button("🎬 Generate Script & Storyboard", type="primary", use_container_width=True):
        if not active_sources:
            st.warning("Add at least one source first.")
        elif not client_ready:
            st.error("GROQ_API_KEY is missing from Streamlit Secrets.")
        else:
            with st.spinner("Writing script and storyboard scenes..."):
                ctx = build_context(active_sources)
                angle_text = video_angle or "Engaging, clear, and visually dynamic."
                prompt = (
                    "You are a senior video producer. Based strictly on the SOURCES below, "
                    "create a Video Script & Storyboard.\n"
                    f"- Style: {video_style}\n"
                    f"- Duration: {video_duration}\n"
                    f"- Audience: {target_audience}\n"
                    f"- Creative Direction: {angle_text}\n\n"
                    "Return ONLY a valid JSON object (no markdown fences) with keys: "
                    "video_title, logline, thumbnail_concept, music_mood, and scenes "
                    "(list of objects with scene_number, timestamp, title, visual_direction, "
                    "ai_image_prompt, on_screen_text, voiceover).\n\n"
                    f"SOURCES:\n{ctx}"
                )
                raw = ""
                try:
                    raw = groq_complete(
                        [{"role": "user", "content": prompt}],
                        temperature=0.5,
                        max_tokens=6000,
                        reasoning_effort=reasoning_effort,
                    )
                    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
                    st.session_state.video_storyboard = json.loads(cleaned)
                    st.success("Storyboard generated!")
                except json.JSONDecodeError:
                    st.session_state.video_storyboard = {"raw_markdown": raw}
                except Exception as e:
                    st.error(f"Error: {e}")

    sb = st.session_state.video_storyboard
    if sb:
        st.divider()
        if "raw_markdown" in sb:
            st.markdown(sb["raw_markdown"])
        else:
            v_title = sb.get("video_title", "Video Overview")
            v_log = sb.get("logline", "")
            v_thumb = sb.get("thumbnail_concept", "")
            v_music = sb.get("music_mood", "")

            summary_html = (
                '<div class="card-box">'
                f'<h3 style="margin-top:0;">🎥 {v_title}</h3>'
                f"<p><strong>Logline:</strong> {v_log}</p>"
                f"<p><strong>🖼️ Thumbnail:</strong> {v_thumb}</p>"
                f'<p style="margin-bottom:0;"><strong>🎵 Soundtrack:</strong> {v_music}</p>'
                "</div>"
            )
            st.markdown(summary_html, unsafe_allow_html=True)

            scenes = sb.get("scenes", [])
            view_mode = st.radio("View Mode", ["🎞️ Storyboard Cards", "📜 Full Teleprompter Script"], horizontal=True)

            md_lines = [
                f"# {v_title}",
                f"**Logline:** {v_log}",
                f"**Thumbnail:** {v_thumb}",
                f"**Music Mood:** {v_music}\n",
            ]
            for sc in scenes:
                md_lines.extend(
                    [
                        f"## Scene {sc.get('scene_number', '')}: {sc.get('title', '')} ({sc.get('timestamp', '')})",
                        f"- **Visual Direction:** {sc.get('visual_direction', '')}",
                        f"- **AI Visual Prompt:** `{sc.get('ai_image_prompt', '')}`",
                        f"- **On-Screen Text:** {sc.get('on_screen_text', '')}",
                        f"- **Voiceover:** {sc.get('voiceover', '')}\n",
                    ]
                )
            md_export = "\n".join(md_lines)

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "⬇️ Download Storyboard (Markdown)",
                data=md_export,
                file_name="note_ai_storyboard.md",
                mime="text/markdown",
                use_container_width=True,
            )
            dl2.download_button(
                "⬇️ Download Production Data (JSON)",
                data=json.dumps(sb, indent=2),
                file_name="note_ai_storyboard.json",
                mime="application/json",
                use_container_width=True,
            )

            if view_mode == "🎞️ Storyboard Cards":
                for sc in scenes:
                    scene_html = (
                        '<div class="scene-card">'
                        f'<div class="scene-meta">Scene {sc.get("scene_number", "")} · {sc.get("timestamp", "")} · {sc.get("title", "")}</div>'
                        f"<p><strong>🎙️ Voiceover:</strong> {sc.get('voiceover', '')}</p>"
                        f"<p><strong>🎥 Visual:</strong> {sc.get('visual_direction', '')}</p>"
                        f"<p><strong>🔤 On-Screen Text:</strong> <code>{sc.get('on_screen_text', '')}</code></p>"
                        f'<p style="margin-bottom:0;"><strong>🎨 AI Prompt:</strong> <em>{sc.get("ai_image_prompt", "")}</em></p>'
                        "</div>"
                    )
                    st.markdown(scene_html, unsafe_allow_html=True)
            else:
                parts = [
                    f"**[{sc.get('timestamp', '')} - {sc.get('title', '')}]**\n\n{sc.get('voiceover', '')}"
                    for sc in scenes
                ]
                st.markdown("\n\n".join(parts))
