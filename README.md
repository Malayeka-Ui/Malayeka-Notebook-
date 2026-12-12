# Malayeka-Notebook-
# 📓 Note AI

**Note AI** is an open-source, NotebookLM-inspired research workspace built with **Streamlit** and powered by **Groq** (`openai/gpt-oss-20b`). Upload multiple documents, web pages, YouTube transcripts, or raw notes, then chat with inline citations, generate podcasts and study guides, and produce full video scripts with scene-by-scene storyboards.

## Features

- **Multi-Source Ingestion**: PDF, DOCX, TXT/Markdown, Web URLs, YouTube transcripts, and pasted text—with per-source active/inactive toggles.
- **💬 Chat & Guide**: Grounded Q&A with `[Source N]` citations, streaming responses, auto-generated executive summary, and clickable suggested questions.
- **🎙️ Studio**: Two-host Deep Dive Audio Overview script (with optional MP3 synthesis via `gTTS`) plus one-click **Study Guide**, **Briefing Doc**, **FAQ**, **Timeline**, and **Concept Map** generators.
- **📚 Sources**: Manage your knowledge base, toggle which sources are included in context, and inspect extracted text.
- **🎬 Video Overview Script & Storyboard**: Generates a complete narrated video script, thumbnail concept, soundtrack mood, and scene-by-scene storyboard cards (with AI image/video prompts, on-screen text, and teleprompter view), exportable to Markdown or JSON.

## Project Structure

```text
note-ai/
├── app.py
├── requirements.txt
└── README.md
