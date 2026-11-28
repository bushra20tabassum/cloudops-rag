"""CloudOps RAG Knowledge Assistant — Streamlit UI (free on Streamlit Community Cloud)."""
import html, os
import streamlit as st
import rag_core as rc

st.set_page_config(page_title="CloudOps RAG Knowledge Assistant", page_icon="📚", layout="wide")

# API key: Streamlit Secrets (cloud) or environment variable (local). Never hard-coded.
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

st.markdown("""
<style>
.block-container{max-width:1280px;padding-top:1.4rem}
#hero{border-radius:20px;padding:24px 30px;margin-bottom:14px;color:#fff;
  background:linear-gradient(120deg,#312e81 0%,#4f46e5 55%,#7c3aed 100%)}
#hero h1{color:#fff;font-size:28px;margin:6px 0;padding:0}
#hero p{color:#e0e7ff;margin:0;font-size:14.5px}
.tag{display:inline-block;border:1px solid #ffffff66;border-radius:99px;padding:3px 11px;margin-right:6px;font-size:11.5px;letter-spacing:.04em;color:#fff}
.srcbox{font-size:13px;line-height:1.5;white-space:pre-wrap;opacity:.9}
</style>
<div id="hero"><span class="tag">RAG</span><span class="tag">CHROMADB</span><span class="tag">GROQ</span>
<h1>📚 CloudOps Knowledge Assistant</h1>
<p>Ask questions about your own documents. Answers come only from retrieved passages and always cite the source file.</p></div>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Indexing sample documents (first start downloads the embedding model)…")
def bootstrap():
    return rc.ingest_many([str(p) for p in sorted(rc.SAMPLES.glob("*")) if p.suffix.lower() in rc.SUPPORTED])
bootstrap()

ss = st.session_state
ss.setdefault("history", []); ss.setdefault("panel", ([], "")); ss.setdefault("log", "")

# ───────────── Sidebar: knowledge base ─────────────
with st.sidebar:
    st.header("📚 Knowledge base")
    files = st.file_uploader("Upload PDF, DOCX, TXT/MD or CSV", accept_multiple_files=True,
                             type=["pdf", "docx", "txt", "md", "csv"])
    c1, c2 = st.columns(2)
    if c1.button("⬆ Ingest", type="primary", width="stretch"):
        paths = []
        for f in files or []:
            dest = rc.UPLOADS / f.name; dest.write_bytes(f.getvalue()); paths.append(str(dest))
        ss.log = rc.ingest_many(paths)
    if c2.button("Load samples", width="stretch"):
        ss.log = rc.ingest_many([str(p) for p in sorted(rc.SAMPLES.glob("*"))])
    if ss.log: st.text(ss.log)
    table = rc.kb_table()
    st.dataframe(table, width="stretch", hide_index=True)
    if len(table):
        rm = st.selectbox("Remove a document", [""] + list(table["File"]))
        if st.button("🗑 Remove", width="stretch") and rm:
            ss.log = rc.remove_file(rm); st.rerun()
    st.divider(); st.subheader("⚙️ Settings")
    top_k = st.slider("Top-k chunks", 1, 8, rc.DEFAULT_TOP_K)
    max_dist = st.slider("Max cosine distance (lower = stricter)", 0.2, 0.9, rc.DEFAULT_MAX_DIST, 0.05)
    if st.button("🧹 Clear chat", width="stretch"):
        ss.history, ss.panel = [], ([], ""); st.rerun()

# ───────────── Stats ─────────────
m = st.columns(4)
m[0].metric("Documents", len(table)); m[1].metric("Chunks", int(table["Chunks"].sum()) if len(table) else 0)
m[2].metric("Groq model", rc.GROQ_MODEL.split("-versatile")[0]); m[3].metric("LLM status", "Ready" if rc.llm_ready() else "No API key")

# ───────────── Chat handling ─────────────
EXAMPLES = ["What is the difference between a Docker image and a container?",
            "How do I resolve a Git merge conflict?",
            "What should I check when a Kubernetes Pod is not ready?",
            "What is the capital of Japan?"]
def pick(q): ss["q_override"] = q
typed = st.chat_input("Ask a question about the knowledge base…")
question = typed or ss.pop("q_override", None)
if question:
    with st.spinner("Searching your documents…"):
        text, chunks, status = rc.answer(question, top_k, max_dist)
    ss.history += [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
    ss.panel = (chunks, status)

left, right = st.columns([6, 5], gap="large")
with left:
    st.subheader("💬 Chat")
    if not ss.history:
        st.caption("Try an example (the last one is out of scope on purpose):")
        for q in EXAMPLES: st.button(q, on_click=pick, args=(q,), key="ex_" + q, width="stretch")
    for msg in ss.history:
        with st.chat_message(msg["role"]): st.markdown(msg["content"])
with right:
    st.subheader("🔎 Retrieved chunks")
    chunks, status = ss.panel
    if not chunks:
        st.info(status or "Retrieved chunks for your latest question will appear here.")
    for i, c in enumerate(chunks, 1):
        sim = max(0.0, 1 - c["distance"])
        with st.container(border=True):
            st.markdown(f"**#{i} · {c['source']}** — {c['location']}")
            st.progress(min(sim, 1.0), text=f"similarity {sim*100:.0f}%")
            st.markdown(f'<div class="srcbox">{html.escape(c["text"])}</div>', unsafe_allow_html=True)
