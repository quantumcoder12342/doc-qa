
import streamlit as st
from types import SimpleNamespace
from rag import extract_pages, chunk_pages, build_index, retrieve, answer

st.set_page_config(page_title="Document Q&A", page_icon="📄")
st.title("📄 Document Q&A with Citations")


def default_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return ""


with st.sidebar:
    key = st.text_input("Gemini API key", type="password", value=default_key())
    chunk_tokens = st.select_slider("Chunk size (tokens)", [300, 500, 800], value=500)
    top_k = st.slider("Top-k", 1, 8, 4)
    threshold = st.slider("Refusal threshold", 0.0, 0.8, 0.15, 0.05)

files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

if files:
    sig = (tuple(f.name for f in files), chunk_tokens)
    if st.session_state.get("sig") != sig:
        with st.spinner("Indexing..."):
            pages = [p for f in files for p in extract_pages(f.name, f.getvalue())]
            chunks = chunk_pages(pages, chunk_tokens, overlap_tokens=int(chunk_tokens * 0.15))
            st.session_state.update(sig=sig, chunks=chunks, index=build_index(chunks), history=[])
    st.caption(f"{len(st.session_state.chunks)} chunks indexed")

for m in st.session_state.get("history", []):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if q := st.chat_input("Ask about your documents"):
    if not files or not key:
        st.warning("Upload a PDF and add your Gemini API key first.")
        st.stop()
    st.session_state.history.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    hits = retrieve(st.session_state.index, st.session_state.chunks, q, top_k)
    res = answer(SimpleNamespace(api_key=key), q, hits, threshold)
    with st.chat_message("assistant"):
        st.markdown(res["text"])
        st.caption(f"{res['latency']:.1f}s")
        with st.expander("Retrieved chunks"):
            for h in res["hits"]:
                st.markdown(f"**{h['file']} p.{h['page']}** (score {h['score']:.2f})")
                st.write(h["text"][:600] + "...")
    st.session_state.history.append({"role": "assistant", "content": res["text"]})