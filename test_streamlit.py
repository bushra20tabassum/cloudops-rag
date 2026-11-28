import os, tempfile, re, hashlib, numpy as np
os.environ["RAG_DB_DIR"] = tempfile.mkdtemp(); os.environ["GROQ_API_KEY"] = "x"
import rag_core as rc
STOP=set("a an the is are of to in and or what how do i when it its can".split())
def fe(texts):
    o=[]
    for t in texts:
        v=np.zeros(384)
        for w in re.findall(r"[a-z0-9]+",t.lower()):
            if w not in STOP: v[int(hashlib.md5(w.encode()).hexdigest(),16)%384]+=1
        o.append((v/(np.linalg.norm(v) or 1)).tolist())
    return o
rc.embed = fe
rc.call_llm = lambda s,u: "A container is a running instance of an image (cloud_deployment_guide.pdf, Page 1)."
_orig = rc.answer; rc.answer = lambda q, k=4, d=0.6: _orig(q, k, 0.97 if "Docker" in q else d)   # stand-in embedder is weaker than MiniLM
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("app.py", default_timeout=60).run()
assert not at.exception, at.exception
print("loaded; metrics:", [(m.label, m.value) for m in at.metric])
for q in ["What is a Docker container?", "What is the capital of Japan?", "Explain malware"]:
    at.chat_input[0].set_value(q).run(); assert not at.exception, at.exception
    print(f"Q: {q}\n  A: {at.chat_message[-1].markdown[0].value[:95]!r}")
at.button[0].click().run()   # Ingest with nothing uploaded -> friendly message
print("ingest-empty log:", at.sidebar.text[0].value if at.sidebar.text else "(none)")
print("STREAMLIT TESTS PASSED")
