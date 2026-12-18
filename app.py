from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
import json
import os
import pickle
import re
import textwrap
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder, SentenceTransformer

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ConsumerAI - Consumer Rights Advisor",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
QDRANT_PATH = BASE_DIR / "qdrant_db"

CHUNKS_PATH = DATA_DIR / "chunks.json"
BM25_PATH = DATA_DIR / "bm25_index.pkl"

COLLECTION_NAME = "consumer_rights_collection"

load_dotenv(BASE_DIR / ".env")

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RERANKER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# Verify this model ID is available on your Gemini API key/region.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


# ============================================================
# 2. HTML RENDERING HELPER
# ============================================================

def render_html(content: str) -> None:
    st.markdown(textwrap.dedent(content), unsafe_allow_html=True)


# ============================================================
# 3. PREMIUM FRONTEND DESIGN
# ============================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #f7f6fc;
    color: #252747;
    font-family: 'Inter', sans-serif;
}

[data-testid="stSidebar"] {
    display: none;
}

.block-container {
    max-width: 1450px;
    padding: 1.5rem 2rem 3rem 2rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.brand {
    font-size: 25px;
    font-weight: 800;
    color: #24264d;
    padding: 8px 0;
}

.brand span {
    color: #a58bd4;
}

.hero {
    background: linear-gradient(120deg, #171b40, #373568, #514a82);
    padding: 38px;
    border-radius: 24px;
    min-height: 310px;
    box-shadow: 0 12px 35px rgba(35,35,80,.13);
}

.hero-tag {
    color: #e8cc8e;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 18px;
}

.hero h1 {
    color: white !important;
    font-size: 37px;
    line-height: 1.3;
    font-weight: 800;
}

.hero p {
    color: #e0def2;
    font-size: 15px;
    line-height: 1.8;
}

.stat-card {
    background: white;
    padding: 19px;
    border-radius: 17px;
    border: 1px solid #ece9f5;
    margin-bottom: 12px;
    box-shadow: 0 5px 18px rgba(40,35,80,.05);
    transition: .2s ease;
}

.stat-card:hover {
    transform: translateY(-3px);
}

.stat-icon {
    font-size: 23px;
}

.stat-value {
    color: #51477f;
    font-size: 25px;
    font-weight: 800;
    margin-top: 7px;
}

.stat-label {
    color: #85839b;
    font-size: 13px;
}

.section-heading {
    color: #29294f;
    font-size: 23px;
    font-weight: 800;
    margin: 25px 0 15px 0;
}

.content-card {
    background: white;
    padding: 25px;
    border: 1px solid #ece9f5;
    border-radius: 18px;
    min-height: 235px;
    box-shadow: 0 5px 18px rgba(40,35,80,.04);
}

.content-card h3 {
    color: #34345f !important;
}

.content-card p {
    color: #77768d;
    line-height: 1.8;
}

.detail-panel {
    background: #29294f;
    color: white;
    padding: 25px;
    border-radius: 18px;
    min-height: 235px;
}

.detail-panel h3 {
    color: white !important;
}

.detail-panel p {
    color: #e0dff1;
    line-height: 2;
    font-size: 14px;
}

.feature-card {
    background: white;
    padding: 21px;
    border-radius: 17px;
    border: 1px solid #ece9f5;
    min-height: 185px;
    box-shadow: 0 5px 18px rgba(40,35,80,.04);
    transition: .2s ease;
}

.feature-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 10px 25px rgba(40,35,80,.09);
}

.feature-icon {
    font-size: 30px;
}

.feature-card h4 {
    color: #39365f;
    font-size: 16px;
}

.feature-card p {
    color: #85839b;
    font-size: 13px;
    line-height: 1.7;
}

.stButton > button {
    background: white;
    color: #39365f;
    border: 1px solid #e6e1f0;
    border-radius: 12px;
    min-height: 45px;
    font-weight: 600;
    transition: .2s;
}

.stButton > button:hover {
    background: #eeeafa;
    border-color: #a58bd4;
    color: #39365f;
}

.stTextInput input {
    border-radius: 12px;
    min-height: 48px;
    border: 1px solid #ded9ed;
}

[data-testid="stChatMessage"] {
    border-radius: 15px;
}

[data-testid="stExpander"] {
    background: white;
    border-radius: 12px;
    border: 1px solid #ece9f5;
}

[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 15px;
    border: 1px solid #ece9f5;
}

.footer {
    text-align: center;
    padding: 25px;
    margin-top: 35px;
    border-top: 1px solid #e8e4f0;
    color: #85839b;
    font-size: 13px;
}

.footer h3 {
    color: #29294f;
}

@media(max-width: 768px) {
    .hero {
        padding: 23px;
    }

    .hero h1 {
        font-size: 27px;
    }

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# 4. SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "selected_question" not in st.session_state:
    st.session_state.selected_question = None

if "active_page" not in st.session_state:
    st.session_state.active_page = "Home"


def clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.selected_question = None


# ============================================================
# 5. PROJECT DATA AND MODEL LOADING
# ============================================================

def get_text(item) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return (
            item.get("text")
            or item.get("page_content")
            or item.get("content")
            or ""
        )
    return ""


def get_source(item, payload: dict | None = None) -> str:
    if payload:
        for k in ("source", "document", "filename", "title"):
            if payload.get(k):
                return str(payload[k])
    if isinstance(item, dict):
        for k in ("source", "document", "filename", "title"):
            if item.get(k):
                return str(item[k])
    return "Unknown"


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


@st.cache_resource
def load_assets():
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        raw_chunks = json.load(f)

    if isinstance(raw_chunks, dict):
        for key in ("chunks", "documents", "data"):
            if isinstance(raw_chunks.get(key), list):
                raw_chunks = raw_chunks[key]
                break

    normalized_chunks = []
    chunk_lookup = {}

    for idx, item in enumerate(raw_chunks):
        text = get_text(item).strip()
        if not text:
            continue

        raw_id = item.get("chunk_id", idx) if isinstance(item, dict) else idx
        chunk_id = str(raw_id)
        entry = {
            "index": idx,
            "chunk_id": chunk_id,
            "text": text,
            "source": get_source(item),
        }
        normalized_chunks.append(entry)
        chunk_lookup[chunk_id] = entry

    with open(BM25_PATH, "rb") as f:
        bm25_index = pickle.load(f)

    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    reranker = CrossEncoder(RERANKER_MODEL_NAME)

    qdrant_client = QdrantClient(path=str(QDRANT_PATH))
    collections = [c.name for c in qdrant_client.get_collections().collections]

    if COLLECTION_NAME not in collections:
        raise ValueError(f"Collection not found: {COLLECTION_NAME}")

    return (
        normalized_chunks,
        chunk_lookup,
        bm25_index,
        embedding_model,
        reranker,
        qdrant_client,
    )


try:
    (
        chunks,
        chunk_lookup,
        bm25_index,
        embedding_model,
        reranker,
        qdrant_client,
    ) = load_assets()
except Exception as e:
    st.error(f"Unable to load project assets: {e}")
    st.stop()


# ============================================================
# 6. GEMINI CONNECTION
# ============================================================

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    st.error("Gemini API key not found. Please check your .env file.")
    st.stop()

gemini_client = genai.Client(api_key=api_key)


# ============================================================
# 7. HYBRID SEARCH (RRF)
# ============================================================

def hybrid_search(query: str, top_k: int = 20) -> list[dict]:
    query_embedding = embedding_model.encode(query, convert_to_numpy=True).tolist()

    dense_results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k,
        with_payload=True,
    ).points

    fused_scores: dict[str, float] = {}
    payload_sources: dict[str, str] = {}
    payload_texts: dict[str, str] = {}

    # 1) Dense retrieval via RRF
    for rank, point in enumerate(dense_results, start=1):
        payload = point.payload or {}
        chunk_id = str(payload.get("chunk_id", point.id))
        fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (60 + rank)
        payload_sources[chunk_id] = get_source({}, payload)
        if payload.get("text"):
            payload_texts[chunk_id] = str(payload["text"])

    # 2) Sparse BM25 retrieval via RRF
    tokens = tokenize(query)
    bm25_scores = np.asarray(bm25_index.get_scores(tokens))
    sparse_indices = np.argsort(bm25_scores)[::-1][:top_k]

    for rank, idx in enumerate(sparse_indices, start=1):
        idx_int = int(idx)
        if idx_int >= len(chunks) or bm25_scores[idx_int] <= 0:
            continue
        item = chunks[idx_int]
        chunk_id = item["chunk_id"]
        fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (60 + rank)

    results = []
    for chunk_id, score in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True):
        item = chunk_lookup.get(chunk_id)
        text = item["text"] if item else payload_texts.get(chunk_id, "")
        if not text:
            continue

        source = (
            payload_sources.get(chunk_id)
            or (item["source"] if item else "Unknown")
        )

        results.append(
            {
                "text": text,
                "source": source,
                "chunk_id": chunk_id,
                "score": float(score),
            }
        )
        if len(results) >= top_k:
            break

    return results


# ============================================================
# 8. CROSS-ENCODER RERANKING
# ============================================================

def rerank_results(query: str, results: list[dict], top_n: int = 5) -> list[dict]:
    if not results:
        return []

    pairs = [(query, item["text"]) for item in results]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, results), key=lambda x: x[0], reverse=True)

    final_results = []
    for score, item in ranked[:top_n]:
        updated = item.copy()
        updated["rerank_score"] = float(score)
        final_results.append(updated)

    return final_results


# ============================================================
# 9. GEMINI ANSWER GENERATION
# ============================================================

def generate_answer(query: str, results: list[dict]) -> str:
    if not results:
        return (
            "Sorry, I could not find relevant information "
            "in the available legal documents."
        )

    context = "\n\n".join(
        f"Source: {item['source']} (Chunk {item['chunk_id']})\nContent: {item['text']}"
        for item in results
    )

    prompt = f"""
SYSTEM_PROMPT = """
You are an Indian Consumer Rights and E-Commerce
Protection Advisor.

Provide accurate, understandable consumer guidance
based on relevant Indian government legal documents.

For each consumer complaint:

1. Explain the consumer's rights in simple English.

2. Identify relevant laws, sections, and rules.

3. Explain whether the consumer may request a
   refund, replacement, or compensation.

4. Provide practical steps the consumer can take.

5. Identify the appropriate official complaint portal.

6. Cite the exact legal documents and sections
   supporting your answer.

7. Distinguish legal entitlements from possible
   remedies that depend on the facts.

8. Never invent legal sections, deadlines, or rights.

9. Never cite a document unless the relevant
   provision is present in the provided context.

10. If relevant legal evidence is missing,
    clearly state that the available documents
    do not support a reliable answer.

Use this structure:

Consumer Rights
Applicable Laws
Recommended Actions
Official Complaint Resources
Legal References

Do not automatically guarantee refunds or
compensation.

Provide legal information, not a definitive
legal judgment.
"""

USER QUESTION:
{query}

Provide a clear and helpful answer.
""".strip()

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )

    return response.text or "I could not generate an answer. Please try again."


# ============================================================
# 10. HORIZONTAL NAVIGATION
# ============================================================

nav1, nav2, nav3, nav4, nav5 = st.columns([3, 1, 1, 1, 1])

with nav1:
    render_html('<div class="brand">⚖️ Consumer<span>AI</span></div>')

for col, page in zip([nav2, nav3, nav4, nav5], ["Home", "Analytics", "Resources", "About"]):
    with col:
        if st.button(page, key=f"navigation_{page}", use_container_width=True):
            st.session_state.active_page = page
            st.rerun()

st.divider()


# ============================================================
# 11. HOME DASHBOARD
# ============================================================

if st.session_state.active_page == "Home":
    hero_col, stats_col = st.columns([2.2, 1])

    with hero_col:
        render_html(
            """
            <div class="hero">
                <div class="hero-tag">✨ YOUR DIGITAL CONSUMER RIGHTS COMPANION</div>
                <h1>Your Trusted Guide for Consumer Rights & E-Commerce Safety</h1>
                <p>
                    Understand your rights, explore legal information and get practical
                    guidance for everyday consumer problems.
                </p>
            </div>
            """
        )

        with st.form("hero_search"):
            question = st.text_input(
                "Ask your consumer-rights question",
                placeholder="Example: Can I get a refund for a defective smartphone?",
            )
            submitted = st.form_submit_button(
                "🔍 Search Legal Guidance",
                use_container_width=True,
            )
            if submitted and question.strip():
                st.session_state.selected_question = question.strip()
                st.rerun()

    with stats_col:
        statistics = [
            ("📚", "40", "Legal Documents"),
            ("🧩", f"{len(chunks):,}", "Processed Chunks"),
            ("🔎", "Hybrid", "Search Engine"),
            ("🤖", "Gemini", "AI Assistant"),
        ]
        for icon, value, label in statistics:
            render_html(
                f"""
                <div class="stat-card">
                    <div class="stat-icon">{icon}</div>
                    <div class="stat-value">{value}</div>
                    <div class="stat-label">{label}</div>
                </div>
                """
            )

    # ========================================================
    # 12. PROJECT OVERVIEW AND DETAILS
    # ========================================================

    render_html('<div class="section-heading">📘 Project Overview</div>')
    overview, details = st.columns([1.8, 1])

    with overview:
        render_html(
            """
            <div class="content-card">
                <h3>Making Consumer Rights Easier to Understand</h3>
                <p>
                    Consumer Rights & E-Commerce Protection Advisor is an AI-powered
                    assistant that helps Indian consumers understand their legal rights.
                </p>
                <p>
                    The system uses Hybrid Retrieval-Augmented Generation to retrieve
                    relevant legal information and generate simple answers supported
                    by retrieved documents.
                </p>
            </div>
            """
        )

    with details:
        render_html(
            f"""
            <div class="detail-panel">
                <h3>⚙️ Project Details</h3>
                <p>
                    📚 Legal Documents: 40<br>
                    🧩 Processed Chunks: {len(chunks):,}<br>
                    🗄️ Vector Database: Qdrant<br>
                    🔎 Retrieval: Dense + BM25<br>
                    🔄 Ranking: Cross-Encoder<br>
                    🤖 AI Model: {GEMINI_MODEL}<br>
                    🖥️ Framework: Streamlit
                </p>
            </div>
            """
        )

    # ========================================================
    # 13. KEY FEATURES
    # ========================================================

    render_html('<div class="section-heading">✨ Key Features</div>')
    features = [
        ("⚖️", "Legal Guidance", "Understand consumer laws through simple explanations."),
        ("🛡️", "Consumer Protection", "Explore guidance for refunds, defective products and unfair practices."),
        ("🔍", "Smart Search", "Find relevant information using Hybrid Search."),
        ("🤖", "AI-Powered Answers", "Get clear responses grounded in retrieved legal documents."),
    ]
    feature_cols = st.columns(4)
    for col, (icon, title, description) in zip(feature_cols, features):
        with col:
            render_html(
                f"""
                <div class="feature-card">
                    <div class="feature-icon">{icon}</div>
                    <h4>{title}</h4>
                    <p>{description}</p>
                </div>
                """
            )

    # ========================================================
    # 14. EXPLORE CONSUMER QUESTIONS
    # ========================================================

    # ==========================================
# CLICKABLE CONSUMER QUESTIONS
# ==========================================

st.markdown("## 💡 Explore Consumer Questions")

if "selected_question" not in st.session_state:
    st.session_state.selected_question = None

def select_question(question):
    st.session_state.selected_question = question

questions = [
    "I bought a defective smartphone online. Can I get a refund?",
    "A website added a paid protection plan without permission. Is this legal?",
    "My online order was never delivered. What can I do?",
    "I received a different product from what I ordered. What are my rights?"
]

col1, col2 = st.columns(2)

with col1:
    st.button(
        questions[0],
        key="question_1",
        use_container_width=True,
        on_click=select_question,
        args=(questions[0],)
    )

    st.button(
        questions[2],
        key="question_3",
        use_container_width=True,
        on_click=select_question,
        args=(questions[2],)
    )

with col2:
    st.button(
        questions[1],
        key="question_2",
        use_container_width=True,
        on_click=select_question,
        args=(questions[1],)
    )

    st.button(
        questions[3],
        key="question_4",
        use_container_width=True,
        on_click=select_question,
        args=(questions[3],)
    )

    # ========================================================
    # 15. CHAT ASSISTANT
    # ========================================================

    st.divider()
    render_html('<div class="section-heading">💬 Ask Your Consumer Rights Assistant</div>')
    st.caption("Your questions are answered using retrieved legal documents.")

    # ===== NEW PROFESSIONAL CHAT DESIGN =====

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F8F9FF !important;
}

/* Chat message appearance */
[data-testid="stChatMessage"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 16px !important;
    padding: 18px !important;
    margin-bottom: 15px !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.05);
}

/* Chat text */
[data-testid="stChatMessage"] p {
    color: #1F2937 !important;
    font-size: 16px !important;
    line-height: 1.7 !important;
}

/* Legal sources */
[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DDD6FE !important;
    border-radius: 12px !important;
}

/* Legal source text */
[data-testid="stExpander"] p,
[data-testid="stExpander"] summary {
    color: #1F2937 !important;
}

/* Centered content */
.block-container {
    max-width: 1100px;
}

</style>
""", unsafe_allow_html=True)
for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            sources = message.get("sources") or []
            if message["role"] == "assistant" and sources:
                with st.expander("📚 View Retrieved Legal Sources"):
                    for i, result in enumerate(sources, start=1):
                        st.markdown(f"### 📄 Source {i}")
                        st.markdown(f"*Document:* {result['source']}")
                        st.write(result["text"][:1200])
                        st.divider()
chat_query = st.chat_input("Ask your consumer rights question here...")
queued_query = st.session_state.selected_question
st.session_state.selected_question = None

query = chat_query or queued_query

   

    # ========================================================
    # 16. PROCESS USER QUESTION
    # ========================================================

if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            final_results = []
            try:
                with st.spinner("🔍 Searching legal documents and generating your answer..."):
                    hybrid_results = hybrid_search(query, top_k=20)
                    final_results = rerank_results(query, hybrid_results, top_n=5)
                    answer = generate_answer(query, final_results)

                st.markdown(answer)

                with st.expander("📚 View Retrieved Legal Sources"):
                    if final_results:
                        for i, result in enumerate(final_results, start=1):
                            st.markdown(f"### 📄 Source {i}")
                            st.markdown(f"*Document:* {result['source']}")
                            st.write(result["text"][:1200])
                            st.divider()
                    else:
                        st.info("No relevant legal sources were retrieved.")

            except Exception as e:
                answer = "An error occurred while processing your question."
                st.error(f"{answer} ({e})")

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": final_results,
                }
            )

    # ========================================================
    # 17. CLEAR CONVERSATION
    # ========================================================

if st.button("🗑️ Clear Conversation"):
        clear_chat()
        st.rerun()


# ============================================================
# 18. ANALYTICS PAGE
# ============================================================

elif st.session_state.active_page == "Analytics":
    st.title("📊 Project Analytics")
    st.write("Overview of the Consumer Rights Hybrid RAG system.")

    a, b, c = st.columns(3)
    a.metric("Legal Documents", "40")
    b.metric("Processed Chunks", f"{len(chunks):,}")
    c.metric("Retrieval Method", "Hybrid RAG")

    st.subheader("Retrieval Architecture")
    st.info(
        "User Query → Qdrant Dense Search + BM25 → "
        "Reciprocal Rank Fusion → Cross-Encoder → Gemini"
    )


# ============================================================
# 19. RESOURCES PAGE
# ============================================================

elif st.session_state.active_page == "Resources":
    st.title("📚 Consumer Rights Resources")
    st.write("Explore consumer-related topics supported by the assistant.")

    topics = [
        "Defective products and refunds",
        "Unauthorized additional charges",
        "E-commerce delivery problems",
        "Misleading advertisements",
        "Product replacement and consumer complaints",
    ]
    for topic in topics:
        st.markdown(f"⚖️ {topic}")


# ============================================================
# 20. ABOUT PAGE
# ============================================================

elif st.session_state.active_page == "About":
    st.title("ℹ️ About This Project")
    st.markdown(
        """
### Consumer Rights & E-Commerce Protection Advisor

An AI-powered legal information assistant designed to simplify access to Indian
consumer-protection information.

*Technology Stack*
- Python
- Streamlit
- Qdrant
- BM25
- Reciprocal Rank Fusion
- Cross-Encoder
- Gemini

*Project Goal*
Making consumer rights easier to understand through natural-language questions
and document-grounded AI answers.
"""
    )


# ============================================================
# 21. FOOTER
# ============================================================

render_html(
    """
<div class="footer">
    <h3>⚖️ Consumer Rights & E-Commerce Protection Advisor</h3>
    <p>Python | Streamlit | Qdrant | Hybrid RAG | Gemini</p>
    <p>Making Consumer Rights Easier to Understand.</p>
    <p>© 2026 Consumer Rights AI Project</p>
</div>
"""
)
