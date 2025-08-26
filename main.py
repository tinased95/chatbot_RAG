from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import faiss
import streamlit as st
from dotenv import load_dotenv

from llama_index.core import (
    Settings,
    VectorStoreIndex,
    StorageContext,
    load_index_from_storage,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.readers.json import JSONReader
from llama_index.core.text_splitter import SentenceSplitter

from llama_index.llms.huggingface_api import HuggingFaceInferenceAPI
from llama_index.core.query_engine import (
    CitationQueryEngine,
    RouterQueryEngine,
)
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import QueryEngineTool
from llama_index.core.base.base_query_engine import BaseQueryEngine
from llama_index.core.schema import QueryBundle
from llama_index.core.base.response.schema import Response

# Constants & config
EMBED_MODEL_NAME = "BAAI/bge-large-en-v1.5"
HF_MODEL_NAME = "moonshotai/Kimi-K2-Instruct"  # Huggingface inference model

EMBED_DIMENSION = 1024
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

DATA_NEWS = "news-dataset.json"
DATA_GUIDES = "guidelines.json"
PERSIST_DIR = "storage"

load_dotenv()

st.set_page_config(page_title="CBC Editorial Assistant Chatbot (Router RAG)", layout="wide")

def _as_str(q: Any) -> str: # to handle pydantic validation
    if isinstance(q, str):
        return q
    if isinstance(q, QueryBundle):
        return q.query_str
    return getattr(q, "query_str", str(q))


# Embeddings & LLM
@st.cache_resource(show_spinner=False)
def get_embed_model():
    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
    Settings.embed_model = embed_model
    return embed_model


@st.cache_resource(show_spinner=True)
def get_llm():
    return HuggingFaceInferenceAPI(model_name=HF_MODEL_NAME, token=os.getenv("HF_TOKEN"), provider="auto")

# @st.cache_resource(show_spinner=True)
# def get_llm():
#     from llama_index.llms.openrouter import OpenRouter

#     llm = OpenRouter(
#         api_key=os.getenv("OR_TOKEN"),
#         max_tokens=256,
#         context_window=4096,
#         model="google/gemini-2.5-flash-lite",
#     )
#     return llm



# FAISS index build / load
@st.cache_resource(show_spinner=True)
def build_or_load_index(force_rebuild: bool = False):
    if not force_rebuild and Path(PERSIST_DIR).is_dir():
        storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
        return load_index_from_storage(storage_context)

    reader_json = JSONReader(is_jsonl=False)

    docs = reader_json.load_data(DATA_NEWS) + reader_json.load_data(DATA_GUIDES)

    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    faiss_index = faiss.IndexHNSWFlat(EMBED_DIMENSION, 32, faiss.METRIC_INNER_PRODUCT)
    faiss_index.hnsw.efSearch = 200
    vector_store = FaissVectorStore(faiss_index=faiss_index)

    index = VectorStoreIndex.from_documents(docs, vector_store=vector_store, text_splitter=splitter)
    index.storage_context.persist(persist_dir=PERSIST_DIR)
    return index



# HeadlineEngine
class HeadlineEngine(BaseQueryEngine):
    """Return an SEO‑optimised headline for a CBC article id."""

    PROMPT = (
        "You are an editorial assistant. Craft a concise, catchy, SEO‑optimised "
        "headline (≤ 65 characters) for the following CBC article.\n\nARTICLE:\n{article}\n\nHEADLINE:"
    )

    def __init__(self, index: VectorStoreIndex, llm, callback_manager=None):
        # important: initialise BaseQueryEngine so .callback_manager exists
        super().__init__(callback_manager=callback_manager)

        self._llm = llm
        self._index = index

    def _get_prompt_modules(self):
        return {}

    def _query(self, q_in):
        q = _as_str(q_in)
        m = re.search(r"(\d+\.\d+|\d+)", q)
        if not m:
            return Response(response="⚠️ Please specify an article id, e.g. 1.5571840")
        art_id = m.group(1)
        
        # Search for exact article ID and extract just that article
        article_content = None
        for doc_id, doc in self._index.docstore.docs.items():
            content = doc.get_content()
            if f'"content_id": "{art_id}"' in content:
                # Extract just the specific article from the content
                article_content = self._extract_article_by_id(content, art_id)
                break
        
        if not article_content:
            return Response(response=f"No article found with id {art_id}")
        
        prompt = self.PROMPT.format(article=article_content)
        return Response(response=self._llm.complete(prompt).text)
    
    def _extract_article_by_id(self, content, art_id):
        """Extract just the specific article from document content that may contain multiple articles."""
        import json
        
        try:
            # Try to parse as JSON array
            articles = json.loads(content)
            if isinstance(articles, list):
                for article in articles:
                    if isinstance(article, dict) and article.get("content_id") == art_id:
                        return json.dumps(article, indent=2)
            elif isinstance(articles, dict) and articles.get("content_id") == art_id:
                return json.dumps(articles, indent=2)
        except json.JSONDecodeError:
            pass
        
        # Fallback: try to extract using text parsing
        lines = content.split('\n')
        article_lines = []
        in_target_article = False
        brace_count = 0
        
        for line in lines:
            if f'"content_id": "{art_id}"' in line:
                in_target_article = True
                brace_count = 0
            
            if in_target_article:
                article_lines.append(line)
                brace_count += line.count('{') - line.count('}')
                
                # If we've closed all braces, we've reached the end of this article
                if brace_count <= 0 and len(article_lines) > 1:
                    break
        
        return '\n'.join(article_lines) if article_lines else content
        
    async def _aquery(self, query_str: str):
        return self._query(query_str)


# SummariserEngine (tweet‑length summaries)
class SummariserEngine(BaseQueryEngine):
    """Generate a tweet‑length summary for an article id or raw text."""

    PROMPT = (
        "Summarise the following CBC article into a single tweet‑length post (≤ 280 characters). "
        "Use plain language and add a relevant hashtag if space allows.\n\nARTICLE:\n{article}\n\nTWEET:"
    )

    def __init__(self, index: VectorStoreIndex, llm, callback_manager=None):
        super().__init__(callback_manager=callback_manager)

        self._llm = llm
        self._index = index

    # helper
    def _article_text(self, q_in):
        q = _as_str(q_in)
        m = re.search(r"(\d+\.\d+|\d+)", q)
        if m:
            art_id = m.group(1)
            # Search for exact article ID in all documents
            for doc_id, doc in self._index.docstore.docs.items():
                content = doc.get_content()
                if f'"content_id": "{art_id}"' in content:
                    return self._extract_article_by_id(content, art_id)
        return q
    
    def _extract_article_by_id(self, content, art_id):
        """Extract just the specific article from document content that may contain multiple articles."""
        import json
        
        try:
            # Try to parse as JSON array
            articles = json.loads(content)
            if isinstance(articles, list):
                for article in articles:
                    if isinstance(article, dict) and article.get("content_id") == art_id:
                        return json.dumps(article, indent=2)
            elif isinstance(articles, dict) and articles.get("content_id") == art_id:
                return json.dumps(articles, indent=2)
        except json.JSONDecodeError:
            pass
        
        # Fallback: try to extract using text parsing
        lines = content.split('\n')
        article_lines = []
        in_target_article = False
        brace_count = 0
        
        for line in lines:
            if f'"content_id": "{art_id}"' in line:
                in_target_article = True
                brace_count = 0
            
            if in_target_article:
                article_lines.append(line)
                brace_count += line.count('{') - line.count('}')
                
                # If we've closed all braces, we've reached the end of this article
                if brace_count <= 0 and len(article_lines) > 1:
                    break
        
        return '\n'.join(article_lines) if article_lines else content

    def _get_prompt_modules(self):
        return {}

    def _query(self, query_str: str):
        article = self._article_text(query_str)
        prompt = self.PROMPT.format(article=article)
        return Response(response=self._llm.complete(prompt).text)
    async def _aquery(self, query_str: str):
        return self._query(query_str)


# Build specialised engines + router
@st.cache_resource(show_spinner=True)
def build_router(_index: VectorStoreIndex, _llm, top_k: int = 2):
    """Underscore params = Streamlit skips hashing (avoids UnhashableParamError)."""
    index, llm = _index, _llm

    retriever = index.as_retriever(similarity_top_k=top_k, fetch_k=top_k * 5)
    citation_engine = CitationQueryEngine.from_args(
        index,
        retriever=retriever,
        similarity_top_k=top_k,
        response_mode="refine",
        llm=llm,
    )
    headline_engine = HeadlineEngine(index=index, llm=llm)
    summariser_engine = SummariserEngine(index=index, llm=llm)

    tools = [
        QueryEngineTool.from_defaults(
            query_engine=citation_engine,
            description="Answer CBC editorial policy or news questions and cite sources.",
        ),
        QueryEngineTool.from_defaults(
            query_engine=headline_engine,
            description="Generate an SEO‑optimised headline for a specified article id.",
        ),
        QueryEngineTool.from_defaults(
            query_engine=summariser_engine,
            description="Summarise an article (id or text) into a tweet‑length snippet.",
        ),
    ]

    selector = LLMSingleSelector.from_defaults(llm=llm)
    return RouterQueryEngine(selector=selector, query_engine_tools=tools, llm=llm)

def show_sources(response):
    if getattr(response, "source_nodes", None):
        st.subheader("Sources")
        for i, src in enumerate(response.source_nodes, 1):
            score = getattr(src, "score", None)
            label = f"Source {i} — score {score:.4f}" if score else f"Source {i}"
            with st.expander(label):
                st.markdown(src.node.get_content())

def main():
    st.title("CBC Editorial Assistant Chatbot")
    st.caption("Ask about CBC policies, create SEO headlines, or get tweet‑length summaries — all in one bot.")

    st.sidebar.header("Settings")
    force_rebuild = st.sidebar.checkbox("Rebuild FAISS index", value=False)
    top_k = st.sidebar.slider("Retriever top‑k", 1, 10, 5, 1)

    with st.spinner("Loading models & index…"):
        get_embed_model()
        index = build_or_load_index(force_rebuild)
        llm = get_llm()
        router = build_router(index, llm, top_k=top_k)

    query = st.text_input("**Ask a question**")
    if st.button("🔍 Run", use_container_width=True) and query:
        with st.spinner("Thinking…"):
            response = router.query(query)

        st.subheader("Answer")
        st.markdown(getattr(response, "response", response))
        show_sources(response)


if __name__ == "__main__":
    main()
