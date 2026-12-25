import os
import json
import tarfile
import chromadb
import streamlit as st
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types

st.set_page_config(page_title="IT Helpdesk RAG", page_icon="🛠️", layout="wide")

if not os.path.exists("./chroma_db") and os.path.exists("chroma_db.tar.gz"):
    with tarfile.open("chroma_db.tar.gz", "r:gz") as tar:
        tar.extractall(path=".")

@st.cache_resource
def load_rag_resources():
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    client = chromadb.PersistentClient(path="./chroma_db")
    col = client.get_collection(name="it_helpdesk_tickets")
    return model, col

embed_model, collection = load_rag_resources()
api_key = os.environ.get("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", "")
gemini_client = genai.Client(api_key=api_key)

st.title("🛠️ IT Helpdesk RAG Hafızası")
st.caption("18.534 Geçmiş Arıza Kaydı Üzerinden Semantik Çözüm Motoru")

col1, col2 = st.columns([3, 1])
with col1:
    question = st.text_area(
        "Arıza veya Teknik Sorun Açıklaması",
        placeholder="Örn: Veri analizi paneli geceleri kendi kendine çöküyor ve sunucuyu yeniden başlatmak sorunu çözmüyor..."
    )
with col2:
    category = st.selectbox(
        "Departman Filtresi",
        ["Tüm Kategoriler", "Technical Support", "IT Support", "Service Outages and Maintenance", "Product Support", "Customer Service"]
    )

if st.button("Çözüm Ara", type="primary") and question.strip():
    with st.spinner("Vektör veritabanı taranıyor ve kayıtlar Türkçeye çevriliyor..."):
        q_emb = embed_model.encode([question]).tolist()
        where_filter = {"category": category} if category != "Tüm Kategoriler" else None
        results = collection.query(query_embeddings=q_emb, n_results=3, where=where_filter)

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        numbered_docs = "\n\n".join(
            [f"[Kayıt {i+1}] Konu: {m.get('subject', '')}\nİçerik: {d[:500]}" for i, (d, m) in enumerate(zip(docs, metas))]
        )

        system_prompt = (
            "Sen kurumsal bir IT Helpdesk asistanısın. Sana verilen İngilizce/Almanca geçmiş arıza kayıtlarını analiz et ve "
            "yalnızca geçerli bir JSON döndür. JSON şeması şu şekilde olmalı:\n"
            '{"solution": "Kullanıcının sorununa geçmiş kayıtlara dayanarak Türkçe, net ve adım adım çözüm önerisi (kayıtlar sorunla tamamen alakasızsa bunu belirtip temel L1 kontrol adımlarını yaz ve L2 ekibine yönlendir)", '
            '"translated_cards": [{"title": "Kayıt 1 Türkçe başlık", "summary": "Kayıt 1 Türkçe kısa özeti"}, {"title": "Kayıt 2 Türkçe başlık", "summary": "Kayıt 2 Türkçe kısa özeti"}, {"title": "Kayıt 3 Türkçe başlık", "summary": "Kayıt 3 Türkçe kısa özeti"}]}'
        )

        response = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=f"Geçmiş Kayıtlar:\n{numbered_docs}\n\nKullanıcı Sorunu: {question}",
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.2,
                response_mime_type="application/json"
            )
        )

        parsed = json.loads(response.text)
        cards = parsed.get("translated_cards", [])

        st.subheader("Önerilen Çözüm Adımları")
        st.markdown(parsed.get("solution", ""))

        st.subheader("Referans Alınan Geçmiş Kayıtlar (Türkçe Özet)")
        cols = st.columns(3)
        for idx, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
            score = round(max(0, 1 - dist) * 100, 1)
            tr_title = cards[idx]["title"] if idx < len(cards) else meta.get("subject", "Destek Kaydı")
            tr_summary = cards[idx]["summary"] if idx < len(cards) else doc[:240]
            with cols[idx]:
                st.info(f"**{meta.get('category', 'Genel')}** | **%{score} Eşleşme**\n\n**{tr_title}**\n\n{tr_summary}")
