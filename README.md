# 🛠️ IT Helpdesk RAG — Kurumsal Arıza Hafızası ve Semantik Çözüm Motoru

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://it-appdesk-rag.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-orange)
![Gemini API](https://img.shields.io/badge/LLM-Gemini%203.5%20Flash%20Lite-8E75B2)
![SentenceTransformers](https://img.shields.io/badge/Embeddings-Multilingual%20MiniLM-green)

**IT Helpdesk RAG**, kurumsal teknik destek ekiplerinin geçmişte çözülmüş **18.534 arıza kaydı (ticket)** üzerinde doğal dilde semantik arama yapmasını ve yeni gelen sorunlara saniyeler içinde adım adım çözüm üretmesini sağlayan çok dilli bir **Retrieval-Augmented Generation (RAG)** sistemidir.

🔗 **Canlı Demo:** [it-appdesk-rag.streamlit.app](https://it-appdesk-rag.streamlit.app/)

---

## 🎯 Projenin Amacı ve Çözdüğü Problem

Kurumsal IT Helpdesk operasyonlarında teknisyenler aynı veya benzer altyapı, ağ, erişim ve yazılım hatalarıyla tekrar tekrar karşılaşır. Ancak geçmiş kayıtların farklı dillerde (İngilizce, Almanca vb.) tutulması ve anahtar kelime bazlı klasik aramaların bağlamı yakalayamaması çözüm süresini (MTTR) uzatır.

Bu proje:
* **Diller Arası Semantik Eşleşme:** Türkçe yazılan bir arıza açıklamasını, veri tabanındaki İngilizce veya Almanca geçmiş kayıtlarla vektör uzayında eşleştirir.
* **Anlık Türkçe Sentez ve Çeviri:** Eşleşen en alakalı 3 kaydı analiz ederek teknisyene Türkçe, adım adım uygulanabilir çözüm yönergesi sunar ve referans kayıtların Türkçe özetlerini kartlar halinde gösterir.
* **Halüsinasyon Koruması (L2 Yönlendirme):** Bilgi bankasında yeterli bağlam bulunmayan donanımsal veya kapsam dışı arızalarda tahmin yürütmek yerine temel L1 kontrollerini hatırlatıp kaydı L2 Sistem/Ağ ekibine yönlendirir.

---

## 🏗️ Sistem Mimarisi ve Veri Akışı

```text
[Kullanıcı Sorgusu (TR)] + [Departman Filtresi]
          │
          ▼
[SentenceTransformers: paraphrase-multilingual-MiniLM-L12-v2]
          │  (384-boyutlu çok dilli vektör gömme)
          ▼
[ChromaDB Persistent Vector Store (18.534 İndekslenmiş Kayıt)]
          │  (Kosinüs benzerliği + Metadata filtreleme -> Top-3 Kayıt)
          ▼
[Google Gemini 3.5 Flash Lite (Structured JSON Output)]
          │
          ├─► Adım Adım Türkçe Çözüm Önerisi
          └─► Referans Kayıtların Türkçe Başlık ve Özet Çevirisi
