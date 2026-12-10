# DocuRAG

![tests](https://github.com/dila0704/DocuRAG/actions/workflows/tests.yml/badge.svg)
![coverage](https://img.shields.io/badge/coverage-90%25-2E7D5B) ![tests](https://img.shields.io/badge/tests-252%20passing-2E7D5B) ![ruff](https://img.shields.io/badge/lint-ruff-2E7D5B) ![mypy](https://img.shields.io/badge/types-mypy-2E7D5B)

**Taranmış belgeleri okuyup anlayan, günlük konuşma diliyle sorulan sorulara kaynak göstererek cevap veren bir RAG (Retrieval-Augmented Generation) sistemi.**

Bir şirkette çalışanlar sürekli kağıt form dolduruyor: izin dilekçesi, fatura, sözleşme, donanım talebi... Bunlar taranıp görüntü olarak arşivleniyor ama biri "geçen ay kim laptop istedi?" diye sorduğunda yüzlerce görseli tek tek açmaktan başka çare kalmıyor.

DocuRAG bunu çözüyor. Her belgeyi önce "okuyor" (multimodal OCR), otomatik kategoriye ayırıp içinden tarih/tutar/taraflar gibi somut bilgileri çıkarıyor, sonra bunu öyle bir şekilde saklıyor ki kullanıcı sorudaki kelimeler belgede birebir geçmese bile en alakalı belgeyi buluyor ve **kaynağını göstererek** doğrulanmış bir cevap üretiyor. Sistem hem bulutta (Anthropic/OpenAI) hem bilgisayarda yerel çalışan modeller arasında tek bir ayardan geçiş yapabiliyor.

## Ekran Görüntüleri

| | |
|---|---|
| ![Kesin Sonuç](docs/screenshots/arama-kesin-sonuc.png) **Kod ile doğrulanmış kesin cevap** — "en yüksek tutarlı fatura kimden geldi" gibi karşılaştırma soruları LLM'e tahmin ettirilmiyor; tüm belgeler taranıp gerçek cevap hesaplanıyor. | ![Kaynak gösterimi](docs/screenshots/arama-nasil-bulundu.png) **Şeffaf arama** — her sonucun hangi belgeden geldiği ve hangi skorla bulunduğu açıkça gösteriliyor. |
| ![Belge yükleme](docs/screenshots/belge-yukleme-canli-ilerleme.png) **Canlı işleme akışı** — OCR → sınıflandırma → alan çıkarımı → indeksleme adımları gerçek zamanlı izlenebiliyor. | ![İnceleme kuyruğu](docs/screenshots/belge-yukleme-inceleme-kuyrugu.png) **İnsan-döngüde inceleme** — güveni düşük belgeler otomatik olarak onaya düşüyor. |
| ![Dashboard](docs/screenshots/dashboard.png) **Gerçek verilerle dolu Dashboard** — belge/kategori dağılımı, model maliyeti ve gecikmesi. | ![Model karşılaştırma](docs/screenshots/model-karsilastirma.png) **Cloud vs Local karşılaştırma** — aynı belge iki modelle sınıflandırılıp fark canlı gösteriliyor. |

## Mimari

```mermaid
flowchart LR
    subgraph Ingest["Belge İşleme"]
        A[Belge Görseli] --> B["OCR<br/>(multimodal LLM)"]
        B --> C["Chunking"]
        C --> D["Sınıflandırma"]
        C --> E["Alan Çıkarımı"]
        D --> F["Embedding"]
        E --> F
        F --> G[("FAISS + BM25<br/>+ metadata")]
    end

    subgraph Retrieval["Arama"]
        Q[Kullanıcı Sorgusu] --> QR{"Sorgu genişletme?"}
        QR --> H["Hibrit Arama<br/>(dense + BM25, RRF)"]
        G --> H
        H --> RR{"Yeniden sırala?"}
        RR --> CE["Cross-Encoder"]
        RR --> ANS
        CE --> ANS["Kaynak Gösterimli Cevap"]
    end

    subgraph Clients["İstemciler"]
        ST["Streamlit Arayüzü"]
        API["FastAPI Servisi"]
    end

    ST --> Ingest
    ST --> Retrieval
    API --> Ingest
    API --> Retrieval

    LLM["LLM Factory<br/>(Anthropic/OpenAI/Local)"] -.-> B
    LLM -.-> D
    LLM -.-> E
    LLM -.-> ANS
```

Streamlit arayüzü ve FastAPI servisi birbirinden bağımsız çalışır; ikisi de aynı Python katmanını (`src/`) sarar. Hangi dil modelinin (cloud/local) kullanılacağı tek bir ayar dosyasından belirlenir, geri kalan koda dokunulmaz.

## Öne Çıkan Özellikler

**Belge anlama**
- Multimodal OCR ile taranmış görsellerden yapılandırılmış metin çıkarımı.
- Otomatik çoklu-kategori sınıflandırma (fatura/sözleşme/dilekçe/talep formu); güven skoru düşük çıkan belgeler otomatik olarak insan incelemesine düşer. Eşik değeri, gerçek API sonuçlarıyla ölçülüp kalibre edildi.
- Tarih, tutar, taraflar, belge numarası gibi somut alanların çıkarımı — "tutarı 1000-5000 TL arası olan belgeler" gibi filtreli aramaları mümkün kılar.

**Arama ve cevaplama**
- Anlam bazlı (embedding) ve anahtar kelime bazlı (BM25) aramayı birleştiren hibrit retrieval — aranan kelime belgede birebir geçmese de doğru sonucu bulur.
- Kaynak gösterimli cevaplama: üretilen her cümle, hangi belgeden geldiğini gösteren tıklanabilir bir numarayla işaretlenir ve bu kaynağın gerçekten geçerli olduğu **kod tarafında** doğrulanır — modele güvenilmez.
- "En yüksek tutarlı fatura hangisi" gibi karşılaştırma soruları LLM'e bırakılmaz; tüm belgeler taranarak cevap deterministik biçimde hesaplanır.
- Bir kaynağa tıklanınca, ilgili bilginin belge görselindeki yaklaşık konumu kutuyla işaretlenir.
- İsteğe bağlı sorgu genişletme (belirsiz sorguları zenginleştirme) ve cross-encoder ile yeniden sıralama.

**Belge zekası**
- Tekrarlanan belge numaraları ve istatistiksel olarak sıra dışı tutarlar, LLM çağırmadan, kural tabanlı olarak tespit edilir.
- Ortak taraf paylaşan belgeler arasındaki ilişkiler bir grafikte görselleştirilir.
- İnsan tarafından yapılan düzeltmeler kayıt altına alınıp isteğe bağlı olarak gelecekteki sınıflandırmalara örnek olarak beslenebilir.

**Çoklu model desteği**
- Tek bir ayardan Anthropic/OpenAI (cloud) veya bilgisayarda çalışan bir model (local) arasında geçiş — kod değişmez.
- Aynı belgeyi iki farklı modelle sınıflandırıp doğruluk/hız farkını yan yana gösteren karşılaştırma sayfası.
- Her model çağrısının süresi ve tahmini maliyeti kaydedilip Dashboard'da izlenebilir.

**Güvenlik ve mühendislik kalitesi**
- Belgeden gelen güvenilmeyen metin açıkça işaretlenir; altı farklı gerçek saldırı denemesi (talimat geçersiz kılma, sahte "gizli talimat", sistem promptu sızdırma) test edildi, hepsi başarısız oldu.
- LLM çıktısı serbest metin + regex yerine sağlayıcının kendi şema-zorlama mekanizmasıyla (structured output) alınır.
- 252 otomatik test, %90 kod kapsamı; her push'ta CI üzerinden testler, lint (ruff) ve tip denetimi (mypy) otomatik çalışır.
- Aynı veriye birden fazla servisin eşzamanlı yazması dosya kilidiyle güvenli hale getirildi.
- API katmanı Prometheus metrikleriyle izlenebilir.

## Ölçülmüş Sonuçlar

Sistem küçük bir örneklemde değil, kasıtlı olarak büyütülmüş ve çeşitlendirilmiş bir veri setinde test edildi:

- Değerlendirme seti 5 belge/1 kategoriden 15 belge/5 kategoriye çıkarıldığında Hit@1 %80'den %67'ye düştü — küçük ve tek tip bir örneklemin ne kadar iyimser sonuç verebildiğinin somut kanıtı.
- Üretilen cevapların kaynaklarına ne kadar sadık olduğu bağımsız bir değerlendirmeyle ölçüldü: ortalama sadakat skoru 0.96. Sistemin doğru belgeyi bulamadığı durumlarda ise (%17) uydurma bir cevap üretmek yerine sessiz kaldığı doğrulandı.
- Sınıflandırma güven eşiği, farklı senaryolardan (net belgeler, çok kategorili belgeler, kasıtlı belirsiz/hasarlı örnekler) oluşan bir kalibrasyon setiyle doğrulandı: net ve belirsiz örnekler arasında hiç örnek çıkmayan geniş bir boşluk var, eşik bu boşluğun ortasına oturuyor.

## Bilinen Sınırlar

- BM25, Türkçe'nin sondan eklemeli yapısına karşı kök/lemma bulma yapmıyor; bu, karışık kategorili bir veri setinde ölçülebilir bir doğruluk kaybına yol açıyor (yukarıya bakınız).
- Görsel vurgulama özelliği sistemde ayrıca kurulu bir Tesseract-OCR gerektirir; kurulu değilse özellik sessizce devre dışı kalır, geri kalan hiçbir şeyi etkilemez.
- Cevabın kademeli görünmesi gerçek bir canlı üretim (streaming) değildir, sadece okuma deneyimini yumuşatan bir gösterimdir.
- Çok-turlu (takip sorulu) arama, tarayıcı oturumuna özeldir.
- Prompt injection savunması istatistiksel olarak doğrulanmıştır, kod tarafında matematiksel bir garanti değildir.
- Yerel model karşılaştırmasında küçük model ilk kullanımda indirilir, bu birkaç dakika sürebilir.
- İstek sınırı (rate limit) sayaçları bellekte tutulur: tek API kopyası için doğrudur, birden fazla kopyada Redis gibi ortak bir depo gerekir.
- pgvector modunda BM25 için tüm parça metinleri API belleğinde tutulur (veritabanı değişmedikçe yeniden okunmaz); bu, on binlerce parçaya kadar uygundur, daha büyük ölçekte Postgres'in kendi tam metin araması gerekir.
- Streamlit arayüzü şimdilik yalnızca FAISS deposunu okur; pgvector desteği REST API'dedir.
- `/upload` istek içinde senkron çalışır (OCR + sınıflandırma birkaç saniye sürer); arka plan iş kuyruğu yoktur.
- Ajanın bekleyen onayı bellekte tutulur (`InMemorySaver`): program kapanırsa yarım kalan çalışma kaybolur. Kalıcılık için LangGraph'ın Postgres checkpointer'ı eklenebilir.
- Ajan vadeyi yalnızca "Son ödeme tarihi" ve "Vade: N gün" kalıplarından okur; farklı yazılmış bir vade ifadesi kaçarsa varsayılan 30 gün kullanılır ve bu, taslakta açıkça yazar.

## Proje Yapısı

```
app/              # Streamlit arayüzü (views/, styles.py, components.py) + api.py: bağımsız FastAPI servisi
scripts/          # FAISS → pgvector taşıma, Docker için model indirme, ajan (run_agent) ve MCP sunucusu
config/           # Model ve vektör veritabanı ayarları
data/
  raw_docs/       # Örnek belge görselleri
  processed/      # Embedding, FAISS index ve değerlendirme raporları
notebooks/        # Geliştirme sürecinde kullanılan test defterleri
src/              # OCR, chunking, embedding, sınıflandırma, alan çıkarımı, hibrit arama,
                  #   sorgu genişletme, anomali tespiti, ilişki grafiği, kaynak gösterimli cevap
  agent/          # Geciken fatura ajanı (LangGraph) ve MCP sunucusu
tests/            # Sahte istemcilerle çalışan, ağ çağrısı yapmayan pytest paketi
```

## Kurulum ve Çalıştırma

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

`.env.example` dosyasını `.env` olarak kopyalayıp `ANTHROPIC_API_KEY` girin (OpenAI veya yerel bir model kullanılacaksa ilgili anahtar/ayar `config/settings.yaml`'dan ya da Ayarlar sayfasından yapılandırılabilir).

```bash
# Streamlit arayüzü
streamlit run app/app.py

# Bağımsız FastAPI servisi (opsiyonel)
uvicorn app.api:app --reload

# Komut satırından uçtan uca çalıştırma
python src/pipeline.py ingest data/raw_docs/test_talep_01.png
python src/pipeline.py search "laptop talebi"
```

Görsel vurgulama özelliği için (opsiyonel) sistemde ayrıca [Tesseract-OCR](https://github.com/tesseract-ocr/tesseract) + Türkçe dil paketi kurulu olmalı; kurulu değilse özellik sessizce devre dışı kalır.

## Docker ile Çalıştırma (API + PostgreSQL/pgvector)

```bash
cp .env.example .env        # ANTHROPIC_API_KEY, DOCURAG_API_KEY, POSTGRES_PASSWORD doldurun
docker compose up --build   # ilk derleme modelleri imaja indirir, birkaç dakika sürer
```

`http://localhost:8000/docs` adresinde **Authorize** düğmesine `DOCURAG_API_KEY` değerini girin, sonra:

| Uç nokta | Ne yapar |
|---|---|
| `POST /upload` | Belge görselini (PNG/JPEG/WEBP/GIF, varsayılan en fazla 5 MB) doğrular ve işler: OCR → parçalama → sınıflandırma → embedding → pgvector |
| `POST /ask` | `{"question": "..."}` → hibrit arama + her cümlesi kaynağa dayanan cevap, kaynak listesiyle |
| `GET /health` | Servis ve veritabanı durumu (Docker sağlık kontrolü bunu kullanır) |

```bash
curl -H "X-API-Key: $DOCURAG_API_KEY" -F "file=@data/raw_docs/eval_fatura_kargo.png" http://localhost:8000/upload
curl -H "X-API-Key: $DOCURAG_API_KEY" -H "Content-Type: application/json"      -d '{"question": "Kargo faturasının toplam tutarı nedir?"}' http://localhost:8000/ask
```

- **Vektör deposu ayardan seçilir:** `config/settings.yaml` → `vector_db.type: faiss | pgvector` (ya da `VECTOR_DB_TYPE`). Docker, pgvector kullanır. FAISS yolu aynen çalışmaya devam eder. Arama mantığı (BM25 + RRF, reranker, HyDE, grounding) iki depoda da aynı koddur. pgvector, FAISS index'inin arayüzünü taklit eden bir adaptörle bağlanır (`src/pg_store.py`).
- **Mevcut FAISS verisini taşımak:** `docker compose run --rm -v ./data/processed:/seed api python scripts/migrate_faiss_to_pg.py --index-path /seed/faiss_index` (embedding yeniden hesaplanmaz).
- **Hata kodları:** 401 anahtar yok/yanlış · 404 henüz belge yok · 413 dosya büyük · 415 desteklenmeyen tür · 422 geçersiz istek · 429 istek sınırı · 502 OCR/LLM servisi hatası · 503 veritabanına ulaşılamıyor.

## Geciken Fatura Ajanı (LangGraph)

Vadesi geçmiş faturaları bulan ve finans ekibine ödeme hatırlatması **taslağı** hazırlayan bir ajan. **E-posta göndermez**: kodda gönderme fonksiyonu yoktur, onaylanan taslak yalnızca dosyaya yazılır.

```bash
python scripts/run_agent.py                              # varsayılan soru, bugünün tarihi
python scripts/run_agent.py --bugun 2026-12-10 -v        # sabit kontrol tarihi + loglar
```

```
planla (LLM) ─▶ belge_ara / tarih_kontrol ─▶ planla ... ─▶ mail_taslagi ─▶ ⏸ onay (o / r / d)
```

- **Araçlar** (`src/agent/tools.py`):
  - `belge_ara`: mevcut hibrit aramayı (`search_documents`) sarar, sonuçları belge bazında döndürür.
  - `tarih_kontrol`: vadeyi **kodla** hesaplar (`src/agent/dates.py`), LLM tarih karşılaştırması yapmaz. Vadenin kaynağı sırasıyla: metindeki son ödeme tarihi, metindeki "vade: N gün" ifadesi, ikisi de yoksa varsayılan 30 gün (`config/settings.yaml` → `agent.varsayilan_vade_gun`). Okunamayan tarih "belirsiz" sayılır, tahmin edilmez.
  - `mail_taslagi`: tutar, tarih ve gecikme günlerini kod yazar; LLM yalnızca rakam içermeyen kısa bir giriş paragrafı yazar. Paragrafta rakam çıkarsa hazır şablona dönülür. Taslağa yalnızca kodun "gecikmiş" dediği faturalar girer.
- **Planlayıcı:** Sıradaki aracı mevcut `llm_factory` üzerinden yapılandırılmış JSON ile seçer; sağlayıcıdan bağımsızdır.
- **Adım sınırı:** En fazla 8 araç çağrısı yapılır (`agent.max_adim`); LangGraph `recursion_limit` ikinci emniyettir.
- **Kullanıcı onayı:** LangGraph `interrupt()` ile taslak hazır olunca durur. Onayla, reddet ya da not yazarak düzelt seçenekleri vardır.
- **Kapsam:** Faturalarda ödeme bilgisi olmadığı için "geciken", "vadesi geçmiş" anlamındadır. Faturalarda alıcı şirketin kendisi olduğu için mail iç finans ekibine yazılır.

### MCP sunucusu

`belge_ara`, MCP (Model Context Protocol) sunucusu olarak da açılır; Claude Desktop / Claude Code gibi istemciler belgelerde arama yapabilir:

```bash
python scripts/mcp_server.py      # stdio
```

```json
{ "mcpServers": { "docurag": { "command": "<repo>/venv/Scripts/python.exe", "args": ["<repo>/scripts/mcp_server.py"] } } }
```

## Testler

```bash
pip install -r requirements-dev.txt
pytest --cov=src --cov-report=term-missing
ruff check src app scripts
mypy src --config-file mypy.ini
```

399 test, %93 kod kapsamı — hiçbiri gerçek LLM/ağ çağrısı yapmaz, hepsi sahte istemcilerle çalışır. pgvector testleri (12) gerçek bir PostgreSQL ister: `TEST_DATABASE_URL` tanımlı değilse atlanır, CI'da bir Postgres servis konteyneriyle her zaman çalışır.
