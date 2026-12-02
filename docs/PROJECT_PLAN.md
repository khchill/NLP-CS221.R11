# KẾ HOẠCH TRIỂN KHAI CHI TIẾT ĐỒ ÁN NLP (CS221.R11)
## Tái hiện, Mở rộng & Phân tích Chuyên sâu Paper **LightRAG** (EMNLP 2025 Findings)

> **Bài báo gốc:** *LightRAG: Simple and Fast Retrieval-Augmented Generation* — Zirui Guo, Lianghao Xia, Yanhua Yu, Tu Ao, Chao Huang (*Findings of EMNLP 2025*, pp. 10746–10761).  
> **File PDF:** `docs/2025.findings-emnlp.568.pdf`  
> **Repo gốc:** `https://github.com/HKUDS/LightRAG`  
> **Dataset gốc:** `https://huggingface.co/datasets/TommyChien/UltraDomain`  
> **Sản phẩm nộp:** `source/`, `data/`, `README.md`, `slide` (**không viết report**; thư mục `demoslide/` chứa slide LaTeX được đưa vào `.gitignore`).

---

## MỤC LỤC
1. [Cấu trúc chấm điểm 10 điểm & Bản đồ công việc](#1-cấu-trúc-chấm-điểm-10-điểm--bản-đồ-công-việc)
2. [Giải đáp kỹ thuật: Clone repo Baselines & Cấu hình Deploy Portal](#2-giải-đáp-kỹ-thuật-clone-repo-baselines--cấu-hình-deploy-portal)
3. [Phân tích chi tiết những gì Repo gốc `HKUDS/LightRAG` KHÔNG làm được](#3-phân-tích-chi-tiết-những-gì-repo-gốc-hkudslightrag-không-làm-được)
4. [Thiết kế Phần 3 điểm (Mở rộng) & Phần 1 điểm (Phân tích chuyên sâu)](#4-thiết-kế-phần-3-điểm-mở-rộng--phần-1-điểm-phân-tích-chuyên-sâu)
5. [Ước lượng chi tiết Số API Calls, Tokens, Thời gian chạy (5 req/s) & Chi phí](#5-ước-lượng-chi-tiết-số-api-calls-tokens-thời-gian-chạy-5-reqs--chi-phí)
6. [Kiến trúc mã nguồn, Cấu trúc thư mục & Format Input/Output Data](#6-kiến-trúc-mã-nguồn-cấu-trúc-thư-mục--format-inputoutput-data)
7. [Cấu hình `.env` chuẩn cho Deploy Portal (DeepSeek + GLM + Rate Limit)](#7-cấu-hình-env-chuẩn-cho-deploy-portal-deepseek--glm--rate-limit)
8. [Lộ trình triển khai từng giai đoạn & Phân công thời gian](#8-lộ-trình-triển-khai-từng-giai-đoạn--phân-công-thời-gian)
9. [Kế hoạch Slide thuyết trình 15 phút (16 Slides LaTeX + Speaker Script)](#9-kế-hoạch-slide-thuyết-trình-15-phút-16-slides-latex--speaker-script)
10. [Kế hoạch kiểm thử (Verification Plan)](#10-kế-hoạch-kiểm-thử-verification-plan)

---

## 1. Cấu trúc chấm điểm 10 điểm & Bản đồ công việc

| Phần | Điểm | Yêu cầu đồ án | Đầu ra cụ thể của nhóm |
| :--- | :---: | :--- | :--- |
| **Phần 1: Giải thích & Tái hiện Paper** | **6.0** | Giải thích lý thuyết LightRAG + Tái hiện thực nghiệm (RQ1: Baselines, RQ2: Ablation Studies, RQ3: Cost/Time/Storage, Case Study) trên UltraDomain bằng model trên Deploy Portal. | Code hoàn chỉnh (`src/`), dữ liệu (`data/`), kết quả Win Rate % (Table 1 & 2), bảng Cost/Time/Storage (Table 3, 5, 6, 7), Case Study (Table 8, 9), `README.md` chi tiết Windows/Linux. |
| **Phần 2: Mở rộng (Method mới hoặc Data mới)** | **3.0** | Chạy đối chứng **1 phương pháp mới của tác giả khác** cùng giải quyết bài toán của LightRAG *(chưa xuất hiện trong paper)* **HOẶC 1 tập dữ liệu mới** *(chưa xuất hiện trong paper)*. | **Đề xuất chính:** Tích hợp **RAPTOR** (*Sarthi et al., ICLR 2024* — Tree-based Hierarchical RAG) chạy cùng DeepSeek & Embedding, đối đầu trực tiếp với LightRAG trên UltraDomain. *(Kèm phương án thay thế: HippoRAG 2 hoặc Dataset Luật Tiếng Việt)*. |
| **Phần 3: Phân tích chuyên sâu** | **1.0** | Giải thích **tại sao** kết quả của phương pháp/dữ liệu 3 điểm (và thực nghiệm nhóm bằng DeepSeek) khác biệt so với paper gốc. | Phân tích 4 chiều (LLM backbone, Embedding, Kiến trúc Graph vs Tree, Case Study thắng/thua & lỗi điển hình) thể hiện cô đọng trong 2 slide phân tích + bảng/biểu đồ chứng minh. |
| **Thuyết trình** | *(Bắt buộc)* | Slide chuyên nghiệp ≤ 20 slides, trình bày 15 phút (1–2 slide Thực nghiệm, 1–2 slide Phân tích), chỉ rõ ảnh lấy từ paper, kèm kịch bản lời nói bằng LaTeX trong `demoslide/` (gitignored). | `demoslide/slides.tex` (16 slides), `demoslide/extract_paper_figs.py`, `demoslide/figures/` (ảnh cắt từ `docs/2025.findings-emnlp.568.pdf` + biểu đồ thực nghiệm). |

---

## 2. Giải đáp kỹ thuật: Clone repo Baselines & Cấu hình Deploy Portal

### 2.1. Có clone các repo gốc của RQ-RAG, HyDE, GraphRAG về được không?

| Phương pháp | Repo gốc chính thức | Có clone được không? | Phân tích kỹ thuật & Khuyến nghị thực tế |
| :--- | :--- | :---: | :--- |
| **LightRAG** | `https://github.com/HKUDS/LightRAG` | ✅ **Clone trực tiếp** | Clone vào `third_party/LightRAG` (xóa `.git` bên trong để tránh lỗi submodule khi nộp bài), cài editable `pip install -e ./third_party/LightRAG`. |
| **GraphRAG** *(Edge et al., 2024)* | `https://github.com/microsoft/graphrag` | ✅ **Cài qua `pip install graphrag` hoặc clone** | Hỗ trợ OpenAI-compatible API qua `settings.yaml`. Chỉ cần cấu hình `api_base`, `api_key`, `model: deepseek-ai/deepseek-v4.1-flash-1017`, `concurrent_requests: 4`. **Lưu ý:** Cực kỳ nặng token trên tập lớn (Legal cần 610k tokens/query ở Global Search). |
| **HyDE** *(Gao et al., 2022)* | `https://github.com/texttron/hyde` | ⚠️ **Clone tham khảo được, KHÔNG nên chạy nguyên bản** | **Lý do:** Repo gốc từ năm 2022 dùng **Pyserini (bắt buộc Java 11/21 + Lucene)** + encoder **Contriever** + gọi **`text-davinci-003` (OpenAI đã khai tử)**. Nếu chạy nguyên bản vừa khó cài trên Windows/Linux vừa **không công bằng** (khác chunking, khác embedding).<br>**Giải pháp chuẩn khoa học:** Trích đúng prompt sinh *Hypothetical Document* từ `texttron/hyde` và chạy vector search trên **chính `NanoVectorDB` 1200-token chunks + cùng Embedding model + cùng DeepSeek LLM** của LightRAG (~60 dòng Python). |
| **RQ-RAG** *(Chan et al., 2024)* | `https://github.com/chanchimin/RQ-RAG` | ⚠️ **Clone tham khảo được, KHÔNG nên chạy checkpoint gốc nếu thiếu GPU** | **Lý do:** Bản gốc dùng model fine-tuned **`chiminchan/rq_rag_llama2_7B`** (cần GPU ≥16GB VRAM để load weights 7B). Hơn nữa, so sánh Llama-2-7B với DeepSeek-v4.1-flash sẽ **mất tính công bằng về LLM backbone**.<br>**Giải pháp chuẩn khoa học:** Cài đặt lại đúng cơ chế 3 thao tác cốt lõi của bài báo RQ-RAG (*Query Rewriting, Decomposition, Disambiguation*) bằng DeepSeek API + truy xuất hợp nhất (Reciprocal Rank Fusion / deduplication) trên cùng `NanoVectorDB` của LightRAG (~90 dòng Python). |
| **RAPTOR** *(Sarthi et al., ICLR 2024 — Phần 3đ)* | `https://github.com/parthsarthi03/raptor` | ✅ **Clone trực tiếp** | Kiến trúc hướng đối tượng rất sạch (`BaseSummarizationModel`, `BaseQAModel`, `BaseEmbeddingModel`). Clone về `third_party/raptor` và viết 1 file adapter (~80 dòng) nối vào DeepSeek Deploy Portal + Embedding chung là chạy chuẩn 100% thuật toán gốc (UMAP + GMM clustering + Recursive Tree)! |

### 2.2. Giải thích rõ: "DeepSeek API + Embedding không chạy out-of-the-box" nghĩa là gì?

Khi bạn tải repo `HKUDS/LightRAG` về và chạy thử `python reproduce/Step_1.py` ngay lập tức ("out-of-the-box"), chương trình sẽ **báo lỗi ngay** vì 4 nguyên nhân kỹ thuật cụ thể sau:

1. **Hardcode OpenAI mặc định trong `reproduce/Step_1.py` & `Step_3.py`:**
   - Code gốc viết `rag = LightRAG(working_dir=WORKING_DIR)` mà **không truyền** `llm_model_func` hay `embedding_func`. LightRAG tự động gọi `https://api.openai.com/v1` với `gpt-4o-mini` và `text-embedding-3-small`, yêu cầu `OPENAI_API_KEY`.
2. **Hardcode `gpt-4o` trong `reproduce/Step_2.py` (sinh câu hỏi):**
   - Code gọi `OpenAI()` mặc định (trỏ về OpenAI) với `model="gpt-4o"`, không đọc `base_url` hay `model` của Deploy Portal.
3. **Vấn đề tách rời Chat LLM và Embedding Model:**
   - Hai model bạn đang có trên Deploy Portal là:
     - `deepseek-ai/deepseek-v4.1-flash-1017` (Chat/Completion LLM — endpoint `/v1/chat/completions`)
     - `zai-org/glm-5.3-flash` (Chat/Completion LLM — endpoint `/v1/chat/completions`)
   - Cả hai model này **chỉ sinh văn bản (chat)**, **KHÔNG có chức năng chuyển văn bản thành vector (embedding — `/v1/embeddings`)**.
   - Trong khi đó LightRAG bắt buộc cần Embedding để tạo 3 kho vector: `vdb_chunks`, `vdb_entities`, `vdb_relationships`.
   - **Cách xử lý cực sạch cho Deploy Portal của nhóm:**
     - **Trường hợp 1 (Nếu Deploy Portal có sẵn 1 model embedding riêng như `BAAI/bge-m3`, `qwen3-embedding`, `text-embedding-3-small`):** Điền `EMBEDDING_BINDING_HOST`, `EMBEDDING_MODEL`, `EMBEDDING_DIM` vào `.env` là chạy qua API luôn.
     - **Trường hợp 2 (Nếu Deploy Portal chỉ có 2 Chat model trên):** Dùng **Local Embedding Model miễn phí** chạy bằng `sentence-transformers` ngay trên máy (`BAAI/bge-m3` 1024-dim nếu có GPU, hoặc `BAAI/bge-small-en-v1.5` 384-dim chạy rất nhanh trên CPU — không tốn 1 đồng API và không bị giới hạn rate limit 5 req/s!).
4. **`reproduce/batch_eval.py` dùng OpenAI Batch API (không tồn tại trên Deploy Portal):**
   - `batch_eval.py` gọi `client.files.create(purpose="batch")` và `client.batches.create(...)` (tính năng độc quyền của OpenAI Server để gom file JSONL chấm trong 24h).
   - Các Deploy Portal chuẩn OpenAI-compatible thông thường **không có endpoint `/v1/batches`** → sẽ trả về lỗi `404 Not Found`.
   - **Cách xử lý:** Viết `src/eval_llm_judge.py` gọi `/v1/chat/completions` bất đồng bộ (asyncio) có **Rate Limiter kiểm soát chặt ≤ 4.5 req/s**, tự động lưu checkpoint từng câu hỏi (nếu rớt mạng chạy tiếp không mất dữ liệu), và bổ sung **Position Swapping**.

### 2.3. Chiến lược tận dụng tối đa 2 model trên Deploy Portal của nhóm!

Nhóm đang có **2 model độc lập**, mỗi model có giới hạn **5 requests/second (Sync & Async)**:
- **Model 1:** `deepseek-ai/deepseek-v4.1-flash-1017` (5 req/s)
- **Model 2:** `zai-org/glm-5.3-flash` (5 req/s)

Đây là **lợi thế khoa học VÀ kỹ thuật cực lớn**:
1. **Khắc phục Self-Preference Bias (Thiên vị tự chấm điểm) trong LLM-as-a-Judge:**
   - Trong paper gốc, tác giả dùng `gpt-4o-mini` để *vừa sinh câu trả lời vừa tự chấm điểm*, dễ gây thiên vị phong cách văn bản.
   - Nhóm dùng **`deepseek-ai/deepseek-v4.1-flash-1017`** cho toàn bộ hệ thống RAG (Indexing + Retrieval + Generation của LightRAG, Baselines và RAPTOR) và dùng **`zai-org/glm-5.3-flash`** làm **Independent Judge (Giám khảo độc lập)**!
   - *(Thưởng thêm điểm phân tích)*: Có thể chấm chéo 1 tập mẫu bằng cả DeepSeek Judge và GLM Judge để kiểm chứng **Inter-Judge Agreement (%)** — điểm cộng học thuật rất cao khi thuyết trình trước giảng viên!
2. **Tăng gấp đôi thông lượng (Tổng 10 req/s):**
   - Khi chạy pipeline, DeepSeek chạy Indexing/Querying ở **4.0 req/s** (giữ biên an toàn 20% dưới ngưỡng 5 req/s để tránh lỗi `429 Too Many Requests`), đồng thời GLM có thể chạy chấm điểm các tập đã xong song song ở **4.0 req/s** mà không tranh chấp quota!

---

## 3. Phân tích chi tiết những gì Repo gốc `HKUDS/LightRAG` KHÔNG làm được

Bảng này sẽ được đưa trực tiếp vào `README.md` và Slide 8 để chứng minh khối lượng kỹ thuật nhóm tự làm thêm:

| # | Hạng mục trong Paper (EMNLP 2025) | Thực tế trong `HKUDS/LightRAG` | Bổ sung của nhóm (`src/`) |
| :-: | :--- | :--- | :--- |
| 1 | **Baseline RQ-RAG** (Table 1) | ❌ Không tồn tại trong repo | `src/baselines/rq_rag.py` (Rewriting + Decomposition + Disambiguation + RRF merge) |
| 2 | **Baseline HyDE** (Table 1) | ❌ Không tồn tại trong repo | `src/baselines/hyde_rag.py` (Hypothetical doc generation + dense search trên chung VDB) |
| 3 | **Baseline GraphRAG** (Table 1, 3, 5–7) | ❌ Không tồn tại trong repo | `src/baselines/graphrag_runner.py` (Cấu hình Microsoft `graphrag` chạy qua Deploy Portal) |
| 4 | **Ablation `-Origin`** (Table 2) | ❌ Không có mode/flag sẵn trong `QueryParam` | `src/step3_query_lightrag.py` (`--mode no_origin`: trích `only_need_context=True`, lược bỏ block `Sources`/chunks gốc, chỉ giữ Entities & Relations) |
| 5 | **Default Query Mode bị lệch so với Paper** | ⚠️ Repo mới đổi default thành `mode="mix"` (có vector chunks + reranker), paper gốc dùng `mode="hybrid"` | Ép rõ `mode="hybrid"` cho Full LightRAG đúng paper, `local` cho `-High`, `global` cho `-Low`, `naive` cho NaiveRAG |
| 6 | **Tương thích Deploy Portal (DeepSeek/GLM) & Rate Limit 5 req/s** | ❌ Hardcode OpenAI API + không có token-bucket rate limiter | `src/config.py`: OpenAI-compatible client hỗ trợ custom `BASE_URL`, tách riêng Chat LLM & Embedding, tích hợp Async Rate Limiter (`<= 4.2 req/s`) + exponential backoff |
| 7 | **Đánh giá LLM-as-a-Judge & Position Swapping** (Sec 9.1, Fig 6) | ❌ Dùng OpenAI Batch API (`/v1/batches`); thiếu hoán đổi Answer 1 ↔ Answer 2; thiếu code tổng hợp Win Rate %; `docs/Reproduce.md` thiếu trường `"Diversity"` | `src/eval_llm_judge.py`: Async evaluator cho GLM/DeepSeek, chấm **2 lượt hoán đổi vị trí** cho mỗi câu hỏi, tự động parse JSON lỗi, checkpoint resume, xuất bảng Win Rate % chuẩn Table 1 & 2 |
| 8 | **Đo Token & API Calls (Retrieval + Incremental Update)** (Table 3) | ❌ Không có script đo đạc | `src/metrics_tracker.py`: Monkey-patch/wrapper đếm chính xác `prompt_tokens`, `completion_tokens`, `api_calls` từng pha |
| 9 | **Benchmark Insertion Time, Query Time, Storage MB** (Table 5, 6, 7) | ❌ Không có script benchmark | `src/benchmark_rq3.py`: Tự động chèn 5 tài liệu tăng dần (41k–74k tokens), đo thời gian chèn (s), thời gian truy vấn trung bình (s) và dung lượng `working_dir` (MB) |
| 10 | **Vẽ biểu đồ & Xuất Case Study** (Table 8, 9) | ❌ Không có script | `src/plot_results.py` & `src/extract_case_study.py` |

---

## 4. Thiết kế Phần 3 điểm (Mở rộng) & Phần 1 điểm (Phân tích chuyên sâu)

### 4.1. Lựa chọn chính cho Phần 3 điểm: **RAPTOR** (*Sarthi et al., ICLR 2024*)

> **Tên đầy đủ:** *RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval*  
> **Tác giả:** Parth Sarthi, Salman Abdullah, Aditi Tuli, Shubh Khanna, Anna Goldie, Christopher Manning (*Stanford University — ICLR 2024*)  
> **Repo gốc:** `https://github.com/parthsarthi03/raptor` (chưa từng xuất hiện trong paper LightRAG!).

#### Vì sao RAPTOR là lựa chọn **đắt giá nhất** cho phần 3 điểm?
1. **Giải quyết CHÍNH XÁC cùng bài toán với LightRAG:**
   - Bài toán của LightRAG: Khắc phục giới hạn của Flat Chunk RAG (NaiveRAG) khi xử lý **kho văn bản dài (long-context corpus)** và **câu hỏi cấp cao / tổng hợp nhiều tài liệu (high-level sensemaking + specific detail queries)**.
   - **LightRAG** giải bài toán này bằng **Đồ thị Tri thức (Knowledge Graph)** + **Truy xuất 2 cấp độ theo từ khóa (Dual-level Keyword Matching)**.
   - **RAPTOR** giải **cùng bài toán đó** bằng **Cây Tóm tắt Đệ quy (Hierarchical Summary Tree)**: phân cụm ngữ nghĩa (UMAP + Gaussian Mixture Model) các chunk → tóm tắt trừu tượng bằng LLM → lặp lại đệ quy lên các tầng cao hơn → truy xuất theo cơ chế *Collapsed Tree* (tìm đồng thời ở lá chi tiết và các nút tóm tắt cấp cao).
2. **Tạo đối chiếu học thuật sắc nét ("Graph vs. Tree"):**
   - Trong slide thuyết trình, so sánh **Flat (NaiveRAG) vs. Tree (RAPTOR) vs. Community Graph (GraphRAG) vs. Dual-Level Graph (LightRAG)** tạo nên một bức tranh toàn cảnh cực kỳ logic, chuyên nghiệp và thuyết phục giảng viên.
3. **Chi phí cực kỳ nhẹ & dễ tái lập công bằng:**
   - RAPTOR dùng chung `chunk_size=1200`, chung Embedding model và chung `deepseek-ai/deepseek-v4.1-flash-1017`.
   - Số LLM call khi indexing của RAPTOR chỉ bằng **~10–15% so với LightRAG** (vì gom cụm ~5–8 chunk mới gọi LLM tóm tắt 1 lần, thay vì trích xuất entity trên từng chunk + gleaning!).

*(Phương án dự phòng nếu nhóm thích hướng khác — có thể đổi trước khi code):*
- **Phương án thay thế A (Cùng là Graph RAG):** **HippoRAG 2** (*OSU-NLP-Group, ICML 2025*, `https://github.com/OSU-NLP-Group/HippoRAG`) — so sánh **Dual-level Keyword Matching (LightRAG)** vs **Personalized PageRank Multi-hop Diffusion (HippoRAG 2)**.
- **Phương án thay thế B (Dataset mới ngoài UltraDomain):** **Bộ văn bản Luật Việt Nam (Vietnamese Legal Corpus)** dùng chung `BAAI/bge-m3` — đánh giá khả năng tổng quát hóa đa ngôn ngữ của LightRAG khi chuyển từ tiếng Anh sang tiếng Việt.

---

### 4.2. Kế hoạch Phân tích Chuyên sâu (Trọn vẹn 1 điểm)

Để lấy trọn **1 điểm phân tích**, nhóm không chỉ báo cáo con số Win Rate cao/thấp hơn, mà phân tích **có cấu trúc nguyên nhân–kết quả theo 4 trụ cột**:

#### Trụ cột 1: Tại sao kết quả **RAPTOR (3đ)** khác biệt với **LightRAG**?
| Chiều phân tích | Giả thuyết & Cơ chế kỹ thuật cần kiểm chứng bằng thực nghiệm |
| :--- | :--- |
| **1. Comprehensiveness & Diversity (Độ toàn diện & Đa dạng)** | RAPTOR nén nhiều chunk cùng chủ đề thành nút tóm tắt tầng cao → rất mạnh ở câu hỏi khái quát (*abstract/global summary*). Ngược lại, **tóm tắt đệ quy gây mất mát thông tin chi tiết (lossy compression)** các thực thể hiếm hoặc liên kết chéo giữa 2 cụm xa nhau — nơi **Knowledge Graph của LightRAG** giữ nguyên liên kết tường minh `(Entity A) --[Relation]--> (Entity B)`. |
| **2. Specific vs. Abstract Queries (Phân tách theo loại câu hỏi)** | Chia 125 câu hỏi thành nhóm *Entity-specific* vs *Cross-document Thematic* để chứng minh: trên câu hỏi cần kết nối nhiều thực thể rời rạc (multi-hop cross-cluster), LightRAG vượt RAPTOR; trên câu hỏi tổng hợp chủ đề đơn nhất, RAPTOR bám sát hoặc vượt. |
| **3. Chi phí Indexing & Khả năng cập nhật (Incremental Update)** | **Indexing ban đầu:** RAPTOR rẻ hơn LightRAG nhiều lần (không trích xuất entity+gleaning từng chunk). **NHƯNG khi thêm tài liệu mới (Dynamic Update):** LightRAG chỉ mất $O(|\mathcal{D}'|)$ hợp tập đỉnh/cạnh ($\hat{\mathcal{V}} \cup \hat{\mathcal{V}}'$), còn RAPTOR bị **đứt gãy cấu trúc phân cụm UMAP/GMM**, buộc phải phân cụm & tóm tắt lại nhánh cây nếu dữ liệu mới làm thay đổi phân bố! |
| **4. Độ nhạy với siêu tham số cụm vs đồ thị** | Phân tích ảnh hưởng của kích thước cụm (clustering threshold) của RAPTOR (dễ gộp nhầm tài liệu khác ngữ cảnh trên tập đa lĩnh vực `mix`) so với khử trùng lặp thực thể (`Dedupe`) của LightRAG. |

#### Trụ cột 2: Tại sao kết quả **Tái hiện của Nhóm (DeepSeek + Local Embedding)** khác với **Paper gốc (GPT-4o-mini + OpenAI Embedding)**?
1. **Ảnh hưởng của LLM Backbone (`deepseek-v4.1-flash-1017` vs `gpt-4o-mini`):**
   - Khả năng tuân thủ định dạng delimiter `<|>` và JSON trong prompt trích xuất Entity/Relation (Figure 3) và Keyword Extraction (Figure 5) → ảnh hưởng trực tiếp mật độ đồ thị (số đỉnh $|\hat{\mathcal{V}}|$, số cạnh $|\hat{\mathcal{E}}|$, bậc trung bình của đồ thị).
   - Độ dài & văn phong câu trả lời: đo độ dài trung bình (word/token count) của câu trả lời từ DeepSeek so với baseline để kiểm tra xem Judge có bị **verbosity bias** (thiên vị câu trả lời dài hơn) hay không.
2. **Ảnh hưởng của Embedding Model:**
   - So sánh không gian vector giữa `text-embedding-3-small` (1536-dim, paper gốc) và local embedding (`BAAI/bge-m3` hoặc `bge-small-en-v1.5`) tác động tới độ chính xác truy xuất ở NaiveRAG và Keyword Matching của LightRAG.
3. **Ảnh hưởng của LLM Judge (`zai-org/glm-5.3-flash` vs `gpt-4o-mini`):**
   - Kiểm chứng **Position Bias** (tỷ lệ nhất quán khi đảo Answer 1 ↔ Answer 2) và **Inter-Judge Agreement** (GLM Judge vs DeepSeek Judge trên tập con 50 câu hỏi).
4. **Case Study định tính (Error Analysis):**
   - Trích dẫn 2 ví dụ thực tế từ dữ liệu nhóm chạy:
     - **Case A:** Câu hỏi LightRAG thắng RAPTOR/NaiveRAG rõ rệt (chỉ ra chính xác entity/edge nào trong Graph giúp trả lời đầy đủ).
     - **Case B:** Câu hỏi RAPTOR hoặc Baseline thắng LightRAG (chỉ ra lỗi trích xuất đồ thị thiếu/nhiễu hoặc keyword extraction lệch trọng tâm).

---

## 5. Ước lượng chi tiết Số API Calls, Tokens, Thời gian chạy (5 req/s) & Chi phí

### 5.1. Thông số đầu vào từ Paper (Table 4) & Deploy Portal của nhóm

- **Rate Limit Deploy Portal:**
  - `deepseek-ai/deepseek-v4.1-flash-1017`: **5 req/s** → cấu hình an toàn trong code: **`4.0 req/s`** (tối đa **240 calls/phút**, **14,400 calls/giờ**).
  - `zai-org/glm-5.3-flash`: **5 req/s** → cấu hình an toàn cho LLM Judge: **`4.0 req/s`** (chạy song song độc lập với DeepSeek → tổng thông lượng **8.0 req/s**!).
- **Kích thước 4 tập UltraDomain (`chunk_size = 1200`, `overlap = 100`, bước nhảy ~1,100 tokens):**

| Dataset | File `.jsonl` | # Docs | # Tokens (Paper Table 4) | Ước lượng # Chunks | Độ nặng |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`mix`** | 5.48 MB | 61 | 619,009 | ~563 | 🟢 Nhẹ |
| **`agriculture`** | 66.79 MB | 12 | 2,017,886 | ~1,834 | 🟡 Trung bình |
| **`cs`** | 90.84 MB | 10 | 2,306,535 | ~2,097 | 🟡 Trung bình |
| **`legal`** | 100.47 MB | 94 | 5,081,069 | ~4,619 | 🔴 Rất nặng |
| **Tổng 4 tập** | **263.58 MB** | **177** | **10,024,499** | **~9,113** | — |

---

### 5.2. Bảng ước lượng chi tiết theo từng tác vụ (cho 1 dataset)

| Tác vụ | Model sử dụng | Số Calls / Dataset | Tokens ước lượng (`mix` → `agriculture` → `legal`) | Thời gian chạy thực tế ở 4 req/s (`mix` → `agriculture` → `legal`) |
| :--- | :--- | :---: | :--- | :---: |
| **1. LightRAG Indexing** *(gleaning=1)* | DeepSeek | ~2.3 × chunks | `mix`: ~2.5M in / 0.6M out<br>`agri`: ~8.3M in / 1.8M out<br>`legal`: ~20.8M in / 4.6M out | `mix`: **~6–8 phút**<br>`agri`: **~18–25 phút**<br>`legal`: **~45–65 phút** |
| **2. Sinh 125 câu hỏi (Step 2)** | DeepSeek | 1–5 calls | ~0.04M in / 0.01M out | **< 1 phút** |
| **3. LightRAG Query 4 modes** *(hybrid, local, global, -Origin)* | DeepSeek | 4 × 125 × 2 = **1,000 calls** | ~12M in / 1.4M out *(cho 4 modes × 125 câu)* → ~3M in / 0.35M out *(mỗi dataset)* | **~5–7 phút / dataset** |
| **4. 3 Baselines nhẹ** *(NaiveRAG + HyDE + RQ-RAG)* | DeepSeek | 125 + 250 + 250 = **625 calls** | ~2.1M in / 0.25M out / dataset | **~3–5 phút / dataset** |
| **5. Microsoft GraphRAG** *(Index + Global Search)* | DeepSeek | `mix`: ~3,500 calls<br>`agri`: ~10,000 calls<br>`legal`: ~25,000+ calls | `mix`: ~20M in / 1.8M out<br>`agri`: ~65M in / 5M out<br>`legal`: **~91M+ in / 8M out** *(Table 3)* | `mix`: **~18–25 phút**<br>`agri`: **~45–60 phút**<br>`legal`: **~2.0–2.5 giờ** |
| **6. RAPTOR (Phần 3 điểm)** *(Build Tree + 125 Queries)* | DeepSeek | `mix`: ~270 calls<br>`agri`: ~580 calls<br>`legal`: ~1,300 calls | `mix`: ~1.5M in / 0.2M out<br>`agri`: ~3.5M in / 0.4M out<br>`legal`: ~8.0M in / 0.9M out | `mix`: **~2 phút**<br>`agri`: **~4 phút**<br>`legal`: **~8 phút** |
| **7. RQ3 Incremental Update** *(5 docs 41k–74k tokens)* | DeepSeek | ~600 calls | ~1.2M in / 0.3M out | **~3–5 phút** |
| **8. LLM-as-a-Judge (Position Swap 2 lượt)** *(9 cặp đối đầu × 250 calls)* | **GLM-5.3-flash** *(song song)* | **2,250 calls / dataset** | ~4.1M in / 0.8M out / dataset | **~10–12 phút / dataset** |

---

### 5.3. Tổng hợp 3 Kịch bản Chạy Thực nghiệm (Thời gian & Chi phí API)

> **Lưu ý về chi phí:** Nếu Deploy Portal của nhóm cấp **quota học thuật/nội bộ miễn phí** thì chi phí tiền mặt = **0 VNĐ** (chỉ cần quan tâm cột **Thời gian chạy** và **Rate Limit 5 req/s**). Nếu portal tính phí theo token, bảng dưới tính theo khung giá tham khảo cho các model flash tương đương DeepSeek/GLM (**$0.14 / 1M input tokens**, **$0.28 / 1M output tokens** — có thể giảm 30–50% nếu portal bật Prompt Caching).

| Kịch bản | Phạm vi thực nghiệm | Tổng API Calls | Tổng Tokens (Input + Output) | Thời gian chạy máy *(4 req/s/model)* | Ước tính chi phí API *(nếu trả phí)* | Đánh giá độ phù hợp |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Kịch bản A (Khuyến nghị nhất — Cân bằng Điểm & Chi phí)** | • **`mix` & `agriculture`**: Chạy **FULL 100%** (LightRAG + 3 Ablations + NaiveRAG + HyDE + RQ-RAG + **GraphRAG** + **RAPTOR** + RQ3 Benchmark + Judge 2 lượt).<br>• **`cs`**: Chạy LightRAG + Ablations + NaiveRAG/HyDE/RQ-RAG + RAPTOR *(bỏ GraphRAG nặng)*.<br>• **`legal`**: Bỏ hoặc chạy subset 15 docs *(ghi rõ giới hạn tài nguyên theo đề bài)*. | ~32,000 calls | ~125M in + ~15M out | **~2.5 – 3.5 giờ** *(tính cả độ trễ mạng + local embedding)* | **~$15 – $22 USD** *(~380k – 550k VNĐ)* | ⭐ **Tối ưu nhất**: Có đủ 3/4 domain (đặc biệt có cả `mix` nhỏ + `agriculture`/`cs` 2M+ tokens), có GraphRAG đối chứng thật, trọn vẹn 10/10 điểm. |
| **Kịch bản B (Gọn & Siêu tiết kiệm)** | • **`mix` & `agriculture`**: Chạy **FULL 100%** (bao gồm GraphRAG trên `mix`, tùy chọn GraphRAG trên `agriculture`, RAPTOR trên cả 2).<br>• Bỏ `cs` & `legal` (giải thích do giới hạn budget & thời gian). | ~18,000 calls | ~55M in + ~7M out *(nếu GraphRAG chỉ chạy trên `mix`)* | **~1.5 – 2.0 giờ** | **~$7 – $10 USD** *(~180k – 260k VNĐ)* | ✅ Rất an toàn nếu ngân sách hạn hẹp hoặc thời gian gấp. |
| **Kịch bản C (Full 100% cả 4 tập kể cả Legal GraphRAG)** | • Chạy toàn bộ 4 tập `mix`, `agriculture`, `cs`, `legal` cho mọi phương pháp kể cả GraphRAG trên `legal`. | ~75,000+ calls | ~240M in + ~28M out | **~6.5 – 8.5 giờ** | **~$35 – $45 USD** *(~900k – 1.15M VNĐ)* | ⚠️ Không khuyến khích nếu tự trả phí (riêng GraphRAG trên Legal đốt gần 40% tổng tiền & thời gian). |

---

## 6. Kiến trúc mã nguồn, Cấu trúc thư mục & Format Input/Output Data

### 6.1. Cấu trúc thư mục dự án

```text
NLP-CS221.R11/
├── .env.example                    # File mẫu cấu hình chi tiết cho Deploy Portal + Embedding
├── .env                            # (gitignored) API keys thực tế
├── .gitignore                      # Chặn .env, demoslide/, .venv/, workspaces/, data/raw/*.jsonl
├── README.md                       # Hướng dẫn cực chi tiết: link, setup Win/Linux, I/O format, lệnh chạy
├── requirements.txt                # Thư viện Python kèm phiên bản & ghi chú
├── docs/
│   ├── 2025.findings-emnlp.568.pdf # Paper gốc EMNLP 2025 Findings
│   └── PROJECT_PLAN.md             # File kế hoạch chi tiết này
├── third_party/
│   ├── LightRAG/                   # Clone từ https://github.com/HKUDS/LightRAG (đã xóa .git)
│   └── raptor/                     # Clone từ https://github.com/parthsarthi03/raptor (đã xóa .git)
├── data/
│   ├── raw/                        # mix.jsonl, agriculture.jsonl, cs.jsonl, legal.jsonl
│   ├── unique_contexts/            # *_unique_contexts.json
│   └── questions/                  # *_questions.txt (125 câu hỏi / tập)
├── workspaces/                     # (gitignored) Kho index LightRAG, GraphRAG, RAPTOR (.graphml, vdb, .pkl)
├── src/
│   ├── config.py                   # Load .env, DeepSeek/GLM clients, EmbeddingFunc, Async Rate Limiter
│   ├── metrics_tracker.py          # Đếm token, API calls, latency & dung lượng đĩa (Table 3, 5, 6, 7)
│   ├── download_data.py            # Tải UltraDomain tự động từ HuggingFace
│   ├── step0_extract_contexts.py   # .jsonl -> *_unique_contexts.json
│   ├── step1_index_lightrag.py     # Index LightRAG + xuất thống kê đồ thị (nodes/edges)
│   ├── step2_generate_queries.py   # Sinh 125 câu hỏi bằng DeepSeek (Figure 4 prompt)
│   ├── step3_query_lightrag.py     # Chạy hybrid, local (-High), global (-Low), naive, no_origin (-Origin)
│   ├── baselines/
│   │   ├── hyde_rag.py             # HyDE dùng chung DeepSeek + LightRAG chunks VDB
│   │   ├── rq_rag.py               # RQ-RAG (Rewrite/Decompose/Disambiguate) dùng chung VDB
│   │   └── graphrag_runner.py      # Wrapper cấu hình & chạy Microsoft GraphRAG với Deploy Portal
│   ├── extension/
│   │   └── raptor_runner.py        # Adapter chạy repo gốc RAPTOR (ICLR 2024) với DeepSeek + Embedding
│   ├── benchmark_rq3.py            # Tái hiện Table 3, 5, 6, 7 (Incremental Insertion, Query Time, Storage)
│   ├── eval_llm_judge.py           # LLM-as-a-Judge async (GLM-5.3-flash) + Position Swap + Win Rate %
│   └── plot_results.py             # Sinh biểu đồ PNG/PDF sắc nét cho slide thuyết trình
├── outputs/
│   ├── answers/                    # <dataset>_<method>.json
│   ├── eval/                       # eval_<dataset>_<m1>_vs_<m2>.jsonl + summary_tables.csv/.md
│   ├── benchmarks/                 # rq3_metrics.json (Table 3, 5, 6, 7)
│   └── figures/                    # Biểu đồ xuất từ plot_results.py
└── demoslide/                      # (gitignored!) Bộ slide LaTeX 15 phút
    ├── extract_paper_figs.py       # Cắt Figure 1 (tr.4), Figure 2 (tr.12) từ PDF paper
    ├── figures/                    # Ảnh paper + biểu đồ thực nghiệm
    └── slides.tex                  # File LaTeX Beamer gồm Slide Content + Speaker Script chi tiết
```

### 6.2. Quy chuẩn Format Input / Output Data (sẽ mô tả chi tiết kèm ví dụ trong `README.md`)

1. **Raw Input (`data/raw/<dataset>.jsonl`)**: Mỗi dòng là 1 JSON object chứa trường `"context"` (văn bản dài của tài liệu/sách giáo khoa):
   ```json
   {"_id": "...", "context": "Full textbook or document content...", "input": "...", "answers": [...]}
   ```
2. **Unique Contexts (`data/unique_contexts/<dataset>_unique_contexts.json`)**: Mảng JSON các chuỗi văn bản duy nhất sau khi khử trùng lặp ở Step 0:
   ```json
   ["Document 1 full text...", "Document 2 full text..."]
   ```
3. **Generated Questions (`data/questions/<dataset>_questions.txt`)**: Định dạng phân cấp 5 Users × 5 Tasks × 5 Questions = 125 câu hỏi:
   ```text
   - User 1: [Role description]
       - Task 1: [Task description]
           - Question 1: ...
   ```
4. **Indexed Workspace (`workspaces/lightrag_<dataset>/`)**:
   - `graph_chunk_entity_relation.graphml` (Knowledge Graph NetworkX)
   - `vdb_chunks.json`, `vdb_entities.json`, `vdb_relationships.json` (NanoVectorDB)
   - `kv_store_full_docs.json`, `kv_store_text_chunks.json`, `kv_store_llm_response_cache.json`
5. **RAG Answers Output (`outputs/answers/<dataset>_<method>.json`)**:
   ```json
   [
     {
       "query_id": 1,
       "query": "How do...",
       "result": "Detailed answer generated by LLM...",
       "latency_sec": 8.42,
       "prompt_tokens": 4120,
       "completion_tokens": 580,
       "api_calls": 2
     }
   ]
   ```
6. **LLM-as-a-Judge Output (`outputs/eval/<dataset>_<m1>_vs_<m2>.jsonl`)**: Mỗi câu hỏi gồm 2 bản ghi `order="normal"` (`Answer 1 = m1, Answer 2 = m2`) và `order="swapped"` (`Answer 1 = m2, Answer 2 = m1`), JSON chứa 4 tiêu chí `Comprehensiveness`, `Diversity`, `Empowerment`, `Overall Winner` kèm `Explanation`.

---

## 7. Cấu hình `.env` chuẩn cho Deploy Portal (DeepSeek + GLM + Rate Limit)

File `.env.example` sẽ được tạo đầy đủ, an toàn (không chứa key thật), cấu trúc như sau:

```dotenv
# =====================================================================
# 1. DEPLOY PORTAL — RAG LLM (Indexing, Keyword Extraction, Generation)
# =====================================================================
RAG_LLM_BASE_URL=https://<your-deploy-portal-domain>/v1
RAG_LLM_API_KEY=your_portal_api_key_here
RAG_LLM_MODEL=deepseek-ai/deepseek-v4.1-flash-1017
# Rate limit portal: 5 req/s -> đặt 4.0 req/s & MAX_ASYNC=4 để tránh lỗi 429
RAG_LLM_RPS_LIMIT=4.0
RAG_LLM_MAX_ASYNC=4
LLM_TIMEOUT=120

# =====================================================================
# 2. DEPLOY PORTAL — INDEPENDENT LLM JUDGE (Chống Self-Preference Bias)
# =====================================================================
JUDGE_LLM_BASE_URL=https://<your-deploy-portal-domain>/v1
JUDGE_LLM_API_KEY=your_portal_api_key_here
JUDGE_LLM_MODEL=zai-org/glm-5.3-flash
JUDGE_LLM_RPS_LIMIT=4.0
JUDGE_LLM_MAX_ASYNC=4

# =====================================================================
# 3. EMBEDDING MODEL CONFIGURATION
# Chọn 1 trong 2 chế độ: "local" (HuggingFace miễn phí) hoặc "api" (nếu portal có /v1/embeddings)
# =====================================================================
EMBEDDING_PROVIDER=local
# Nếu có GPU: dùng BAAI/bge-m3 (dim=1024) | Nếu chỉ CPU: dùng BAAI/bge-small-en-v1.5 (dim=384)
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
EMBEDDING_DIM=384
EMBEDDING_DEVICE=auto
EMBEDDING_BATCH_SIZE=32

# Chỉ dùng nếu EMBEDDING_PROVIDER=api
EMBEDDING_API_BASE_URL=https://<your-deploy-portal-domain>/v1
EMBEDDING_API_KEY=your_portal_api_key_here

# =====================================================================
# 4. PAPER HYPERPARAMETERS (EMNLP 2025 Section 9.1 — Giữ đúng chuẩn paper)
# =====================================================================
CHUNK_SIZE=1200
CHUNK_OVERLAP_TOKEN_SIZE=100
ENTITY_EXTRACT_MAX_GLEANING=1
TOP_K=60
```

---

## 8. Lộ trình triển khai từng giai đoạn & Phân công thời gian

Tổng thời gian hoàn thành toàn bộ đồ án dự kiến: **5 – 6 ngày** (có thể rút còn **3 – 4 ngày** nếu nhóm 2–3 người chia song song).

| Giai đoạn | Thời gian dự kiến | Công việc chi tiết |
| :--- | :---: | :--- |
| **Phase 1: Setup & Clone** | **0.5 ngày** | 1) Clone `HKUDS/LightRAG` & `parthsarthi03/raptor` vào `third_party/`.<br>2) Tạo `.gitignore`, `.env.example`, `.env`, `requirements.txt`.<br>3) Cài môi trường Python + chạy `src/download_data.py` tải UltraDomain.<br>4) Smoke test kết nối Deploy Portal (`deepseek-v4.1-flash-1017` & `glm-5.3-flash`) + Embedding local. |
| **Phase 2: Code & Test Pipeline 6đ** | **1.0 ngày** | 1) Hoàn thiện `src/config.py` (kèm token-bucket rate limiter 4 req/s), `metrics_tracker.py`.<br>2) Hoàn thiện `step0`, `step1`, `step2`, `step3` (đủ 4 modes + `-Origin`).<br>3) Hoàn thiện `hyde_rag.py`, `rq_rag.py`, `graphrag_runner.py`, `benchmark_rq3.py`, `eval_llm_judge.py`.<br>4) Chạy smoke test end-to-end trên 2 docs & 5 queries. |
| **Phase 3: Chạy Thực nghiệm 6đ** | **1.0 – 1.5 ngày** | Chạy toàn bộ pipeline trên Kịch bản đã chốt (ví dụ Kịch bản A: `mix` + `agriculture` full, `cs` không GraphRAG), thu thập số liệu Table 1, 2, 3, 5, 6, 7. *(Chạy tự động qua đêm hoặc từng batch có checkpoint)*. |
| **Phase 4: Extension 3đ (RAPTOR) & Phân tích 1đ** | **1.0 ngày** | 1) Chạy `src/extension/raptor_runner.py` xây cây & trả lời 125 câu hỏi trên các tập đã chọn.<br>2) Chạy `eval_llm_judge.py` đối đầu `RAPTOR vs LightRAG` và `RAPTOR vs NaiveRAG` (bằng GLM-5.3-flash + kiểm tra chéo DeepSeek Judge).<br>3) Chạy `plot_results.py` vẽ biểu đồ, rút trích Case Study & hoàn tất phân tích 4 trụ cột (1 điểm). |
| **Phase 5: `README.md` & Slide LaTeX (`demoslide/`)** | **1.0 ngày** | 1) Viết `README.md` hoàn chỉnh (Windows + Linux setup, link thư viện/data, I/O format, danh sách thiếu sót repo gốc, bảng kết quả thật).<br>2) Cắt ảnh Figure 1 & Figure 2 từ PDF paper + viết `demoslide/slides.tex` (16 slides + lời thuyết trình 15 phút).<br>3) Kiểm tra sạch `.gitignore` (chắc chắn không push `.env` và `demoslide/`). |

---

## 9. Kế hoạch Slide thuyết trình 15 phút (16 Slides LaTeX + Speaker Script)

Thư mục `demoslide/` (được thêm vào `.gitignore`) sẽ chứa:
- `demoslide/extract_paper_figs.py`: Cắt độ phân giải cao (300 DPI) các hình từ `docs/2025.findings-emnlp.568.pdf`.
- `demoslide/slides.tex`: File **LaTeX Beamer** chia rõ từng frame gồm:
  - **Phần hiển thị trên Slide** (ngắn gọn, bullet ≤ 4 dòng, biểu đồ/hình ảnh rõ ràng).
  - **Phần lời nói thuyết trình (`\note{...}` / block Speaker Script)** chi tiết từng câu chữ và mốc thời gian để nhóm đọc/luyện đúng 15 phút.

| Slide | Nội dung chính | Thời lượng | Nguồn ảnh / Bảng cụ thể |
| :-: | :--- | :---: | :--- |
| **1** | **Trang bìa:** LightRAG — Tái hiện & Mở rộng (Đồ án NLP CS221.R11) | 0.5p | Thông tin môn học & thành viên nhóm |
| **2** | **Đặt vấn đề:** Hạn chế của Flat RAG & Chi phí khổng lồ của GraphRAG | 1.0p | Sơ đồ trực quan so sánh 3 thế hệ RAG |
| **3** | **Mục tiêu LightRAG:** 3 thách thức cốt lõi *(Comprehensive, Efficient, Fast Adaptation)* | 0.5p | Sơ đồ 3 trụ cột (Section 1 & 2 paper) |
| **4** | **Kiến trúc tổng thể LightRAG** | 1.5p | **Ảnh cắt từ Paper: Figure 1 (Trang 4)** — *Graph-based Text Indexing + Dual-level Retrieval* |
| **5** | **Giai đoạn 1: Graph-based Indexing & Incremental Update** | 1.0p | Công thức Eq. (2) `Dedupe ◦ Prof(V, E)` + Hợp đồ thị $\hat{\mathcal{V}} \cup \hat{\mathcal{V}}'$ |
| **6** | **Giai đoạn 2: Dual-Level Retrieval (Low-level & High-level)** | 1.5p | **Ảnh cắt từ Paper: Figure 2 (Trang 12)** — *Ví dụ luồng Query → Keywords → Graph+Context → Answer* |
| **7** | **Phân tích Độ phức tạp & Chi phí (LightRAG vs GraphRAG)** | 1.0p | **Bảng đối chiếu từ Paper: Table 3 (Trang 7)** (610k tokens vs <100 tokens; Incremental Update) |
| **8** | **Thiết lập thực nghiệm nhóm & Lỗ hổng Repo gốc `HKUDS/LightRAG`** | 1.0p | Bảng so sánh setup Paper (GPT-4o-mini) vs Nhóm (DeepSeek-v4.1-flash + GLM-5.3-flash Judge + Local Embed) & những phần tự code |
| **9** | **Thực nghiệm 1 (RQ1 & RQ2):** So sánh Baselines & Ablation Studies | 1.5p | **Biểu đồ/Bảng tổng hợp Table 1 & Table 2** (Paper gốc vs Thực nghiệm nhóm DeepSeek) |
| **10** | **Thực nghiệm 2 (RQ3):** Thời gian Indexing, Query & Dung lượng lưu trữ | 1.0p | **Biểu đồ/Bảng tái hiện Table 5, 6, 7** (Insertion Time, Avg Query Time, Storage MB) |
| **11** | **Phần Mở rộng (3 điểm):** RAPTOR (ICLR 2024) — Tree-based Hierarchical RAG | 1.0p | Sơ đồ kiến trúc cây phân cụm đệ quy (UMAP+GMM+Summary) đặt cạnh Knowledge Graph của LightRAG |
| **12** | **Kết quả Mở rộng:** Đối đầu trực tiếp **RAPTOR vs LightRAG** | 1.0p | Biểu đồ Win Rate 4 tiêu chí (Comprehensiveness, Diversity, Empowerment, Overall) + So sánh Latency/Tokens |
| **13** | **Phân tích Chuyên sâu 1 (1 điểm):** Giải mã sự khác biệt (Kiến trúc + LLM/Embedding) | 1.0p | Bảng phân rã theo loại câu hỏi (Specific vs Abstract), tác động của DeepSeek/Local Embedding & GLM Judge |
| **14** | **Phân tích Chuyên sâu 2 (1 điểm):** Case Study Thắng / Thua & Error Analysis | 1.0p | 2 ví dụ thực tế (1 câu LightRAG thắng RAPTOR, 1 câu RAPTOR/Baseline thắng LightRAG) |
| **15** | **Hạn chế & Hướng phát triển** | 0.5p | Multimodal, Time-awareness, Hybrid Tree+Graph, Reranker |
| **16** | **Kết luận & Q&A** | 0.5p | Tóm tắt 3 đóng góp chính + Cảm ơn giảng viên |
| **Tổng** | **16 Slides** *(≤ 20 slides; 2 slide Thực nghiệm + 2 slide Phân tích)* | **15.0p** | Đạt trọn bộ yêu cầu trình bày |

---

## 10. Kế hoạch kiểm thử (Verification Plan)

1. **API & Rate Limiter Test:** Kiểm tra gửi 20 concurrent requests vào `deepseek-ai/deepseek-v4.1-flash-1017` và `zai-org/glm-5.3-flash` đảm bảo Rate Limiter giữ nhịp ≤ 4.0 req/s và **0 lỗi 429**.
2. **End-to-End Smoke Test (tốn < 50 API calls):** Chạy toàn bộ chuỗi `Step 0 → Step 1 → Step 2 (5 queries) → Step 3 (hybrid/local/global/naive/no_origin) → HyDE → RQ-RAG → RAPTOR → Eval Judge (with Position Swap) → Plot` trên 2 tài liệu mẫu trước khi chạy full dataset.
3. **Git & Deliverable Hygiene Check:**
   - Chạy `git status` xác nhận `.env`, `demoslide/`, `workspaces/`, `data/raw/*.jsonl` đều được ignore chính xác.
   - Kiểm tra `README.md` đầy đủ lệnh copy-paste chạy được trên cả **Windows PowerShell** và **Linux Bash**.
   - Kiểm tra cú pháp `demoslide/slides.tex` sạch lỗi, sẵn sàng biên dịch PDF trên Overleaf hoặc TeXLive.
