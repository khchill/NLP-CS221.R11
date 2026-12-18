# NLP-CS221.R11 — Tái hiện, Mở rộng & Phân tích Bài báo LightRAG (EMNLP 2025 Findings)

[![Repository](https://img.shields.io/badge/GitHub-NLP--CS221.R11-181717)](https://github.com/khchill/NLP-CS221.R11)
[![Paper](https://img.shields.io/badge/EMNLP_2025_Findings-LightRAG-blue)](docs/2025.findings-emnlp.568.pdf)
[![Upstream](https://img.shields.io/badge/GitHub-HKUDS%2FLightRAG-black)](https://github.com/HKUDS/LightRAG)
[![Extension](https://img.shields.io/badge/Extension-RAPTOR_(ICLR_2024)-orange)](https://github.com/parthsarthi03/raptor)
[![Dataset](https://img.shields.io/badge/Dataset-UltraDomain-yellow)](https://huggingface.co/datasets/TommyChien/UltraDomain)

> **Bài báo gốc:** *LightRAG: Simple and Fast Retrieval-Augmented Generation* — Zirui Guo, Lianghao Xia, Yanhua Yu, Tu Ao, Chao Huang (*Findings of the Association for Computational Linguistics: EMNLP 2025*, pp. 10746–10761).

### Thông tin Thực hiện
- **Đơn vị:** Trường Đại học Công nghệ Thông tin — Đại học Quốc gia TP. Hồ Chí Minh (UIT — VNU-HCM)
- **Môn học:** Xử lý Ngôn ngữ Tự nhiên (`CS221.R11`)
- **Mã nguồn (GitHub):** https://github.com/khchill/NLP-CS221.R11

| STT | Họ và tên | MSSV |
| :-: | :--- | :---: |
| 1 | Nguyễn Khánh Hưng | `24520607` |
| 2 | Trần Mạnh Hùng | `24520630` |
| 3 | Huỳnh Quang Hưng | `24520591` |
| 4 | Trịnh Minh Huân | `24520582` |

---

## Mục lục
1. [Cấu trúc Đồ án (Phần 1, Phần 2 & Phần 3)](#1-cấu-trúc-đồ-án-phần-1-phần-2--phần-3)
2. [Liên kết Thư viện, Mã nguồn & Dữ liệu](#2-liên-kết-thư-viện-mã-nguồn--dữ-liệu)
3. [Những Thực nghiệm & Phương pháp Repo gốc `HKUDS/LightRAG` KHÔNG làm được](#3-những-thực-nghiệm--phương-pháp-repo-gốc-hkudslightrag-không-làm-được)
4. [Cấu trúc Thư mục Dự án](#4-cấu-trúc-thư-mục-dự-án)
5. [Hướng dẫn Cài đặt Môi trường (Windows & Linux)](#5-hướng-dẫn-cài-đặt-môi-trường-windows--linux)
6. [Cấu hình `.env` cho Deploy Portal (DeepSeek + GLM + Local BGE-M3)](#6-cấu-hình-env-cho-deploy-portal-deepseek--glm--local-bge-m3)
7. [Mô tả Chi tiết Format Input / Output Data](#7-mô-tả-chi-tiết-format-input--output-data)
8. [Hướng dẫn Chạy Thực nghiệm Từng bước (Command Line)](#8-hướng-dẫn-chạy-thực-nghiệm-từng-bước-command-line)
9. [Bảng Kết quả Đối chiếu (Paper gốc vs Thực nghiệm Nhóm)](#9-bảng-kết-quả-đối-chiếu-paper-gốc-vs-thực-nghiệm-nhóm)

---

## 1. Cấu trúc Đồ án (Phần 1, Phần 2 & Phần 3)

| Phần | Nội dung thực hiện của nhóm |
| :--- | :--- |
| **Phần 1: Giải thích & Tái hiện Paper** | Giải thích đầy đủ kiến trúc LightRAG (*Graph-based Text Indexing*, *Dual-level Retrieval*, *Incremental Update*) và tái hiện trọn vẹn thực nghiệm **RQ1** (so sánh `NaiveRAG`, `RQ-RAG`, `HyDE`, `GraphRAG`), **RQ2** (Ablation `-High`, `-Low`, `-Origin`), **RQ3** (Token/API calls, Insertion Time, Query Latency, Storage MB) trên 2 tập UltraDomain (**`mix`** và **`agriculture`**) dùng **DeepSeek (`deepseek-ai/deepseek-v4.1-flash-1017`)** + **Local `BAAI/bge-m3`** + **Independent Judge `zai-org/glm-5.3-flash`**. |
| **Phần 2: Mở rộng Phương pháp mới** | Tích hợp và chạy đối đầu trực tiếp với **RAPTOR** (*Sarthi et al., ICLR 2024* — *Recursive Abstractive Processing for Tree-Organized Retrieval*, **chưa từng xuất hiện trong paper LightRAG**), cùng giải quyết bài toán long-context & high-level sensemaking RAG bằng **Cây tóm tắt đệ quy (UMAP + GMM Clustering + Summary Tree)** thay vì Đồ thị tri thức. |
| **Phần 3: Phân tích Chuyên sâu** | Phân tích định lượng & định tính nguyên nhân gây khác biệt kết quả giữa: (i) **Tree-based RAG (RAPTOR) vs. Graph-based RAG (LightRAG)** (mất mát chi tiết khi tóm tắt đệ quy, Specific vs Abstract queries, chi phí Incremental Update); (ii) **Backbone `deepseek-v4.1-flash` + `BAAI/bge-m3` + `glm-5.3-flash` Judge** so với **`gpt-4o-mini` + `text-embedding-3-small`** của paper gốc; (iii) Case Study thắng/thua & Position Bias. |

---

## 2. Liên kết Thư viện, Mã nguồn & Dữ liệu

### 2.1. Dữ liệu (Datasets)
| Tên dữ liệu | Nguồn tải trực tiếp | Thông số thực tế (khớp Paper Table 4) |
| :--- | :--- | :--- |
| **UltraDomain Benchmark** *(Qian et al., 2024)* | https://huggingface.co/datasets/TommyChien/UltraDomain | Kho 428 sách giáo khoa đại học thuộc 18 lĩnh vực |
| `mix.jsonl` | https://huggingface.co/datasets/TommyChien/UltraDomain/resolve/main/mix.jsonl | 5.48 MB, 130 dòng → **61 tài liệu duy nhất** (~619,009 tokens) |
| `agriculture.jsonl` | https://huggingface.co/datasets/TommyChien/UltraDomain/resolve/main/agriculture.jsonl | 66.79 MB, 100 dòng → **12 tài liệu duy nhất** (~2,017,886 tokens) |
| `cs.jsonl`, `legal.jsonl` *(tùy chọn)* | https://huggingface.co/datasets/TommyChien/UltraDomain/tree/main | `cs`: 10 docs (~2.31M tokens); `legal`: 94 docs (~5.08M tokens — chi phí cao với GraphRAG) |

### 2.2. Mã nguồn & Thư viện Chính
| Thành phần | Liên kết chính thức | Vai trò trong đồ án |
| :--- | :--- | :--- |
| **LightRAG** *(Guo et al., EMNLP 2025)* | https://github.com/HKUDS/LightRAG | Clone vào `third_party/LightRAG`, cài editable (`pip install -e`) |
| **RAPTOR** *(Sarthi et al., ICLR 2024)* | https://github.com/parthsarthi03/raptor | Clone vào `third_party/raptor` — **Phần 2: Mở rộng Phương pháp mới** |
| **Microsoft GraphRAG** *(Edge et al., 2024)* | https://github.com/microsoft/graphrag | Baseline Graph-based RAG (`pip install graphrag`) |
| **HyDE** *(Gao et al., 2022)* | https://github.com/texttron/hyde | Tham khảo prompt gốc; cài đặt sạch trên cùng VDB trong `src/baselines/hyde_rag.py` |
| **RQ-RAG** *(Chan et al., 2024)* | https://github.com/chanchimin/RQ-RAG | Tham khảo cơ chế Rewrite/Decompose/Disambiguate trong `src/baselines/rq_rag.py` |
| **BAAI/bge-m3** *(Embedding Model)* | https://huggingface.co/BAAI/bge-m3 | Embedding 1024-dim (context 8192 tokens) chạy local GPU/CPU theo khuyến nghị chính thức của `HKUDS/LightRAG` |
| **OpenAI Python SDK** | https://github.com/openai/openai-python | Giao tiếp OpenAI-compatible API tới Deploy Portal (DeepSeek & GLM) |
| **NanoVectorDB / NetworkX** | https://github.com/gusye1234/nano-vectordb • https://networkx.org | Vector Store & Knowledge Graph storage mặc định của LightRAG |
| **Sentence-Transformers / PyTorch** | https://www.sbert.net • https://pytorch.org | Chạy local embedding `BAAI/bge-m3` trên GPU (RTX 3070) hoặc CPU |
| **UMAP-Learn & Scikit-Learn** | https://umap-learn.readthedocs.io • https://scikit-learn.org | Giảm chiều & phân cụm GMM dựng cây đệ quy trong RAPTOR |

---

## 3. Những Thực nghiệm & Phương pháp Repo gốc `HKUDS/LightRAG` KHÔNG làm được

Qua kiểm tra trực tiếp mã nguồn `third_party/LightRAG` (bao gồm `reproduce/Step_0..3.py`, `reproduce/batch_eval.py`, `docs/Reproduce.md`), repo chính thức **thiếu hoặc không hỗ trợ** tới **9 hạng mục quan trọng** so với bài báo EMNLP 2025. Nhóm đã tự xây dựng bổ sung toàn bộ trong thư mục `src/`:

| # | Thực nghiệm / Phương pháp trong Paper | Hạn chế của repo gốc `HKUDS/LightRAG` | Giải pháp bổ sung (`src/`) |
| :-: | :--- | :--- | :--- |
| 1 | **Baseline RQ-RAG** *(Table 1)* | **Không có mã nguồn** (repo gốc `chanchimin/RQ-RAG` dùng checkpoint fine-tuned `Llama-2-7B` cần ≥16GB VRAM, không đồng nhất LLM backbone). | Triển khai `src/baselines/rq_rag.py`: Query Rewriting, Decomposition, Disambiguation bằng DeepSeek kết hợp Reciprocal Rank Fusion trên cùng `NanoVectorDB`. |
| 2 | **Baseline HyDE** *(Table 1)* | **Không có mã nguồn** (repo gốc `texttron/hyde` dùng Pyserini/Java và `text-davinci-003` đã ngừng hỗ trợ). | Triển khai `src/baselines/hyde_rag.py`: sinh tài liệu giả định bằng DeepSeek, mã hóa `BAAI/bge-m3` và truy xuất top-k trên cùng `NanoVectorDB`. |
| 3 | **Baseline GraphRAG** *(Table 1, 3, 5–7)* | **Không có mã nguồn hoặc cấu hình** tích hợp Microsoft GraphRAG. | Triển khai `src/baselines/graphrag_runner.py` cùng `src/local_embed_server.py` (FastAPI `/v1/embeddings`) để dùng chung DeepSeek và `BAAI/bge-m3`. |
| 4 | **Ablation `-Origin`** *(Table 2)* | **Không có tham số/chế độ sẵn** trong `QueryParam` để loại bỏ original text chunks khỏi ngữ cảnh. | Bổ sung chế độ `--modes no_origin` trong `src/step3_query_lightrag.py`: gọi `only_need_context=True`, lọc bỏ phần `Sources`/`Document Chunks`, chỉ giữ Entities và Relations. |
| 5 | **Lệch chế độ truy vấn mặc định** | **Thay đổi mặc định** sang `mode="mix"` (kết hợp vector chunk và reranker), khác với `mode="hybrid"` trong bài báo gốc. | Cố định `mode="hybrid"` cho Full LightRAG, `local` cho `-High`, `global` cho `-Low`, `naive` cho NaiveRAG. |
| 6 | **Deploy Portal DeepSeek/GLM + Giới hạn 5 req/s + Tách Embedding** | `reproduce/Step_1..3.py` cố định OpenAI (`gpt-4o-mini`, `gpt-4o`, `text-embedding-3-small`), thiếu rate limiter; DeepSeek/GLM không cung cấp `/v1/embeddings`. | Xây dựng `src/config.py` tích hợp `AsyncRateLimiter` và `SyncRateLimiter` giữ nhịp `<= 4.0 req/s` (tránh HTTP 429) kết hợp Local GPU `BAAI/bge-m3`. |
| 7 | **LLM-as-a-Judge + Position Swapping** *(Sec 9.1, Fig 6)* | `reproduce/batch_eval.py` phụ thuộc **OpenAI Batch API (`/v1/batches`)** không khả dụng trên Deploy Portal; thiếu hoán đổi vị trí (Answer 1 ↔ Answer 2) và tổng hợp Win Rate %; `docs/Reproduce.md` thiếu trường `"Diversity"`. | Xây dựng `src/eval_llm_judge.py`: bộ đánh giá bất đồng bộ dùng **Independent Judge `zai-org/glm-5.3-flash`** (khử Self-Preference Bias), chấm 2 lượt hoán đổi vị trí, đo Position Consistency %, hỗ trợ checkpoint JSONL và xuất CSV/MD. |
| 8 | **Đo Token & API Calls (Retrieval & Incremental Update)** *(Table 3)* | **Không có script thống kê** trong repo gốc. | Xây dựng `src/metrics_tracker.py` tự động ghi nhận `prompt_tokens`, `completion_tokens`, `api_calls`, `elapsed_sec` cho từng giai đoạn. |
| 9 | **Đo Insertion Time, Query Time, Storage MB** *(Tables 5, 6, 7)* | **Không có script benchmark** trong repo gốc. | Xây dựng `src/benchmark_rq3.py` đo chèn tăng dần 5 tài liệu cùng dung lượng đĩa (MB) và `src/plot_results.py` vẽ biểu đồ tự động. |

---

## 4. Cấu trúc Thư mục Dự án

```text
NLP-CS221.R11/
├── .env.example                    # Mẫu cấu hình môi trường (commit lên Git)
├── .env                            # (gitignored) Chứa API key thật của Deploy Portal
├── .gitignore                      # Loại trừ .env, .venv/, workspaces/, data/raw/*.jsonl
├── README.md                       # Tài liệu kỹ thuật đầy đủ (file này)
├── requirements.txt                # Danh sách thư viện Python
├── docs/
│   ├── 2025.findings-emnlp.568.pdf # Bài báo gốc EMNLP 2025 Findings
│   └── PROJECT_PLAN.md             # Kế hoạch chi tiết & ước lượng thời gian/chi phí API
├── third_party/
│   ├── LightRAG/                   # Mã nguồn clone từ https://github.com/HKUDS/LightRAG
│   └── raptor/                     # Mã nguồn clone từ https://github.com/parthsarthi03/raptor
├── data/
│   ├── raw/                        # (gitignored .jsonl) mix.jsonl, agriculture.jsonl
│   ├── unique_contexts/            # *_unique_contexts.json & dataset_stats.json
│   └── questions/                  # *_questions.txt (125 câu hỏi / tập)
├── workspaces/                     # (gitignored) Index LightRAG, GraphRAG, RAPTOR
├── src/
│   ├── config.py                   # Deploy Portal clients, Rate Limiter 4 req/s, BGE-M3 Embedding
│   ├── metrics_tracker.py          # Theo dõi tokens, API calls, latency, dung lượng MB
│   ├── local_embed_server.py       # Local FastAPI /v1/embeddings (BGE-M3) cho GraphRAG
│   ├── download_data.py            # Tải dữ liệu UltraDomain từ HuggingFace
│   ├── step0_extract_contexts.py   # Bước 0: .jsonl -> *_unique_contexts.json
│   ├── step1_index_lightrag.py     # Bước 1: Index LightRAG + thống kê đồ thị
│   ├── step2_generate_queries.py   # Bước 2: Sinh 125 câu hỏi (5 users x 5 tasks x 5 questions)
│   ├── step3_query_lightrag.py     # Bước 3: Query hybrid, local (-High), global (-Low), naive, no_origin (-Origin)
│   ├── baselines/
│   │   ├── chunk_store.py          # Shared 1200-token chunk vector index cho HyDE & RQ-RAG
│   │   ├── hyde_rag.py             # Baseline HyDE (Gao et al., 2022)
│   │   ├── rq_rag.py               # Baseline RQ-RAG (Chan et al., 2024)
│   │   └── graphrag_runner.py      # Baseline Microsoft GraphRAG (Edge et al., 2024)
│   ├── extension/
│   │   └── raptor_runner.py        # Phần 2 (Mở rộng): RAPTOR (ICLR 2024) dùng repo gốc third_party/raptor
│   ├── benchmark_rq3.py            # Benchmark Table 5, 6, 7 (Incremental Insertion & Storage MB)
│   ├── eval_llm_judge.py           # Independent GLM Judge + Position Swapping + Win Rate %
│   ├── run_all_eval.py             # Chạy trọn bộ 9 cặp chấm điểm cho 1 dataset
│   └── plot_results.py             # Xuất bảng tổng hợp CSV/MD và vẽ biểu đồ PNG
└── outputs/
    ├── answers/                    # Kết quả trả lời JSON của từng phương pháp
    ├── eval/                       # Kết quả chấm điểm JSONL & summary JSON/CSV/MD
    ├── benchmarks/                 # Số liệu thời gian, token, dung lượng đĩa
    └── figures/                    # Biểu đồ xuất PNG
```

---

## 5. Hướng dẫn Cài đặt Môi trường (Windows & Linux)

**Yêu cầu hệ thống:**
- **Python:** `3.10` – `3.12` *(khuyến nghị `3.12`)*
- **Git** và **curl** *(đã có sẵn trên Windows 10/11 & Ubuntu/Linux)*
- **Phần cứng khuyến nghị:** GPU NVIDIA ≥ 6 GB VRAM (ví dụ RTX 3070 8 GB chạy `BAAI/bge-m3` FP16 tốn ~2.2 GB VRAM) và ≥ 16 GB RAM. *(Máy chỉ có CPU vẫn chạy bình thường bằng cách đổi `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`, `EMBEDDING_DIM=384` trong `.env`)*.

### 5.1. Cài đặt trên Linux (Ubuntu / Debian / WSL2 — Bash)

```bash
# 1. Clone repo dự án (nếu chưa có)
git clone https://github.com/khchill/NLP-CS221.R11.git
cd NLP-CS221.R11

# 2. Tạo và kích hoạt môi trường ảo Python
python3 -m venv .venv
source .venv/bin/activate

# 3. Nâng cấp pip
python -m pip install --upgrade pip wheel setuptools

# 4. Cài PyTorch hỗ trợ CUDA (bỏ qua bước này nếu chỉ chạy CPU)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 5. Cài đặt toàn bộ thư viện của dự án
pip install -r requirements.txt

# 6. Cài LightRAG từ mã nguồn đã clone ở chế độ editable
pip install -e ./third_party/LightRAG

# 7. (Tùy chọn cho Baseline Microsoft GraphRAG)
# Khuyến nghị cài graphrag ở 1 venv riêng nếu có xung đột phiên bản thư viện:
python3 -m venv .venv_graphrag
source .venv_graphrag/bin/activate
pip install graphrag
deactivate
source .venv/bin/activate

# 8. Tạo file .env từ mẫu và điền API Key Deploy Portal
cp .env.example .env
nano .env
```

### 5.2. Cài đặt trên Windows (PowerShell)

> **Lưu ý trên Windows PowerShell:** Nếu gặp lỗi *ExecutionPolicy* khi kích hoạt `.venv`, chạy 1 lần duy nhất lệnh:  
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

```powershell
# 1. Clone repo dự án
git clone https://github.com/khchill/NLP-CS221.R11.git
cd NLP-CS221.R11

# 2. Tạo và kích hoạt môi trường ảo Python
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
# (Nếu dùng Command Prompt - CMD thì gõ: .\.venv\Scripts\activate.bat)

# 3. Nâng cấp pip
python -m pip install --upgrade pip wheel setuptools

# 4. Cài PyTorch hỗ trợ CUDA (bỏ qua nếu chỉ chạy CPU)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 5. Cài đặt toàn bộ thư viện của dự án
pip install -r requirements.txt

# 6. Cài LightRAG từ mã nguồn đã clone ở chế độ editable
pip install -e .\third_party\LightRAG

# 7. (Tùy chọn cho Baseline Microsoft GraphRAG - tạo venv riêng để tránh xung đột)
py -3.12 -m venv .venv_graphrag
.\.venv_graphrag\Scripts\Activate.ps1
pip install graphrag
deactivate
.\.venv\Scripts\Activate.ps1

# 8. Tạo file .env từ mẫu và mở chỉnh sửa API Key
Copy-Item .env.example .env
notepad .env
```

### 5.3. Kiểm tra nhanh môi trường sau khi cài

```bash
# Chạy trên cả Linux & Windows (đảm bảo đã kích hoạt .venv)
python -c "import torch, lightrag, sentence_transformers, umap; print('CUDA:', torch.cuda.is_available(), '| OK!')"
```

---

## 6. Cấu hình `.env` cho Deploy Portal (DeepSeek + GLM + Local BGE-M3)

Mở file `.env` và điền đúng `BASE_URL` cùng `API_KEY` của Deploy Portal:

```dotenv
# 1. RAG LLM (DeepSeek — giới hạn portal 5 req/s -> đặt 4.0 req/s an toàn)
RAG_LLM_BASE_URL=https://<your-deploy-portal>/v1
RAG_LLM_API_KEY=sk-...
RAG_LLM_MODEL=deepseek-ai/deepseek-v4.1-flash-1017
RAG_LLM_RPS_LIMIT=4.0
RAG_LLM_MAX_ASYNC=4

# 2. Independent LLM Judge (GLM — khử Self-Preference Bias & chạy song song 4.0 req/s)
JUDGE_LLM_BASE_URL=https://<your-deploy-portal>/v1
JUDGE_LLM_API_KEY=sk-...
JUDGE_LLM_MODEL=zai-org/glm-5.3-flash
JUDGE_LLM_RPS_LIMIT=4.0
JUDGE_LLM_MAX_ASYNC=4

# 3. Embedding Model (Local GPU — hoặc đổi EMBEDDING_PROVIDER=api nếu portal có /v1/embeddings)
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DIM=1024
EMBEDDING_DEVICE=auto
EMBEDDING_FP16=true

# 4. Paper Hyperparameters (EMNLP 2025 Section 9.1)
CHUNK_SIZE=1200
CHUNK_OVERLAP_TOKEN_SIZE=100
ENTITY_EXTRACT_MAX_GLEANING=1
```

> **Lưu ý quan trọng:** Không thay đổi `EMBEDDING_MODEL` giữa bước Indexing và bước Querying. Nếu đổi model (ví dụ từ `BAAI/bge-m3` 1024-dim sang `BAAI/bge-small-en-v1.5` 384-dim), bắt buộc xóa thư mục `workspaces/` và index lại từ đầu.

---

## 7. Mô tả Chi tiết Format Input / Output Data

### 7.1. Raw Dataset Input — `data/raw/<dataset>.jsonl`
Định dạng **JSON Lines** (mỗi dòng là 1 JSON object chứa đoạn văn bản gốc trong trường `context`):
```json
{
  "_id": "2c8b9e...",
  "context": "CHAPTER 1. BEEKEEPING PRACTICES ... (toàn văn sách giáo khoa/tài liệu)",
  "input": "Sample original question...",
  "answers": ["Sample answer..."]
}
```

### 7.2. Unique Contexts (Output của Step 0 / Input của Step 1 & 2) — `data/unique_contexts/<dataset>_unique_contexts.json`
Định dạng **JSON Array of Strings** chứa danh sách các tài liệu đã khử trùng lặp:
```json
[
  "Full text of unique document 1...",
  "Full text of unique document 2..."
]
```
Kèm file thống kê `data/unique_contexts/dataset_stats.json`:
```json
{
  "agriculture": { "raw_rows": 100, "unique_docs": 12, "approx_words": 1446814 },
  "mix":         { "raw_rows": 130, "unique_docs": 61, "approx_words": 427010 }
}
```

### 7.3. Generated Queries (Output của Step 2 / Input của Step 3 & Eval) — `data/questions/<dataset>_questions.txt`
Định dạng phân cấp **5 Users × 5 Tasks × 5 Questions = 125 câu hỏi** đúng Figure 4 của bài báo:
```text
- User 1: Agricultural Extension Officer advising farmers on hive health and crop yield
    - Task 1: Diagnose systemic causes of honey bee colony collapse across regions
        - Question 1: How do pesticide exposure, parasitic mites, and habitat fragmentation interact to affect honey bee colony survival?
        - Question 2: ...
        - Question 5: ...
    - Task 2: ...
- User 5: ...
```

### 7.4. Indexed Storage — `workspaces/lightrag_<dataset>/`
Sau khi chạy Step 1, LightRAG lưu 4 nhóm storage chuẩn:
- `graph_chunk_entity_relation.graphml`: Knowledge Graph (định dạng GraphML đọc bằng NetworkX/Gephi).
- `vdb_chunks.json`, `vdb_entities.json`, `vdb_relationships.json`: Kho vector NanoVectorDB (lưu ma trận float32 mã hóa base64 + metadata).
- `kv_store_full_docs.json`, `kv_store_text_chunks.json`, `kv_store_llm_response_cache.json`: Key-Value store JSON.
- `kv_store_doc_status.json`: Trạng thái tài liệu đã nạp.

### 7.5. RAG Answers Output — `outputs/answers/<dataset>_<method>.json`
Mọi phương pháp (`lightrag_hybrid`, `lightrag_local`, `lightrag_global`, `lightrag_no_origin`, `naive`, `hyde`, `rq_rag`, `graphrag`, `raptor`) đều xuất ra **cùng 1 chuẩn JSON thống nhất**:
```json
[
  {
    "query_id": 1,
    "query": "How do pesticide exposure, parasitic mites...",
    "result": "## Systemic Factors in Colony Collapse\n...",
    "mode": "hybrid",
    "latency_sec": 7.84,
    "prompt_tokens": 4210,
    "completion_tokens": 615,
    "api_calls": 2,
    "error": null
  }
]
```

### 7.6. Evaluation Output — `outputs/eval/`
- Chi tiết từng lượt chấm (JSONL, có 2 dòng `normal` & `swapped` cho mỗi câu hỏi): `eval_<dataset>_<m1>_vs_<m2>_glm.jsonl`
  ```json
  {
    "query_id": 1,
    "order": "normal",
    "m1": "naive",
    "m2": "lightrag_hybrid",
    "judge_model": "zai-org/glm-5.3-flash",
    "winners": {
      "Comprehensiveness": "lightrag_hybrid",
      "Diversity": "lightrag_hybrid",
      "Empowerment": "lightrag_hybrid",
      "Overall Winner": "lightrag_hybrid"
    },
    "parsed": { "...": "chi tiết Winner & Explanation cho 4 tiêu chí" }
  }
  ```
- Bảng tổng hợp Win Rate %: `summary_<dataset>_<m1>_vs_<m2>_glm.json`, `all_eval_summary.csv`, `all_eval_summary.md`.

---

## 8. Hướng dẫn Chạy Thực nghiệm Từng bước (Command Line)

> **Lưu ý chung:** Mọi lệnh dưới đây chạy từ thư mục gốc `NLP-CS221.R11/` khi đã kích hoạt `.venv`. Trên Windows PowerShell thay `PYTHONPATH=.` bằng `$env:PYTHONPATH="."` trước khi chạy (hoặc chạy dưới dạng `python -m src.<module>` là chạy đồng nhất trên cả Windows và Linux!).

### Bước 0: Tải dữ liệu & Trích xuất Unique Contexts
```bash
# Tải mix.jsonl (5.5 MB) và agriculture.jsonl (66.8 MB) từ HuggingFace
python -m src.download_data --datasets mix agriculture

# Trích xuất unique contexts -> data/unique_contexts/*_unique_contexts.json
python -m src.step0_extract_contexts
```

### Bước 0.5 (Khuyến nghị): Smoke Test nhanh trên 2 tài liệu & 5 câu hỏi (~3 phút)
Kiểm tra kết nối Deploy Portal, rate limiter 4 req/s và GPU `BAAI/bge-m3` trước khi chạy full:
```bash
python -m src.step1_index_lightrag --dataset mix --limit 2 --working_dir workspaces/smoke_mix
python -m src.step2_generate_queries --dataset mix --num_users 1 --num_tasks 1 --num_questions 5
python -m src.step3_query_lightrag --dataset mix --modes hybrid local global naive no_origin --limit 5 --working_dir workspaces/smoke_mix
```

### Bước 1: Chạy Phần 1 — Tái hiện LightRAG & Ablations (RQ1, RQ2)
Thay `--dataset mix` bằng `--dataset agriculture` cho tập thứ 2:
```bash
# 1.1. Indexing LightRAG (lưu đồ thị + đo thời gian, token & dung lượng MB)
python -m src.step1_index_lightrag --dataset mix
python -m src.step1_index_lightrag --dataset agriculture

# 1.2. Sinh đúng 125 câu hỏi (5 users x 5 tasks x 5 questions) cho mỗi tập
python -m src.step2_generate_queries --dataset mix
python -m src.step2_generate_queries --dataset agriculture

# 1.3. Truy vấn LightRAG full (hybrid), 3 Ablations (local=-High, global=-Low, no_origin=-Origin) & NaiveRAG (top_k=10 đồng nhất)
python -m src.step3_query_lightrag --dataset mix --modes hybrid local global no_origin
python -m src.step3_query_lightrag --dataset mix --modes naive --chunk_top_k 10 --tag topk10
python -m src.step3_query_lightrag --dataset agriculture --modes hybrid local global no_origin
python -m src.step3_query_lightrag --dataset agriculture --modes naive --chunk_top_k 10 --tag topk10
```

### Bước 2: Chạy các Baselines thiếu trong Repo gốc (`HyDE`, `RQ-RAG`, `Microsoft GraphRAG`)
```bash
# 2.1. HyDE & RQ-RAG (tái sử dụng cùng 1200-token chunks & BAAI/bge-m3 của LightRAG)
python -m src.baselines.hyde_rag --dataset mix
python -m src.baselines.rq_rag --dataset mix
python -m src.baselines.hyde_rag --dataset agriculture
python -m src.baselines.rq_rag --dataset agriculture

# 2.2. Microsoft GraphRAG
# Terminal 1: Khởi động Local BGE-M3 Embedding Server tại http://127.0.0.1:8001/v1/embeddings
python -m src.local_embed_server

# Terminal 2 (kích hoạt .venv_graphrag nếu cài tách riêng):
python -m src.baselines.graphrag_runner --dataset mix --action all
python -m src.baselines.graphrag_runner --dataset agriculture --action all
```

### Bước 3: Chạy Benchmark RQ3 — Thời gian chèn tăng dần & Dung lượng lưu trữ (Tables 3, 5, 6, 7)
```bash
python -m src.benchmark_rq3 --dataset agriculture --num_docs 5 --clean
```

### Bước 4: Chạy Phần 2 — Mở rộng với **RAPTOR** (ICLR 2024)
```bash
# Xây cây tóm tắt phân cấp (UMAP + GMM + DeepSeek Summarizer + BGE-M3) & trả lời 125 câu hỏi
python -m src.extension.raptor_runner --dataset mix --action all
python -m src.extension.raptor_runner --dataset agriculture --action all
```

### Bước 5: Chấm điểm tự động LLM-as-a-Judge (`zai-org/glm-5.3-flash`, Position Swapping 2 lượt)
```bash
# Chạy toàn bộ 9 cặp đối đầu (Table 1 + Table 2 + RAPTOR vs LightRAG) cho từng dataset
python -m src.run_all_eval --dataset mix --swap --judge glm
python -m src.run_all_eval --dataset agriculture --swap --judge glm

# (Tùy chọn cho Phần 3 Phân tích — kiểm tra Inter-Judge Agreement bằng DeepSeek Judge trên 50 câu)
python -m src.eval_llm_judge --dataset mix --m1 raptor --r1 outputs/answers/mix_raptor.json --m2 lightrag_hybrid --r2 outputs/answers/mix_lightrag_hybrid.json --swap --judge deepseek --limit 50
```

### Bước 6: Xuất Bảng tổng hợp & Vẽ Biểu đồ
```bash
python -m src.plot_results
```

---

## 9. Bảng Kết quả Đối chiếu (Paper gốc vs Thực nghiệm Nhóm)

> *Số liệu cột **Paper gốc** trích từ Table 1, 2, 5, 6, 7 của [2025.findings-emnlp.568.pdf](docs/2025.findings-emnlp.568.pdf) (`gpt-4o-mini` + `text-embedding-3-small`). Số liệu cột **Nhóm** được đo thực tế trên `deepseek-ai/deepseek-v4.1-flash-1017` + Local GPU `BAAI/bge-m3` + Independent Judge `zai-org/glm-5.3-flash` với **2-pass Position Swapping** (250 lượt chấm/cặp), `UNIFIED_RAG_SYSTEM_PROMPT` đồng nhất cho mọi phương pháp và **cùng mức `top_k=10`** cho toàn bộ các baseline dựa trên chunk (`NaiveRAG`, `RQ-RAG`, `HyDE`, `RAPTOR`).*

### 9.1. Table 1 — Overall Win Rate (%) của Baselines vs LightRAG (`hybrid`)
| So sánh (Baseline vs LightRAG) | `mix` (Paper gốc) | `mix` (Nhóm — DeepSeek) | `agriculture` (Paper gốc) | `agriculture` (Nhóm — DeepSeek) |
| :--- | :---: | :---: | :---: | :---: |
| NaiveRAG (`top_k=10`) vs **LightRAG** | 40.0% vs **60.0%** | 47.1% vs **52.9%** *(Cons: 69.8%)* | 32.4% vs **67.6%** | 49.2% vs **50.8%** *(Cons: 76.0%)* |
| RQ-RAG vs **LightRAG** | 40.0% vs **60.0%** | 44.9% vs **55.1%** *(Cons: 81.0%)* | 32.4% vs **67.6%** | 45.2% vs **54.8%** *(Cons: 81.6%)* |
| HyDE vs **LightRAG** | 42.4% vs **57.6%** | 35.1% vs **64.9%** *(Cons: 76.6%)* | 24.8% vs **75.2%** | 41.6% vs **58.4%** *(Cons: 79.2%)* |
| GraphRAG vs **LightRAG** | **50.4%** vs 49.6% | 17.7% vs **82.3%** *(Cons: 96.0%)* | 45.2% vs **54.8%** | **62.0%** vs 38.0% *(Cons: 88.0%; Emp: **79.2%** LightRAG)* |

### 9.2. Table 2 — Ablation Studies (Overall Win Rate % so với NaiveRAG `top_k=10`)
| Biến thể LightRAG | `mix` (Paper gốc) | `mix` (Nhóm — DeepSeek) | `agriculture` (Paper gốc) | `agriculture` (Nhóm — DeepSeek) |
| :--- | :---: | :---: | :---: | :---: |
| **Full LightRAG (`hybrid`)** | **60.0%** | **52.9%** *(Comp: 54.2%)* | **67.6%** | **50.8%** *(Comp: 57.7%)* |
| `-High` (`local` only) | 57.6% | **53.9%** *(Comp: 62.5%)* | 64.8% | **56.3%** *(Comp: 60.8%)* |
| `-Low` (`global` only) | 64.8% | 33.1% *(Comp: 31.0%)* | 65.2% | **56.5%** *(Comp: 57.7%)* |
| `-Origin` (`no_origin`, bỏ chunks gốc) | 55.6% | 33.8% *(Comp: 37.9%)* | 74.4% | 38.2% *(Comp: 47.6%)* |

### 9.3. Phần 2 (Mở rộng) — **RAPTOR (ICLR 2024)** vs **LightRAG**
| Tiêu chí (Judge: `glm-5.3-flash`, 2-pass Position Swap) | `mix`: RAPTOR vs **LightRAG** | `agriculture`: RAPTOR vs **LightRAG** |
| :--- | :---: | :---: |
| **Comprehensiveness** | 32.1% vs **67.9%** | 23.6% vs **76.4%** |
| **Diversity** | 37.8% vs **62.2%** | 48.4% vs **51.6%** |
| **Empowerment** | 33.7% vs **66.3%** | 28.8% vs **71.2%** |
| **Overall Winner** | 33.3% vs **66.7%** | 28.0% vs **72.0%** |
| *Position Consistency (%)* | 81.0% *(70 thắng tuyệt đối vs 28)* | 79.2% *(77 thắng tuyệt đối vs 22)* |
| *Indexing API Calls (RAPTOR vs LightRAG)* | **130** vs 1,166 *(rẻ hơn **9.0×**)* | **377** vs 4,596 *(rẻ hơn **12.2×**)* |
| *Indexing Tokens (RAPTOR vs LightRAG)* | **0.66M** vs 7.17M *(ít hơn **10.8×**)* | **2.13M** vs 22.08M *(ít hơn **10.4×**)* |
| *Indexing Time / Storage (MB)* | **7.6m / 12.7 MB** vs 23.8m / 366.9 MB | **26.5m / 40.8 MB** vs 54.7m / 792.7 MB |
| *Avg Query Latency (s)* | **7.78 s** vs 9.53 s | **6.86 s** vs 13.92 s |

### 9.4. RQ3 — Chi phí Token Thực đo, Độ trễ Truy vấn & Chèn Tăng dần (Tables 3, 5, 6, 7)

| Phương pháp / Tập dữ liệu | Indexing API Calls | Indexing Tokens (In + Out = Tổng) | Query Tokens / câu | Avg Latency | Storage (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GraphRAG (`mix`, trong paper)** | 10,434 | 16.80M + 5.20M = **22.00M** | ~95k *(92 comm. L0)* | 26.10 s | 90.1 MB *(Parquet)* |
| **LightRAG (`mix`, paper chính)** | 1,166 | 5.16M + 2.01M = **7.17M** | **29.7k** *(hybrid)* / **14.7k** *(-Origin)* | **9.53 s** | 335.7 MB *(excl. cache)* |
| **RAPTOR (`mix`, ngoài paper)** | **130** *(rẻ 9.0×)* | 0.63M + 0.03M = **0.66M** *(ít 10.8×)* | **~10.6k** *(top_k=10)* | **7.78 s** | **12.7 MB** |
| **NaiveRAG / HyDE / RQ-RAG (`mix`)** | 0 LLM calls | **0 LLM tokens** *(chỉ embed GPU)* | 12.7k / ~13.2k / ~13.5k *(đều `top_k=10`)* | 9.77 / 15.11 / 11.09 s | *(dùng chung VDB)* |
| **GraphRAG (`agriculture`, trong paper)** | 16,007 | 27.83M + 7.65M = **35.48M** | ~75k *(60 comm. L0)* | 33.70 s | 143.4 MB *(Parquet)* |
| **LightRAG (`agriculture`)** | 4,596 | 16.49M + 5.59M = **22.08M** | **30.5k** *(hybrid)* / **14.7k** *(-Origin)* | 13.92 s | 702.2 MB *(excl. cache)* |
| **RAPTOR (`agriculture`, ngoài paper)** | **377** *(rẻ 12.2×)* | 2.03M + 0.09M = **2.13M** *(ít 10.4×)* | **~10.8k** *(top_k=10)* | **6.86 s** | **40.8 MB** |
| **NaiveRAG / HyDE / RQ-RAG (`agriculture`)** | 0 LLM calls | **0 LLM tokens** *(chỉ embed GPU)* | 13.6k *(NaiveRAG `top_k=10`)* | 9.59 / 13.77 / 10.32 s | *(dùng chung VDB)* |

- **Chèn tăng dần 5 tài liệu mới trên `agriculture` (75,000 tokens/doc — tái hiện Table 5):**
  - Doc 1: `163.3s` (163 calls, `26.6 MB`) → Doc 2: `139.0s` (149 calls, `60.1 MB`) → Doc 3: `115.3s` (147 calls, `87.3 MB`) → Doc 4: `124.9s` (154 calls, `112.2 MB`) → Doc 5: `116.8s` (162 calls, `140.7 MB`).
  - **Kết luận:** Thời gian chèn tuyến tính ổn định (`115–163s/doc`), dung lượng tăng đều tuyến tính (`+25–34 MB/doc`), hoàn toàn không bị phình to theo kích thước đồ thị tích lũy.

### 9.5. Phần 3 (Phân tích Chuyên sâu — Hoạt động Tốt/Kém ở đâu & Vì sao Khác biệt?)

| Nhóm phương pháp | Hoạt động TỐT ở đâu? | Hoạt động KHÔNG TỐT ở đâu? |
| :--- | :--- | :--- |
| **LightRAG** *(Paper chính — Dual-level Graph)* | • Câu hỏi đa thực thể, liên kết chéo nhiều tài liệu & cần **bằng chứng định lượng cụ thể** (VD: `Agriculture Q#2`, thắng tuyệt đối 77 vs 22 câu trước RAPTOR).<br>• Môi trường dữ liệu **cập nhật liên tục** (chèn 75k tokens ổn định 115–163s).<br>• Vượt toàn bộ baseline ở `top_k=10` (`52.9%–82.3%` trên `mix`, `50.8%–72.0%` trên `agri`). | • **Chi phí Indexing gấp 10.4–10.8× RAPTOR** (22.08M vs 2.13M tokens trên `agri`).<br>• **Nhạy cảm với chất lượng LLM trích xuất KG** (lỗi delimiter của `deepseek-v4.1-flash` làm nhánh thuần đồ thị `-Origin` chỉ đạt `33.8%–38.2%` so với Naive `top_k=10`).<br>• **Nhạy cảm với Prompt** (prompt từ chối quá gắt của `v1.5.9` làm từ chối 14–32 câu). |
| **GraphRAG** *(Baseline trong paper)* | • Mạnh khi kho tài liệu **đồng nhất một chuyên ngành lớn** (`agriculture`: 4,146 cộng đồng, thắng `62.0%` Overall nhờ tổng hợp đa góc nhìn rộng `Comp 67.2%`, `Div 74.0%`, độ dài TB 1,315 từ/câu). | • **Chi phí & độ trễ rất lớn:** Indexing tốn **22.00M tokens (`mix`)** và **35.48M tokens / 16,007 calls / 99.5 phút (`agri`)**; truy vấn chậm `26.10–33.70s/câu`.<br>• Yếu rõ trên tập đa lĩnh vực phân mảnh (`mix`: thua `17.7% vs 82.3%`) và thiếu hướng dẫn hành động cụ thể (**Empowerment trên `agri` thua LightRAG `20.8% vs 79.2%`**). |
| **NaiveRAG / HyDE / RQ-RAG** *(Baseline trong paper)* | • **0 LLM token khi Indexing**; khi cấp ngân sách lớn (`chunk_top_k=20` mặc định của `v1.5.9`, ~24.4–26.2k tok/câu) + `BAAI/bge-m3`, NaiveRAG thậm chí vượt nhẹ LightRAG (`52.9%–56.4%`). | • Khi cố định công bằng **`top_k=10`** (~12.7–13.6k tok/câu), cả `NaiveRAG` (`47.1%`/`49.2%`), `RQ-RAG` (`44.9%`/`45.2%`) và `HyDE` (`35.1%`/`41.6%`) đều **thua LightRAG** do thiếu liên kết đa thực thể giữa nhiều tài liệu. |
| **RAPTOR (ICLR 2024)** *(Ngoài paper — Phần 2)* | • **Tiết kiệm chi phí vượt trội:** Indexing rẻ hơn LightRAG **10.4–10.8× tokens** (0.66M / 2.13M), query nhẹ nhất (**~10.7k tok/câu**, `6.86s–7.78s`), đĩa nhẹ **20–28×**.<br>• Mạnh ở câu hỏi **tổng hợp chủ đề khái quát thuần túy** (VD: `Agriculture Q#7` & `Q#8`). | • **Nén mất mát (Lossy Compression):** Tóm tắt đệ quy 4 tầng làm rơi rớt số liệu cụ thể (Comprehensiveness thua LightRAG tới `23.6%` vs `76.4%` trên `agri`).<br>• **Khó nối thực thể nằm ở hai nhánh cụm khác nhau** và **khó cập nhật dữ liệu mới** (phải tái phân cụm UMAP/GMM). |

1. **Tổng kết nguyên nhân khác biệt so với Paper gốc:** (i) Khi đưa `NaiveRAG` về **`top_k=10`** (~12.7k–13.6k tok/câu, đồng bộ với `RQ-RAG`, `HyDE`, `RAPTOR`), **LightRAG (`hybrid`) thắng lại toàn bộ baseline dựa trên chunk trên cả `mix` (`52.9%`) và `agriculture` (`50.8%`)** — chứng minh mức lệch trước đó bắt nguồn từ việc `LightRAG v1.5.9` đặt `DEFAULT_CHUNK_TOP_K = 20` (~25k tok/câu); (ii) lỗi thiếu delimiter `COMPLETE|>` khi trích xuất KG bằng `deepseek-v4.1-flash` làm giảm điểm nhánh thuần KG (`-Origin` `33.8%–38.2%`, `-Low` trên `mix` `33.1%`); (iii) **Ablation độ nhạy prompt `v1.5.9`** (lưu tại `outputs/archive_mix_v159_default/`) chứng minh prompt từ chối mặc định của bản 2026 gây lệch nghiêm trọng (`rq_rag` thắng `96%` → đảo chiều còn `44.9%` sau khi đồng nhất `UNIFIED_RAG_SYSTEM_PROMPT`).

---

## Giấy phép & Trích dẫn
```bibtex
@inproceedings{guo2025lightrag,
  title     = {LightRAG: Simple and Fast Retrieval-Augmented Generation},
  author    = {Guo, Zirui and Xia, Lianghao and Yu, Yanhua and Ao, Tu and Huang, Chao},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2025},
  pages     = {10746--10761},
  year      = {2025}
}

@inproceedings{sarthi2024raptor,
  title     = {RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval},
  author    = {Sarthi, Parth and Abdullah, Salman and Tuli, Aditi and Khanna, Shubh and Goldie, Anna and Manning, Christopher D.},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024}
}
```
