# Duky AI RAG System

Hệ thống chatbot hỗ trợ thông tin dự án Duky AI sử dụng RAG (Retrieval-Augmented Generation) với Groq API và ChromaDB.

## 🚀 Cài đặt

1. **Clone repository:**
   ```bash
   git clone <your-repo-url>
   cd dukyai-rag
   ```

2. **Cài đặt thư viện:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Cấu hình môi trường:**
   - Copy file `.env.example` thành `.env`.
   - Nhập `GROQ_API_KEY` của bạn vào file `.env`.

## 💻 Sử dụng

Chạy chương trình chính:
```bash
python -m app.main
```

## 📂 Cấu trúc thư mục

- `app/`: Mã nguồn chính.
- `src/`: Chứa dữ liệu dataset (.jsonl).
- `chroma_db/`: Cơ sở dữ liệu Vector (tự động tạo).
