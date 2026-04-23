import os
import time
from types import SimpleNamespace
from groq import Groq
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

class DukyRAG:
    def __init__(self, api_key=None, model_name="llama-3.3-70b-versatile"):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found in environment or arguments")
        
        self.client = Groq(api_key=self.api_key)
        self.model_name = model_name
        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()

    def get_embedding(self, text):
        return self.embedding_fn([text])[0]

    def generate_answer_stream(self, question, context):
        prompt = f"""Bạn là trợ lý hỗ trợ người dùng Duky AI.
Dựa vào thông tin sau để trả lời câu hỏi. Chỉ dùng thông tin được cung cấp, không bịa thêm.

=== THÔNG TIN ===
{context}

=== CÂU HỎI ===
{question}

=== TRẢ LỜI ==="""

        stream = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "Bạn là trợ lý hỗ trợ người dùng Duky AI."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            stream=True,
        )

        for chunk in stream:
            text = ""
            if chunk.choices and chunk.choices[0].delta:
                text = chunk.choices[0].delta.content or ""
            yield SimpleNamespace(text=text)

    def call_with_retry(self, fn, *args, **kwargs):
        max_retries = 3
        for attempt in range(max_retries):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                if attempt == max_retries - 1: raise e
                print(f"⚠️ Đang thử lại... ({attempt+1}/3)")
                time.sleep(5)
