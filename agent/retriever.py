from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS


def setup_retriever(pdf_path: str):
    return _build_retriever(str(Path(pdf_path).resolve()))


@lru_cache(maxsize=4)
def _build_retriever(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        separators=["\n\n", "\n", "。", " ", ""],
    )
    split_documents = splitter.split_documents(documents)

    # 다운로드 받은 로컬 모델의 절대 경로를 지정합니다.
    # 예: agent/models/bge-m3 폴더에 넣었을 경우
    local_model_path = "/home/sumyeon/model/bge-m3"  # str(Path(__file__).resolve().parent / "models" / "bge-m3")
    embeddings = HuggingFaceEmbeddings(model_name=local_model_path)
    vectorstore = FAISS.from_documents(split_documents, embeddings)
    return vectorstore.as_retriever()
