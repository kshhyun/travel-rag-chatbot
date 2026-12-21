"""
[STEP 5] RAG 핵심 로직 (수업 코드 chromaDB_RAG.py 기반)

  Retrieve : 질문 임베딩 -> ChromaDB 유사도 검색 (top-k)
  Augment  : 검색된 chunk 를 참고 문서로 프롬프트에 결합
  Generate : OpenAI 호환 API 로 답변 생성

  RAG(Retrieval-Augmented Generation) 를 쓰는 이유
    LLM 은 관세청 규정을 정확히 외우고 있지 않아 그럴듯한 틀린 답(환각)을 할 수 있다.
    그래서 질문과 관련된 공식 문서를 먼저 '찾아서(Retrieve)' 프롬프트에 '붙여 주고(Augment)'
    그 문서를 근거로 '답하게(Generate)' 한다.

app.py(Streamlit) 에서 import 해서 사용하고, 단독 실행하면 터미널에서 검색 테스트를 할 수 있습니다.
  python rag.py "양주 몇 병까지 면세야?"
  python rag.py --cat 세금·납부 "카드로 낼 수 있어?"
"""
from __future__ import annotations  # Python 3.9 에서도 'str | None' 타입 표기 허용

import sys
from pathlib import Path

# Streamlit Community Cloud(리눅스)의 sqlite3 가 오래된 경우 chromadb 가 실행되지 않으므로
# pysqlite3-binary 가 설치되어 있으면 그것으로 교체한다. (로컬 macOS/Windows 에서는 설치되지 않아 그냥 통과)
# ※ chromadb 를 import 하기 '전에' 바꿔치기해야 하므로 이 코드가 import chromadb 보다 위에 있다.
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import chromadb  # noqa: E402

# DB 를 만들 때 쓴 설정/임베딩 방식을 그대로 가져와 사용 (만들 때와 검색할 때 방식이 같아야 함)
from build_db import COLLECTION_NAME, DEFAULT_DB, DEFAULT_FOLDER, Embedder, build  # noqa: E402
from parse_pdf import CATEGORIES  # noqa: E402,F401  (app.py 의 분류 선택 목록)

# 이 파일이 있는 폴더 기준의 절대경로. 어느 폴더에서 실행하든(streamlit run, Cloud 등) 같은 DB 를 찾도록
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = str(BASE_DIR / DEFAULT_DB)          # .../airport-rag/chroma_db
DATA_DIR = str(BASE_DIR / DEFAULT_FOLDER)     # .../airport-rag/data

# 시스템 프롬프트 : LLM 의 역할과 답변 규칙. 환각을 줄이기 위해 '문서에 있는 내용만' 답하도록 지시
SYSTEM_PROMPT = (
    "당신은 대한민국 입국 여행자의 휴대품 통관(면세 범위, 반입 제한·금지 물품, 세금 납부 등)을 안내하는 도우미입니다.\n"
    "반드시 아래 [참고 문서](관세청 「여행자 휴대품 통관 길라잡이」)에 있는 내용만 근거로 답하세요.\n"
    "- 먼저 질문에 대한 결론(가능/불가능, 면세/과세, 한도 수치)을 한두 문장으로 말하고, 이어서 조건·예외를 정리하세요.\n"
    "- 금액·수량·용량 등 수치는 문서에 적힌 그대로 쓰고, 계산이 필요하면 계산 과정을 보여 주세요.\n"
    "- 답변 끝에 근거가 된 항목을 '근거: [문서ID] 질문 제목 (p.페이지)' 형식으로 적으세요.\n"
    "- 문서에서 확인되지 않는 내용은 추측하지 말고 '제공된 자료에서 확인되지 않습니다'라고 답한 뒤, "
    "관세청 고객지원센터(125) 또는 관세청 누리집(www.customs.go.kr) 확인을 안내하세요."
)


# =========================
# 1) 리소스 로딩 : 임베딩 모델 + ChromaDB 컬렉션
# =========================
def load_embedder() -> Embedder:
    """질문을 벡터로 바꿀 임베딩 모델을 불러온다 (DB 를 만들 때와 같은 모델)."""
    return Embedder()


def load_collection(embedder: Embedder | None = None):
    """컬렉션을 불러오고, 없으면(예: Streamlit Cloud 첫 실행) data/*.jsonl 로 새로 만든다."""
    client = chromadb.PersistentClient(path=DB_PATH)
    try:
        col = client.get_collection(COLLECTION_NAME)
        if col.count() > 0:            # 문서가 들어 있는 정상 컬렉션이면 그대로 사용
            return col
    except Exception:                  # 컬렉션이 없으면 예외 발생 → 아래에서 새로 생성
        pass
    # chroma_db 는 GitHub 에 올리지 않으므로, 클라우드에서는 처음 실행될 때 여기서 DB 가 만들어진다
    return build(DATA_DIR, DB_PATH, COLLECTION_NAME, text_key="text",
                 recursive=False, append=False, embedder=embedder)


# =========================
# 2) Retrieve : 질문과 비슷한 문서 찾기
# =========================
def category_filter(categories: list[str] | None) -> dict | None:
    """선택한 분류 -> ChromaDB 메타데이터 필터(where). 선택이 없으면 전체 검색(None).
    예) ["세금·납부"]                → {"category": "세금·납부"}
        ["면세 한도", "술·담배·향수"] → {"category": {"$in": ["면세 한도", "술·담배·향수"]}}  ($in = '이 중 하나')
    """
    if not categories:
        return None
    if len(categories) == 1:
        return {"category": categories[0]}
    return {"category": {"$in": list(categories)}}


def retrieve(collection, embedder: Embedder, question: str, k: int = 3,
             categories: list[str] | None = None) -> list[dict]:
    """질문을 임베딩해서 벡터가 가장 가까운 chunk k 개를 찾는다 (분류를 주면 그 분류 안에서만).
    반환 예) [{"id": ..., "content": 본문, "metadata": {...}, "distance": 0.285}, ...]  (distance 작은 순)
    """
    where = category_filter(categories)
    if where:
        # 선택한 분류 안의 chunk 수보다 많이 요청하지 않도록 조정
        # (예: '술·담배·향수'는 3개뿐인데 k=4 를 요청하는 경우 → k=3)
        k = min(k, len(collection.get(where=where, include=[])["ids"]))
        if k == 0:
            return []
    result = collection.query(
        query_embeddings=embedder.embed([question]),  # 질문 1개 → 벡터 1개 (DB 와 같은 방식으로 임베딩)
        n_results=k,                                  # 가장 가까운 k 개
        where=where,                                  # 분류 필터 (메타데이터 검색)
        include=["documents", "metadatas", "distances"],   # 본문, 메타데이터, 거리를 함께 받음
    )
    # result 의 각 값은 '질문 개수' 만큼의 이중 리스트 → 질문이 1개이므로 [0] 만 사용
    return [
        {"id": doc_id, "content": text, "metadata": meta, "distance": dist}
        for doc_id, text, meta, dist in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


# =========================
# 3) Augment : 프롬프트 구성
# =========================
def build_messages(question: str, docs: list[dict], history: list[dict] | None = None,
                   system_prompt: str = SYSTEM_PROMPT) -> list[dict]:
    """LLM 에 보낼 messages 를 만든다.
      system    : 답변 규칙 + [참고 문서] (검색된 chunk 들)
      (history) : 이전 대화 (후속 질문 "그럼 와인은?" 을 이해하기 위해)
      user      : 이번 질문
    """
    # 검색된 문서를 "### [문서ID] (p.페이지)" 머리말과 함께 이어 붙임
    # → LLM 이 답변 끝에 '근거: [II-06] ... (p.16)' 처럼 출처를 적을 수 있다
    context = "\n\n".join(
        f"### [{d['metadata'].get('record_id', d['id'])}] (p.{d['metadata'].get('page', '?')})\n{d['content']}"
        for d in docs
    )
    messages = [{"role": "system", "content": f"{system_prompt}\n\n[참고 문서]\n{context}"}]
    messages += history or []                     # 이전 대화 (후속 질문 이해용)
    messages.append({"role": "user", "content": question})
    return messages


# =========================
# 4) Generate : LLM 호출
# =========================
def generate(client, model: str, messages: list[dict], temperature: float = 0.0):
    """LLM 에 messages 를 보내 답변을 받는다.
    temperature=0 → 매번 가장 확률 높은 답을 고름 (규정 안내처럼 정확성이 중요할 때 적합)
    반환: (답변 문자열, 토큰 사용량)
    """
    resp = client.chat.completions.create(model=model, messages=messages, temperature=temperature)
    return resp.choices[0].message.content, resp.usage


# =========================
# 터미널 검색 테스트 (python rag.py ...)
#   LLM 은 부르지 않고 '검색 결과'만 보여 준다 → 청킹/임베딩이 잘 됐는지 확인하는 용도
# =========================
if __name__ == "__main__":
    emb = load_embedder()
    col = load_collection(emb)
    # 사용법: python rag.py "질문" ...            (전체 검색)
    #         python rag.py --cat 세금·납부 "질문"   (분류 필터 검색)
    args, cats = sys.argv[1:], None
    if len(args) >= 2 and args[0] == "--cat":
        cats, args = [args[1]], args[2:]
    for q in args or ["양주 몇 병까지 면세야?"]:
        print(f"\nQ: {q}" + (f"   (분류: {cats[0]})" if cats else ""))
        for d in retrieve(col, emb, q, k=3, categories=cats):
            m = d["metadata"]
            print(f"  {d['distance']:.3f}  [{m.get('record_id')}] <{m.get('category')}> {m.get('question')}")
