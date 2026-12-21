"""
[STEP 3~4] JSONL(청크) -> 임베딩 -> ChromaDB 생성   (수업 코드 chromaDB_build.py 기반)

  - data/ 폴더의 *.jsonl 을 읽고, '한 줄(line) = 한 chunk' 로 저장합니다.
    (data/chunks.jsonl 은 parse_pdf.py 가 PDF 를 FAQ 단위로 잘라 만든 파일)
  - 임베딩: jhgan/ko-sroberta-multitask (max_length=512, mean pooling)
  - 컬렉션 이름: airport-customs-guide
  - 기본 DB 경로: ./chroma_db  (상대경로 -> 로컬/Streamlit Cloud 어디서나 동작)

  용어 정리
    - 임베딩(embedding) : 문장을 의미를 담은 숫자 벡터(여기서는 768개 숫자)로 바꾸는 것.
                          뜻이 비슷한 문장일수록 벡터끼리 가깝다.
    - 벡터 DB(ChromaDB)  : 벡터를 저장해 두고, 질문 벡터와 '가까운' 문서를 빠르게 찾아 주는 DB.
    - 컬렉션(collection) : ChromaDB 안의 테이블 같은 단위. (문서 id, 본문, 메타데이터, 벡터) 를 저장.

사용:
  python build_db.py                         # 기본값으로 생성
  python build_db.py --folder data --text-key text
  python build_db.py --append                # 기존 DB 삭제 없이 upsert

설치:
  pip install chromadb transformers torch
"""
from __future__ import annotations  # Python 3.9 에서도 'str | None' 타입 표기 허용

import argparse          # 터미널 옵션(--folder, --append 등)을 읽기 위한 표준 라이브러리
import json              # JSONL 한 줄을 파이썬 dict 로 바꿀 때 사용
import time              # 임베딩에 걸린 시간 측정
from pathlib import Path

# =========================
# 설정
# =========================
DEFAULT_FOLDER = "data"                          # chunks.jsonl 이 있는 폴더
DEFAULT_DB = "chroma_db"                         # 벡터 DB 가 저장될 폴더
COLLECTION_NAME = "airport-customs-guide"        # 컬렉션 이름 (rag.py 도 같은 이름으로 불러옴)
EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask" # 한국어 문장 임베딩 모델 (HuggingFace)
MAX_LENGTH = 512                                 # 모델이 한 번에 읽을 수 있는 최대 토큰 수
EMBED_BATCH = 32                                 # 한 번에 몇 개 chunk 씩 임베딩할지 (메모리와 속도의 균형)
# --text-key 를 주지 않을 때, 아래 키를 순서대로 찾아 본문으로 사용 (없으면 JSON 전체 문자열)
TEXT_KEYS = ("text", "content", "body", "page_content", "chunk", "조문내용", "내용", "본문")


# =========================
# 1) 임베딩 (기존 코드와 동일한 모델/방식)
# =========================
class Embedder:
    """ko-sroberta-multitask + mean pooling.
    기존 질의 코드는 텍스트를 1개씩(패딩 없이) 처리했으므로, 여기서는 배치 처리하되
    attention_mask 로 패딩을 제외하고 평균을 내서 '1개씩 처리한 결과'와 동일한 벡터가 되도록 한다.

    ★ 중요: DB 를 만들 때와 질문을 검색할 때 반드시 '같은' 임베딩 방식을 써야 한다.
      그래서 rag.py 도 이 클래스를 그대로 가져다 질문을 임베딩한다.
    """

    def __init__(self, model_name: str = EMBED_MODEL_NAME, max_length: int = MAX_LENGTH):
        # torch / transformers 는 불러오는 데 시간이 걸려서, 실제로 쓸 때(객체 생성 시) import
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.max_length = max_length
        # 토크나이저: 문장을 모델이 이해하는 토큰(숫자 ID) 으로 쪼갬
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # 모델: 토큰들을 받아 토큰별 의미 벡터를 계산 (처음 실행 시 인터넷에서 약 440MB 다운로드)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()        # 학습이 아닌 '추론' 모드 (dropout 등 끔 → 항상 같은 결과)

    def count_truncated(self, texts: list[str]) -> int:
        """max_length 를 넘어 잘리는 텍스트 개수 (청크가 너무 긴지 확인하는 용도)"""
        ids = self.tokenizer(texts, truncation=False, add_special_tokens=True)["input_ids"]
        return sum(1 for x in ids if len(x) > self.max_length)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """문장 여러 개 -> 문장 벡터 여러 개.  예) 3문장 → 768차원 벡터 3개"""
        torch = self.torch
        with torch.no_grad():    # 학습하지 않으므로 기울기(gradient) 계산 끔 → 빠르고 메모리 절약
            # 문장들을 토큰으로 변환. 길이가 다른 문장들을 한 묶음으로 처리하려고
            # 짧은 문장 뒤를 빈 토큰으로 채움(padding). 512 토큰을 넘으면 뒤를 자름(truncation).
            tok = self.tokenizer(texts, return_tensors="pt", truncation=True,
                                 padding=True, max_length=self.max_length)
            # 모델 실행 → 토큰마다 768차원 벡터가 나옴.  모양: (문장 수 B, 토큰 수 T, 768)
            hidden = self.model(**tok).last_hidden_state                 # (B, T, H)
            # attention_mask: 진짜 토큰=1, 패딩=0.  패딩은 평균에서 빼기 위해 곱해서 0 으로 만듦
            mask = tok["attention_mask"].unsqueeze(-1).to(hidden.dtype)  # (B, T, 1)
            # mean pooling: (진짜 토큰 벡터들의 합) / (진짜 토큰 개수) = 문장 전체를 대표하는 벡터 1개
            vec = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return vec.tolist()      # ChromaDB 는 파이썬 list[float] 를 받음


# =========================
# 2) JSONL 읽기 -> 라인 단위 chunk
# =========================
def read_lines(path: Path):
    """파일을 줄 단위로 읽는다 (utf-8-sig -> cp949 순으로 디코딩 시도)
    윈도우 메모장 등에서 저장한 파일은 인코딩이 다를 수 있어서 여러 방식으로 시도한다."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            return raw.decode(enc).splitlines()
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").splitlines()   # 그래도 안 되면 깨진 글자만 대체


def to_metadata(record: dict, skip_key: str | None) -> dict:
    """ChromaDB metadata 는 str/int/float/bool 만 허용 -> 나머지는 변환 또는 제외
    본문(text) 은 documents 에 따로 저장하므로 메타데이터에서는 뺀다(skip_key).
    결과 예) {"category": "술·담배·향수", "section": "Ⅱ. ...", "question": "...", "page": 16, "source": "..."}
    """
    meta = {}
    for k, v in record.items():
        if k == skip_key or v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            meta[k] = v
        else:                                   # list / dict -> JSON 문자열
            meta[k] = json.dumps(v, ensure_ascii=False)
    return meta


def extract_text(record, text_key: str | None) -> tuple[str, str | None]:
    """(본문, 본문으로 쓴 키) 반환.  이 프로젝트에서는 text_key="text" 이므로 record["text"] 를 사용"""
    if isinstance(record, dict):
        keys = (text_key,) if text_key else TEXT_KEYS
        for k in keys:
            v = record.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip(), k
        return json.dumps(record, ensure_ascii=False), None
    if isinstance(record, str):
        return record.strip(), None
    return json.dumps(record, ensure_ascii=False), None


def load_chunks(folder: Path, recursive: bool, text_key: str | None):
    """폴더의 모든 jsonl -> [(id, text, metadata), ...]"""
    pattern = "**/*.jsonl" if recursive else "*.jsonl"     # 하위 폴더까지 찾을지 여부
    files = sorted(folder.glob(pattern))
    chunks, bad_lines, empty_lines = [], 0, 0
    used_keys = set()

    for fp in files:
        rel = str(fp.relative_to(folder)).replace("\\", "/")   # 예) "chunks.jsonl"
        n_before = len(chunks)
        for lineno, line in enumerate(read_lines(fp), start=1):
            line = line.strip()
            if not line:
                empty_lines += 1
                continue
            try:
                record = json.loads(line)          # JSON 문자열 한 줄 → 파이썬 dict
            except json.JSONDecodeError:
                bad_lines += 1
                print(f"  [경고] JSON 오류 건너뜀: {rel}:{lineno}")
                continue

            text, used = extract_text(record, text_key)
            if not text:
                empty_lines += 1
                continue
            used_keys.add(used)

            meta = to_metadata(record, used) if isinstance(record, dict) else {}
            # 원본 레코드의 id 는 record_id 로 보존, Chroma id 는 '파일:줄번호' 로 전역 유일하게 부여
            #   예) record_id = "II-06" (화면에 보여 줄 문서 ID),  Chroma id = "chunks.jsonl:000016"
            if isinstance(record, dict) and "id" in record:
                meta["record_id"] = str(record["id"])
                meta.pop("id", None)
            meta["source_file"] = rel
            meta["line_no"] = lineno

            chunks.append((f"{rel}:{lineno:06d}", text, meta))
        print(f"  {rel}: {len(chunks) - n_before:,} chunks")

    return files, chunks, bad_lines, empty_lines, used_keys


# =========================
# 3) ChromaDB 생성
# =========================
def build(folder: str, db_path: str, collection_name: str, text_key: str | None,
          recursive: bool, append: bool, embedder=None):
    """JSONL 을 읽어 임베딩한 뒤 ChromaDB 컬렉션에 저장하고, 그 컬렉션을 돌려준다.
    rag.py 에서도 DB 가 없을 때(Streamlit Cloud 첫 실행) 이 함수를 호출해 자동 생성한다.
    embedder 를 넘겨주면 모델을 다시 불러오지 않고 그것을 재사용한다.
    """
    import chromadb

    folder_p = Path(folder).expanduser()
    if not folder_p.is_dir():
        raise SystemExit(f"[오류] 폴더가 없습니다: {folder_p}")

    # [1/3] JSONL → chunk 목록
    print(f"[1/3] JSONL 읽는 중: {folder_p}")
    files, chunks, bad, empty, used_keys = load_chunks(folder_p, recursive, text_key)
    if not files:
        raise SystemExit("[오류] .jsonl 파일이 없습니다.")
    if not chunks:
        raise SystemExit("[오류] 읽은 chunk 가 없습니다.")
    print(f"  -> 파일 {len(files)}개, chunk {len(chunks):,}개 "
          f"(JSON 오류 {bad}줄, 빈 줄/빈 본문 {empty}줄)")
    print(f"  -> 본문으로 사용한 키: {sorted(k or '(JSON 전체)' for k in used_keys)}")

    # [2/3] 임베딩 모델 준비 + 512 토큰을 넘는 chunk 가 있는지 점검
    print("[2/3] 임베딩 모델 로딩...")
    embedder = embedder or Embedder()
    n_trunc = embedder.count_truncated([c[1] for c in chunks]) if hasattr(embedder, "count_truncated") else 0
    if n_trunc:
        print(f"  [주의] {n_trunc:,}개 chunk 가 {MAX_LENGTH} 토큰을 넘어 뒤쪽이 잘려 임베딩됩니다 "
              f"(원문은 documents 에 전체 저장).")

    # [3/3] ChromaDB 에 저장
    print(f"[3/3] ChromaDB 저장: {db_path}")
    Path(db_path).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=db_path)   # 디스크에 저장되는 DB (프로그램을 꺼도 유지)

    if not append:
        # 기본 동작: 기존 컬렉션을 지우고 새로 만든다 (데이터를 고친 뒤 다시 만들 때 중복 방지)
        try:
            client.delete_collection(collection_name)
            print(f"  기존 컬렉션 '{collection_name}' 삭제 후 새로 생성")
        except Exception:
            pass            # 없으면 무시
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},     # 문장 임베딩에는 cosine 거리 권장 (0=같은 방향, 클수록 다름)
    )

    t0 = time.time()
    total = len(chunks)
    # EMBED_BATCH(32)개씩 끊어서 임베딩 → 저장 (한꺼번에 하면 메모리가 부족할 수 있음)
    for i in range(0, total, EMBED_BATCH):
        batch = chunks[i:i + EMBED_BATCH]
        ids = [b[0] for b in batch]          # 문서 id
        docs = [b[1] for b in batch]         # 본문 (검색 결과로 돌려받아 LLM 에 넘길 텍스트)
        metas = [b[2] for b in batch]        # 메타데이터 (분류 필터, 출처 표시에 사용)
        # upsert = 같은 id 가 있으면 덮어쓰고(update), 없으면 추가(insert)
        collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embedder.embed(docs))
        done = min(i + EMBED_BATCH, total)
        if (done // EMBED_BATCH) % 10 == 0 or done == total:
            print(f"  {done:,}/{total:,} ({done / total:.0%})  경과 {time.time() - t0:.0f}s")

    print(f"\n완료: 컬렉션 '{collection_name}' = {collection.count():,}개 문서  ->  {db_path}")
    return collection


def main():
    # 터미널 옵션 정의. 아무 옵션 없이 실행하면 모두 기본값 사용
    ap = argparse.ArgumentParser(description="JSONL(라인 단위) -> ChromaDB 생성")
    ap.add_argument("--folder", default=DEFAULT_FOLDER, help=f"JSONL 파일이 있는 폴더 (기본: {DEFAULT_FOLDER})")
    ap.add_argument("--db", default=DEFAULT_DB, help=f"ChromaDB 경로 (기본: {DEFAULT_DB})")
    ap.add_argument("--collection", default=COLLECTION_NAME, help=f"컬렉션 이름 (기본: {COLLECTION_NAME})")
    ap.add_argument("--text-key", default="text", help="본문으로 사용할 JSON 키 (미지정 시 자동 탐색)")
    ap.add_argument("--no-recursive", action="store_true", help="하위 폴더는 읽지 않음")
    ap.add_argument("--append", action="store_true", help="기존 컬렉션을 지우지 않고 upsert")
    a = ap.parse_args()
    build(a.folder, a.db, a.collection, a.text_key, not a.no_recursive, a.append)


# 직접 실행했을 때만 main() 실행 (rag.py 가 import 할 때는 실행 안 됨)
if __name__ == "__main__":
    main()
