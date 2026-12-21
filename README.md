# ✈️ 입국 휴대품 통관 RAG 챗봇

해외여행 후 한국에 입국할 때 가져오는 물품(면세 한도, 술·담배·향수, 농축산물, 의약품, 전자제품, 외화 등)에 대해
**관세청 공식 자료를 근거로 답하는 RAG 챗봇**입니다.

- 서비스 URL: `https://travel-rag-chatbot.streamlit.app`
- 데이터: [관세청 「알아두면 유익한 여행자 휴대품 통관 길라잡이」](https://www.customs.go.kr/kcs/cm/cntnts/cntntsView.do?cntntsId=829&mi=2842#none)(2025.03.21, PDF 26쪽, FAQ 26개)

## RAG 파이프라인

```
문서(PDF) → ① 파싱 → ② 청킹 → ③ 임베딩 → ④ 벡터 DB(ChromaDB) → ⑤ Streamlit 챗봇
            └──── parse_pdf.py ────┘   └────── build_db.py ──────┘    app.py + rag.py
```

| 단계 | 파일 | 내용 |
|---|---|---|
| ① 파싱 | `parse_pdf.py` | `pypdf`로 텍스트 추출. 표지·목차·페이지 번호 제거, PDF 줄바꿈으로 끊긴 문장 잇기, 표 영역은 셀 단위 줄 유지 |
| ② 청킹 | `parse_pdf.py` | **FAQ 질문 1개 = chunk 1개** (의미 단위). 본문 앞에 `[장 제목] Q. 질문`을 붙여 검색 정확도를 높임. 700자를 넘으면 `□` 문단 단위로 분할 → 27개 chunk (`data/chunks.jsonl`) |
| ③ 임베딩 | `build_db.py` | `jhgan/ko-sroberta-multitask` (한국어 문장 임베딩, max 512 토큰, mean pooling) |
| ④ 벡터 DB | `build_db.py` | ChromaDB `PersistentClient`, cosine 거리, 메타데이터(주제 분류, 장, 질문, 페이지, 출처) 저장 |
| ⑤ 챗봇 | `app.py`, `rag.py` | 질문 → top-k 검색 → 참고 문서와 질문을 결합 → LLM 답변 + 근거 문서·페이지 표시 |

### 청크 예시 (`data/chunks.jsonl`)
```json
{"id": "II-04", "category": "반입 제한·금지", "section": "Ⅱ. 개별 물품 통관 방법", "question": "전자제품은 왜 1대만 통관이 가능한가요?",
 "text": "[Ⅱ. 개별 물품 통관 방법] Q. 전자제품은 왜 1대만 통관이 가능한가요?\n□ TV 등 전자제품은 ...", "page": 15, "source": "관세청 ..."}
```

### 주제 분류 (분류 검색용 메타데이터)
PDF의 장(Ⅰ 통관 일반 / Ⅱ 개별 물품 / Ⅲ 기타 FAQ) 구분은 주제가 흩어져 있어(담배는 Ⅰ, 주류는 Ⅱ)
여행자가 고르기 쉬운 **6개 주제**로 26개 FAQ를 다시 분류했습니다. (`parse_pdf.py`의 `CATEGORY_MAP`)

| 분류 | chunk | 해당 FAQ |
|---|---|---|
| 신고 절차 | 6 | 신고서, 전자신고, 자진신고 혜택, 외화 신고, 미신고 처벌, 환승 |
| 면세 한도 | 4 | 면세 범위(US$800), 이중과세, 국내 구매품, 면세점 교환·환불 |
| 술·담배·향수 | 3 | 담배, 향수, 주류 |
| 식품·의약품 | 4 | 농림축수산물, 건강기능식품·의약품, 위해식품, 마약류 치료약 |
| 반입 제한·금지 | 4 | 전자제품, CITES, 수출입 금지물품, 유치 |
| 세금·납부 | 6 | 할인 물품, 택스리펀드, 관세 납부, 이삿짐, 간이세율(2) |

분류를 고르면 ChromaDB 메타데이터 필터(`where={"category": {"$in": [...]}}`)로 **그 분류 안에서만 벡터 검색**합니다.

```bash
python rag.py --cat 세금·납부 "카드로 낼 수 있어?"
```

### 검색 테스트 (top-3, 12개 질문 모두 정답 문서 포함)
| 질문 | 1순위 검색 결과 |
|---|---|
| 양주 몇 병까지 면세야? | Ⅱ-6 주류(술)의 세금은 어떻게 계산하나요? |
| 육포 가져와도 돼? | Ⅰ-6 농림축수산물은 입국 시 얼마나 가져올 수 있나요? |
| ADHD 약 가지고 입국해도 돼? | Ⅱ-3 자가치료용 마약류 휴대반입 절차 |
| 관세 카드로 낼 수 있어? | Ⅲ-3 여행자 휴대품 관세는 언제, 어떻게 내나요? |
| 명품 가방 세율은? | Ⅲ-8 간이세율은 어떻게 적용하나요? |

```bash
python rag.py "양주 몇 병까지 면세야?" "육포 가져와도 돼?"
```

## 챗봇 기능
- 대화형 UI (`st.chat_input`), 예시 질문 버튼
- **분류 검색**: 사이드바에서 주제 분류(여러 개 선택 가능)를 고르면 해당 분류 문서 안에서만 검색
- 답변마다 **근거 문서(문서 ID·질문·페이지·유사도 거리)** 표시 → 환각 여부를 사용자가 확인 가능
- 이전 대화 2턴을 함께 보내 "그럼 와인은?" 같은 후속 질문 이해
- 문서에 없는 내용은 "제공된 자료에서 확인되지 않습니다" + 관세청(125) 안내
- 사이드바: 모델, top-k, 근거 표시 여부, 대화 초기화

## 로컬 실행

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python parse_pdf.py                # ①② PDF → data/chunks.jsonl
python build_db.py                 # ③④ chunks.jsonl → chroma_db/
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # API 키 입력
streamlit run app.py               # ⑤
```

> `chroma_db/`가 없으면 앱이 처음 실행될 때 `data/chunks.jsonl`로 자동 생성합니다. (Streamlit Cloud에서도 동일)

## Streamlit Community Cloud 배포
1. 이 저장소를 GitHub에 push
2. share.streamlit.io → Create app → 저장소 / 브랜치 `main` / Main file `app.py`
3. Advanced settings → Python 3.11 선택, Secrets에 `.streamlit/secrets.toml.example` 내용 입력
4. Deploy (첫 실행 시 임베딩 모델 다운로드로 1~2분 소요)

## 프로젝트 구조
```
├── app.py                 # Streamlit 챗봇 UI
├── rag.py                 # Retrieve / Augment / Generate 로직
├── parse_pdf.py           # 파싱 + 청킹
├── build_db.py            # 임베딩 + ChromaDB 구축 (수업 코드 chromaDB_build.py 기반)
├── data/
│   ├── raw/customs_guide_2025.pdf
│   └── chunks.jsonl
├── requirements.txt
└── .streamlit/secrets.toml.example
```

## 한계 및 개선 방향
- 문서 1종(관세청 FAQ)만 사용 → 농림축산검역본부(축산물·식물 검역), 식약처 자료를 추가하면 더 넓은 질문에 답할 수 있음
- PDF 표를 텍스트로 펼쳐서 표 구조 일부가 손실됨 → 표를 마크다운으로 변환하면 개선 가능
- 규정은 개정될 수 있으므로 실제 통관 판단은 관세청 확인 필요
