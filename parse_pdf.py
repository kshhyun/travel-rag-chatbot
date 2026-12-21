"""
[STEP 1~2] PDF 파싱 -> FAQ 단위 청킹 -> JSONL 저장

  원본 : data/raw/customs_guide_2025.pdf  (관세청 「여행자 휴대품 통관 길라잡이」 2025.03.21)
  결과 : data/chunks.jsonl  (한 줄 = 한 chunk)

  청킹 전략
    - 문서가 'Q(질문 제목) + 답변' 형태의 FAQ 26개로 구성되어 있으므로
      질문 1개 = chunk 1개 로 자른다 (의미 단위 청킹).
    - 각 chunk 본문 앞에 [장 제목] + 질문을 붙여서, 검색 시 질문 문장과 잘 매칭되도록 한다.
    - 임베딩 모델의 최대 길이(512 토큰)를 넘는 긴 항목은 '□' 문단 단위로 다시 나누고,
      나눠진 조각에도 같은 질문 제목을 붙인다.

  전체 흐름 (main 함수)
    read_lines()  : PDF 각 페이지에서 텍스트를 꺼내 '줄' 목록으로 만든다      ← 파싱
    split_faq()   : 줄 목록을 훑으며 질문 제목을 찾아 FAQ 단위로 묶는다         ← 청킹(1)
    clean_body()  : PDF 줄바꿈 때문에 끊긴 문장을 다시 이어 붙인다             ← 정제
    split_long()  : 너무 긴 FAQ 는 '□' 문단 기준으로 한 번 더 나눈다           ← 청킹(2)
    -> 메타데이터(분류, 장, 질문, 페이지, 출처)를 붙여 JSONL 로 저장

실행:  python parse_pdf.py
"""
import json                     # chunk 를 JSON 문자열로 바꿔 저장할 때 사용
import re                       # 정규표현식: 질문 제목·페이지 번호 같은 '패턴'을 찾을 때 사용
from pathlib import Path        # 파일 경로를 OS(맥/윈도우) 상관없이 다루기 위한 도구

from pypdf import PdfReader     # PDF 에서 텍스트를 꺼내는 라이브러리 (pip install pypdf)

# =========================
# 설정값
# =========================
PDF_PATH = Path("data/raw/customs_guide_2025.pdf")   # 읽어 올 원본 PDF
OUT_PATH = Path("data/chunks.jsonl")                 # 결과를 저장할 파일 (build_db.py 가 이 파일을 읽음)
SOURCE = "관세청 「알아두면 유익한 여행자 휴대품 통관 길라잡이」(2025.03.21)"   # 모든 chunk 에 붙일 출처
FIRST_BODY_PAGE = 3          # 1쪽 표지, 2쪽 목차는 제외 (목차에도 질문 제목이 있어서 넣으면 중복됨)
MAX_CHARS = 700              # 이 글자 수를 넘으면 '□' 단위로 분할 (한글 약 1자 ≈ 0.5~1 토큰)

# 주제 분류 : PDF 의 장(Ⅰ/Ⅱ/Ⅲ) 구분은 주제가 흩어져 있어(예: 담배는 Ⅰ, 주류는 Ⅱ)
# 여행자가 고르기 쉬운 6개 주제로 FAQ 를 다시 분류한다. (키 = FAQ 번호, 분할된 chunk 도 같은 분류)
# -> 이 값이 chunk 의 'category' 메타데이터가 되고, 앱의 '분류 검색' 필터에 쓰인다.
CATEGORIES = ["신고 절차", "면세 한도", "술·담배·향수", "식품·의약품", "반입 제한·금지", "세금·납부"]
CATEGORY_MAP = {
    # FAQ 번호 형식: "장번호-질문번호"  예) "II-06" = Ⅱ장 6번 질문(주류)
    "I-01": "신고 절차",   "I-02": "신고 절차",   "I-10": "신고 절차",
    "II-07": "신고 절차",  "III-07": "신고 절차", "III-09": "신고 절차",
    "I-03": "면세 한도",   "I-07": "면세 한도",   "I-08": "면세 한도",   "I-09": "면세 한도",
    "I-04": "술·담배·향수", "I-05": "술·담배·향수", "II-06": "술·담배·향수",
    "I-06": "식품·의약품", "II-01": "식품·의약품", "II-02": "식품·의약품", "II-03": "식품·의약품",
    "II-04": "반입 제한·금지", "II-05": "반입 제한·금지", "III-04": "반입 제한·금지", "III-05": "반입 제한·금지",
    "III-01": "세금·납부", "III-02": "세금·납부", "III-03": "세금·납부", "III-06": "세금·납부", "III-08": "세금·납부",
}

# ----- 정규표현식(패턴) : PDF 에서 추출한 '한 줄'이 어떤 종류의 줄인지 알아내는 데 사용 -----
#   ^ : 줄의 시작,  $ : 줄의 끝,  \d : 숫자,  \D : 숫자가 아닌 글자,  \s : 공백,  ( ) : 꺼내 쓸 부분
SECTION_RE = re.compile(r"^(Ⅰ|Ⅱ|Ⅲ)\.\s*(.+)$")              # 장 제목: "Ⅰ. 통관 일반"
QUESTION_RE = re.compile(r"^(\d{1,2})\s+(\D.+)$")              # 질문 제목: "3  여행자 휴대품 ..." (숫자 + 공백 + 글자)
# 표 머리글: 이 줄부터는 표 영역이므로 줄을 이어 붙이지 않는다 (셀이 엉키지 않도록)
#   예) "구분 면세물품 면세범위 비 고", "품 명 세율(%)", "결제수단 납부 방법" 처럼 이 PDF 표들의 첫 줄
TABLE_HEADER_RE = re.compile(r"(비\s*고$|면세통관\s+검|과세통관 방법|납부 방법$|세율\(%\)|마약류 예시|^세금 부과$)")
PAGE_NO_RE = re.compile(r"^-\s*\d+\s*-$")                      # 페이지 번호: "- 3 -" (본문이 아니므로 버림)
# 글머리 기호: 이 기호로 시작하는 줄은 '새 항목'이므로 앞 줄과 이어 붙이지 않는다
MARKERS = ("□", "ㅇ", "○", "-", "•", "§", "*", "☞", "[", "<", "①", "②", "③", "▸", "※")


# =========================
# 1) 파싱 : PDF -> (페이지번호, 줄) 목록
# =========================
def read_lines(pdf_path: Path) -> list[tuple[int, str]]:
    """PDF 본문 페이지의 텍스트를 줄 단위로 꺼낸다.
    반환 예) [(3, "Ⅰ. 통관 일반"), (3, "1  휴대품 신고서를 반드시 제출해야 하나요?"), ...]
    페이지 번호를 같이 저장해 두면, 나중에 답변에서 '근거: p.16' 처럼 출처를 보여 줄 수 있다.
    """
    reader = PdfReader(str(pdf_path))
    lines = []
    # 사람이 보는 페이지 번호(1부터 시작)로 반복. 3쪽 ~ 마지막 쪽
    for pno in range(FIRST_BODY_PAGE, len(reader.pages) + 1):
        # reader.pages 는 0부터 시작하므로 pno - 1. 글자가 없는 페이지면 None 이 나오므로 "" 로 대체
        text = reader.pages[pno - 1].extract_text() or ""
        text = text.replace("\uf000", "▸")                    # PDF 전용 글머리 기호(깨진 문자) -> 일반 기호
        for line in text.splitlines():                        # 페이지 텍스트를 줄 단위로 나눔
            if PAGE_NO_RE.match(line.strip()):                # "- 3 -" 같은 페이지 번호 줄은 건너뜀
                continue
            lines.append((pno, line))
    return lines


def clean_body(lines: list[str]) -> str:
    """PDF 줄바꿈으로 끊긴 문장을 이어 붙인다.
    - 글머리 기호(□, ㅇ, - …)로 시작하는 줄은 새 줄로 유지
    - 앞 줄이 긴 본문 문장이면 이어 붙임: 앞 줄 끝에 공백이 있었으면 띄어 쓰고, 없으면 붙여 씀
    - 표 영역(표 머리글 ~ 다음 '□' 또는 '[참고]' 전)은 셀 단위 줄을 그대로 유지

    왜 필요한가?  PDF 는 화면 폭에 맞춰 줄을 강제로 바꾸기 때문에
      "자가사용(선물용 등 포함)으로 인정" + "되는 범위 내에서"  처럼 단어 중간이 끊겨 있다.
      그대로 두면 임베딩할 때 '인정 되는' 처럼 다른 단어로 인식되어 검색 품질이 떨어진다.
    """
    out: list[str] = []          # 정리된 줄들
    ends_space: list[bool] = []  # out 의 각 줄이 원래 PDF 에서 '공백으로 끝났는지' (= 원래 띄어쓰기 자리였는지)
    in_table = False             # 지금 표 영역 안에 있는지 표시하는 깃발(flag)
    for raw in lines:
        cur = raw.strip()                      # 앞뒤 공백 제거
        if not cur:                            # 빈 줄은 무시
            continue
        # 표 시작/끝 판단: 표 머리글을 만나면 표 모드 ON, '□' 나 '[참고]' 로 새 문단이 시작되면 OFF
        if TABLE_HEADER_RE.search(cur):
            in_table = True
        elif cur.startswith(("□", "[참고]")):
            in_table = False
        # 이어 붙이기 조건: 첫 줄이 아니고 + 표 안이 아니고 + 글머리 기호로 시작하지 않는 줄
        if out and not in_table and not cur.startswith(MARKERS):
            prev = out[-1]                     # 바로 앞 줄
            # 앞 줄이 20자 이상(= 화면 끝까지 찬 본문 문장)이고, 문장이 끝나지 않았으면 → 이어지는 줄
            if len(prev) >= 20 and not prev.endswith((".", "?", ":")):
                # 앞 줄 끝에 공백이 있었거나 한글로 끝나지 않으면 띄어 쓰고,
                # 한글로 끝났는데 공백이 없었으면 단어 중간에서 끊긴 것이므로 붙여 쓴다.
                sep = " " if (ends_space[-1] or not re.search(r"[가-힣]$", prev)) else ""
                out[-1] = prev + sep + cur
                ends_space[-1] = raw.endswith(" ")
                continue
        # 이어 붙이지 않는 경우: 새 줄로 추가
        out.append(cur)
        ends_space.append(raw.endswith(" "))
    text = "\n".join(out)
    return re.sub(r"[ \t]{2,}", " ", text)     # 공백이 2개 이상 연속되면 1개로 줄임


# =========================
# 2) FAQ 단위로 묶기
# =========================
def split_faq(lines: list[tuple[int, str]]) -> list[dict]:
    """줄 목록을 위에서부터 읽으며 '질문 제목'이 나올 때마다 새 FAQ 를 시작한다.
    반환 예) [{"section": "Ⅰ. 통관 일반", "no": 1, "question": "휴대품 신고서를 ...?",
              "page": 3, "pages": {3}, "lines": [답변 줄들...]}, ...]
    """
    items = []        # 완성된 FAQ 목록
    section = ""      # 현재 읽고 있는 장 이름 (예: "Ⅱ. 개별 물품 통관 방법")
    cur = None        # 지금 만들고 있는 FAQ (질문 제목을 만나기 전에는 None)
    last_no = 0       # 현재 장에서 마지막으로 찾은 질문 번호
    for pno, line in lines:
        s = line.strip()
        m_sec = SECTION_RE.match(s)                                   # 장 제목인가?
        m_q = QUESTION_RE.match(s) if not s.startswith(MARKERS) else None   # 질문 제목인가?
        # (1) 장 제목 → 현재 장 이름을 바꾸고 질문 번호를 0 으로 초기화
        if m_sec:
            section = f"{m_sec.group(1)}. {m_sec.group(2).strip()}"
            last_no = 0
            continue
        # (2) 질문 제목 → 지금까지 만들던 FAQ 를 저장하고 새 FAQ 시작
        # 같은 장 안에서 번호가 1, 2, 3 … 순서대로 이어질 때만 질문 제목으로 인정 (표 안의 숫자 오인 방지)
        if m_q and int(m_q.group(1)) == last_no + 1:
            last_no += 1
            if cur:
                items.append(cur)
            cur = {"section": section, "no": int(m_q.group(1)), "question": m_q.group(2).strip(),
                   "page": pno, "pages": {pno}, "lines": []}
            continue
        # (3) 첫 질문이 나오기 전의 줄은 버림
        if cur is None:
            continue
        # (4) 질문 제목이 두 줄로 넘어간 경우 (예: "...어떻게 신고" + "하나요?") → 제목에 이어 붙임
        if not cur["lines"] and not s.startswith(MARKERS) and not cur["question"].endswith("?"):
            cur["question"] = cur["question"] + " " + s
            continue
        # (5) 나머지는 모두 현재 FAQ 의 답변 본문
        cur["lines"].append(line)
        cur["pages"].add(pno)          # 답변이 여러 페이지에 걸칠 수 있으므로 페이지를 모두 기록
    if cur:                            # 마지막 FAQ 저장
        items.append(cur)
    # 질문 제목의 연속 공백 정리 + PDF 원문의 띄어쓰기 오류("신고 하나요") 보정
    for it in items:
        it["question"] = re.sub(r"\s+", " ", it["question"]).replace("신고 하나요", "신고하나요")
    return items


# =========================
# 3) 긴 항목은 '□' 문단 단위로 분할
# =========================
def split_long(body: str) -> list[str]:
    """본문이 MAX_CHARS(700자)를 넘으면 '□' 로 시작하는 문단 경계에서 나눈다.
    임베딩 모델은 512 토큰까지만 읽기 때문에, 너무 길면 뒷부분 내용이 검색에 반영되지 않는다.
    문단을 순서대로 담다가 700자를 넘기 직전에 끊어서 새 조각을 시작한다.
    """
    if len(body) <= MAX_CHARS:
        return [body]                                  # 짧으면 그대로 1개
    blocks = re.split(r"\n(?=□)", body)                # '□' 로 시작하는 줄 앞에서 자름 (□ 는 남김)
    parts, buf = [], ""                                # parts: 완성된 조각들, buf: 지금 채우는 조각
    for b in blocks:
        if buf and len(buf) + len(b) > MAX_CHARS:      # 이 문단을 넣으면 넘침 → 지금 조각을 확정
            parts.append(buf)
            buf = b
        else:                                          # 아직 여유 있음 → 현재 조각에 문단 추가
            buf = f"{buf}\n{b}" if buf else b
    if buf:
        parts.append(buf)
    return parts


# =========================
# 4) 실행 : 파싱 → FAQ 묶기 → 정제 → 분할 → JSONL 저장
# =========================
def main():
    lines = read_lines(PDF_PATH)                 # ① PDF → 줄 목록
    items = split_faq(lines)                     # ② 줄 목록 → FAQ 26개
    print(f"FAQ 항목 {len(items)}개 추출")

    sec_code = {"Ⅰ": "I", "Ⅱ": "II", "Ⅲ": "III"}   # 문서 ID 에 쓰기 위해 로마 숫자를 영문으로
    records = []                                      # JSONL 한 줄 = records 의 원소 1개
    for it in items:
        body = clean_body(it["lines"])           # ③ 끊긴 문장 잇기
        parts = split_long(body)                 # ④ 길면 나누기 (대부분 1조각)
        for k, part in enumerate(parts, start=1):
            code = sec_code[it["section"][0]]    # 장 이름의 첫 글자(Ⅰ/Ⅱ/Ⅲ) → I/II/III
            faq_id = f"{code}-{it['no']:02d}"    # 예) "II-06"  (:02d → 6 을 06 으로 두 자리 표기)
            if faq_id not in CATEGORY_MAP:       # 분류표에 빠진 FAQ 가 있으면 바로 알 수 있게 중단
                raise SystemExit(f"[오류] 분류가 지정되지 않은 FAQ: {faq_id} {it['question']}")
            # 나뉜 경우 조각 번호를 붙임 → "III-08-1", "III-08-2"
            rid = faq_id + (f"-{k}" if len(parts) > 1 else "")
            # chunk 본문 맨 앞에 붙일 머리말 (검색 정확도 향상 + LLM 이 어떤 질문의 답인지 알 수 있게)
            header = f"[{it['section']}] Q. {it['question']}"
            if len(parts) > 1:
                header += f" ({k}/{len(parts)})"
            records.append({
                "id": rid,                            # 문서 ID (답변의 '근거' 표시에 사용)
                "category": CATEGORY_MAP[faq_id],     # 주제 분류 (검색 필터용)
                "section": it["section"],             # 원래 PDF 의 장
                "question": it["question"],           # 질문 제목
                "text": f"{header}\n{part}",          # ★ 임베딩되고 LLM 에 전달되는 본문
                "page": min(it["pages"]),             # PDF 페이지 번호 (답변이 시작되는 페이지)
                "source": SOURCE,                     # 출처
            })

    # JSONL 저장: 레코드 1개를 JSON 한 줄로. ensure_ascii=False → 한글을 \uXXXX 로 바꾸지 않고 그대로 저장
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 결과 요약 출력 (청크 길이와 분류가 의도대로 나뉘었는지 눈으로 확인하기 위함)
    lens = [len(r["text"]) for r in records]
    print(f"chunk {len(records)}개 저장 -> {OUT_PATH}  (글자 수 최소 {min(lens)}, 최대 {max(lens)}, 평균 {sum(lens)//len(lens)})")
    for r in records:
        print(f"  {r['id']:8s} p.{r['page']:<3d} {len(r['text']):4d}자  [{r['category']}] {r['question']}")
    print("분류별 chunk 수:", {c: sum(r["category"] == c for r in records) for c in CATEGORIES})


# 이 파일을 직접 실행했을 때만 main() 실행
# (rag.py 가 CATEGORIES 를 가져가려고 import 할 때는 실행되지 않음)
if __name__ == "__main__":
    main()
