"""
✈️ 입국 휴대품 통관 RAG 챗봇 (Streamlit)

  데이터 : 관세청 「여행자 휴대품 통관 길라잡이」(2025.03.21) PDF
  흐름   : 질문 → [Retrieve] ChromaDB 유사도 검색 → [Augment] 참고 문서 + 질문 결합 → [Generate] LLM 답변

  Streamlit 동작 방식 (꼭 알아 둘 것)
    - 버튼 클릭, 채팅 입력 등 사용자가 무언가 할 때마다 이 파일 전체가 '위에서부터 다시 실행'된다.
    - 그래서 다시 실행돼도 사라지면 안 되는 값은 st.session_state(대화 기록 등)에 저장하고,
      매번 다시 불러오면 느린 것(임베딩 모델, DB)은 @st.cache_resource 로 한 번만 불러온다.

실행:  streamlit run app.py
"""
import os

import streamlit as st
from dotenv import load_dotenv     # .env 파일의 값(API 키 등)을 환경변수로 읽어 옴
from openai import OpenAI          # OpenAI 호환 API 클라이언트 (수업 게이트웨이도 이 형식)

import rag                         # 검색/프롬프트/생성 로직 (rag.py)

load_dotenv()                      # 로컬 실행 시 .env 의 OPENAI_API_KEY 를 읽음

# 브라우저 탭 제목/아이콘, 넓은 화면 레이아웃. (Streamlit 명령 중 가장 먼저 호출해야 함)
st.set_page_config(page_title="입국 휴대품 통관 챗봇", page_icon="✈️", layout="wide")


def get_secret(name: str, default: str = "") -> str:
    """Streamlit Cloud 의 Secrets -> 환경변수(.env) -> 기본값 순으로 찾는다.
    로컬에서는 .env, 클라우드에서는 Secrets 에 키를 넣으므로 두 곳을 모두 확인한다."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:          # secrets.toml 이 없는 로컬 환경
        pass
    return os.environ.get(name, default)


# =========================
# 리소스 로딩 (앱 실행 중 1번만)
# =========================
# @st.cache_resource : 처음 한 번만 실행하고 결과를 기억해 둔다.
# 이게 없으면 질문할 때마다(=파일이 다시 실행될 때마다) 모델을 새로 불러와서 매우 느려진다.
@st.cache_resource(show_spinner="임베딩 모델과 벡터 DB를 불러오는 중... (처음 1회만, 1~2분 걸릴 수 있음)")
def load_resources():
    embedder = rag.load_embedder()                 # 질문 임베딩용 모델
    collection = rag.load_collection(embedder)     # 벡터 DB (없으면 자동 생성)
    return embedder, collection


# =========================
# 사이드바 : 설정
# =========================
# with st.sidebar: 안에 쓴 요소는 화면 왼쪽 사이드바에 표시된다
with st.sidebar:
    st.header("⚙️ 설정")
    api_key = get_secret("OPENAI_API_KEY")
    if not api_key:      # 키를 못 찾았을 때만 입력 칸을 보여 줌
        api_key = st.text_input("API Key", type="password", help="Secrets 또는 .env 에 OPENAI_API_KEY 를 넣으면 이 칸이 사라집니다.")
    base_url = get_secret("OPENAI_BASE_URL", "https://factchat-cloud.mindlogic.ai/v1/gateway")   # 수업 게이트웨이 주소
    model = st.text_input("Model", value=get_secret("LLM_MODEL", "gpt-5.5"))
    # 분류 검색: 여러 개 선택 가능. 아무것도 안 고르면 빈 리스트 [] → 전체 검색
    categories = st.multiselect(
        "🗂️ 검색할 분류", options=rag.CATEGORIES, placeholder="전체 (선택 안 하면 모든 분류에서 검색)",
        help="고른 분류에 속한 문서 안에서만 검색합니다. 여러 개 고를 수 있습니다.",
    )
    # top-k: 질문과 가장 비슷한 문서를 몇 개 가져올지 (많을수록 정보는 늘지만 토큰 비용도 증가)
    top_k = st.slider("검색 문서 수 (top-k)", 1, 8, 4)
    use_history = st.checkbox("이전 대화 이어서 이해하기", value=True,
                              help="'그럼 와인은?' 같은 후속 질문을 이해하도록 최근 대화 2턴을 함께 보냅니다.")
    show_sources = st.checkbox("검색된 근거 문서 보기", value=True)
    if st.button("🗑️ 대화 초기화", use_container_width=True):
        st.session_state.messages = []     # 저장된 대화 기록 삭제
        st.rerun()                         # 화면을 즉시 다시 그림

    st.divider()
    st.caption(
        "📄 데이터: 관세청 「알아두면 유익한 여행자 휴대품 통관 길라잡이」(2025.03.21)\n\n"
        "⚠️ 학습용 프로젝트입니다. 실제 통관 판단은 관세청(국번 없이 125)에 확인하세요."
    )


# =========================
# 본문
# =========================
st.title("✈️ 입국 휴대품 통관 챗봇")
st.markdown(
    "해외여행 후 **한국에 들어올 때** 가져오는 물건(면세 한도, 술·담배·향수, 농축산물, 의약품, 전자제품, 외화 등)에 대해 "
    "관세청 자료를 근거로 답해 드립니다.  \n"
    "왼쪽 사이드바의 **🗂️ 검색할 분류**에서 주제를 고르면 그 분류 안에서만 찾아봅니다."
)

embedder, collection = load_resources()     # 캐시되어 있으므로 두 번째 실행부터는 즉시 반환

# 대화 기록 저장소. session_state 는 파일이 다시 실행돼도 값이 유지된다 (브라우저 탭마다 따로 저장)
if "messages" not in st.session_state:
    st.session_state.messages = []      # {"role", "content", "sources"?, "usage"?}

# 처음 들어온 사용자를 위한 예시 질문
EXAMPLES = [
    "양주 3병 사 오면 면세되나요?",
    "면세 한도는 얼마인가요?",
    "육포 가져와도 되나요?",
    "아이폰 2대 사 오면 통관되나요?",
    "ADHD 약을 가지고 입국해도 되나요?",
    "자진신고하면 어떤 혜택이 있나요?",
]


def render_sources(sources: list[dict]):
    """검색된 근거 문서를 접었다 펼 수 있는 상자(expander)에 보여 준다.
    사용자가 답변이 실제 문서에 근거했는지 직접 확인할 수 있게 하기 위함 (환각 점검)."""
    with st.expander(f"🔎 검색된 근거 문서 {len(sources)}개"):
        for d in sources:
            m = d["metadata"]
            st.markdown(
                f"**[{m.get('record_id', d['id'])}] {m.get('question', '')}**  \n"
                f"🗂️ {m.get('category', '-')} · p.{m.get('page', '?')} · "
                f"거리(distance) {d['distance']:.3f} (작을수록 유사)"
            )
            st.text(d["content"])


# 대화 기록 표시 : 파일이 다시 실행될 때마다 저장된 대화를 처음부터 다시 그린다
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):     # role 이 user 면 사용자 말풍선, assistant 면 챗봇 말풍선
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("filter"):          # 이 답변을 만들 때 사용한 분류
                st.caption(msg["filter"])
            if show_sources and msg.get("sources"):
                render_sources(msg["sources"])
            if msg.get("usage"):           # 토큰 사용량
                st.caption(msg["usage"])

# 예시 질문 버튼 (대화가 비어 있을 때만)
clicked = None
if not st.session_state.messages:
    st.markdown("##### 💡 이런 걸 물어볼 수 있어요")
    cols = st.columns(3)                   # 버튼을 3열로 배치
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 3].button(ex, use_container_width=True):
            clicked = ex                   # 누른 버튼의 문장을 질문으로 사용

# 채팅 입력창. 입력이 없으면 None 이므로 'or clicked' 로 예시 버튼 질문을 대신 사용
question = st.chat_input("예: 와인 2병이랑 향수 1병 사 왔는데 신고해야 하나요?") or clicked

# ===== 질문이 들어왔을 때만 아래 RAG 과정 실행 =====
if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not api_key:
            st.error("API Key가 없습니다. 사이드바에 입력하거나 Secrets에 OPENAI_API_KEY를 설정하세요.")
            st.stop()                      # 이후 코드 실행 중단

        # 1) Retrieve (분류를 골랐으면 그 분류 안에서만 검색)
        docs = rag.retrieve(collection, embedder, question, k=top_k, categories=categories)
        filter_text = f"🗂️ 검색 분류: {', '.join(categories)}" if categories else ""
        if filter_text:
            st.caption(filter_text)

        # 2) Augment (최근 2턴 = 메시지 4개만 이어 붙임)
        #    대화 전체를 보내면 토큰이 계속 늘어나므로 최근 것만 보냄. 근거 문서(sources)는 빼고 말만 보냄
        history = []
        if use_history:
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-4:]]
        messages = rag.build_messages(question, docs, history)

        # 3) Generate
        try:
            client = OpenAI(api_key=api_key, base_url=base_url or None)
            with st.spinner("답변 생성 중..."):        # 기다리는 동안 로딩 표시
                answer, usage = rag.generate(client, model, messages)
        except Exception as e:                        # 키 오류, 네트워크 오류, 모델 이름 오류 등
            st.error(f"LLM 호출 실패: {e}")
            st.stop()

        usage_text = (f"tokens: input={usage.prompt_tokens}, output={usage.completion_tokens}, "
                      f"total={usage.total_tokens}") if usage else ""
        st.markdown(answer)
        if show_sources:
            render_sources(docs)
        if usage_text:
            st.caption(usage_text)

    # 이번 질문과 답변을 대화 기록에 저장 → 다음 실행 때 위의 '대화 기록 표시'에서 다시 그려짐
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": docs, "usage": usage_text, "filter": filter_text}
    )
