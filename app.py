"""
4·5단계: 영천 귀농귀촌 챗봇 화면 (Streamlit) + RAG 모드
실행: .venv/Scripts/python.exe -m streamlit run app.py
브라우저: http://localhost:8501
"""
import json                 # Ollama가 보내는 JSON 한 줄을 파이썬 딕셔너리로 바꾸기 위해
import time                 # 응답시간 측정용

import requests             # Ollama API 호출 (2·3단계와 같은 라이브러리)
import streamlit as st      # 파이썬 코드만으로 웹 화면을 만드는 라이브러리

import rag                  # 5단계: 검색(R) + 프롬프트 조립(A) 공통 모듈 (평가 스크립트와 같은 코드)

# ===== 설정 =====
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"  # localhost 대신 127.0.0.1: Windows에서 localhost는 IPv6(::1)부터 시도해 호출마다 약 2초 손실 (12/3 step6_speed_check.py 측정)
TIMEOUT_SEC = 120

# 생성 옵션: 3단계 평가와 같은 값 (Qwen3 권장값 + 출력 상한)
GEN_OPTIONS = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0,
    "num_predict": 1024,   # 반복 루프에 빠져도 1024토큰에서 멈춤
}
RAG_NUM_CTX = 6144         # RAG는 문서 조각만큼 입력이 길어져 입력 한도를 늘림 (평가 스크립트와 동일)

# RAG를 끌 때 쓰는 시스템 프롬프트 (EXP-05와 동일)
DEFAULT_SYSTEM = (
    "당신은 경상북도 영천시 귀농귀촌 상담 챗봇입니다. 한국어로 간결하게 답하세요. "
    "확실하지 않은 전화번호, 주소, 금액, 지명은 지어내지 말고 "
    "'정확한 정보는 영천시 농업기술센터나 귀농귀촌종합센터에 확인이 필요합니다'라고 답하세요."
)

# ===== 화면 기본 구성 =====
st.set_page_config(page_title="영천 귀농귀촌 챗봇 (PoC)", page_icon="🌾")
st.title("영천시 정보제공 챗봇")
st.caption("온프레미스 sLLM PoC")

# 왼쪽 사이드바: 실험할 때 바꿀 값들
with st.sidebar:
    st.header("설정")
    model = st.text_input("모델", value="qwen3:8b")
    use_rag = st.toggle("문서 근거 답변 (RAG)", value=True)   # 켜면 검색한 문서를 붙여서 질문
    if use_rag:
        top_k = st.slider("참고할 문서 조각 수", min_value=3, max_value=8, value=rag.TOP_K)
        # 6단계(12/3): 여러 주제를 묻는 질문을 주제별 검색어로 나눠 따로 검색. 켜면 조각 수는 최대 DECOMP_MAX_CHUNKS개
        use_decomp = st.toggle("질문 나눠 검색 (질문 분해)", value=False)
        st.caption("RAG 시스템 프롬프트는 rag.py의 RAG_SYSTEM_PROMPT를 사용합니다")
        system_prompt = ""
    else:
        use_decomp = False
        system_prompt = st.text_area("시스템 프롬프트", value=DEFAULT_SYSTEM, height=180)
    show_metrics = st.checkbox("응답 측정값 표시", value=True)
    if st.button("대화 초기화"):
        st.session_state.messages = []   # 대화 기록 비우기
        st.rerun()                       # 화면 새로 그리기

# st.session_state: 화면이 다시 그려져도 유지되는 저장소 (웹 서버의 세션과 같은 개념)
# Streamlit은 버튼을 누르거나 입력할 때마다 이 파일 전체를 위에서부터 다시 실행하기 때문에 필요함
if "messages" not in st.session_state:
    st.session_state.messages = []       # [{"role", "content", "metrics", "sources"}]


def show_sources(sources):
    """답변 아래에 '근거 문서' 접이식 목록 표시: 번호, 문서명(쪽), 유사도, 링크, 앞부분 미리보기"""
    with st.expander(f"📄 근거 문서 {len(sources)}개 (답변의 [번호]와 대응)"):
        for s in sources:
            st.markdown(f"**[{s['n']}] [{s['label']}]({s['url']})** · 유사도 {s['score']:.2f}")
            st.caption(s["preview"])


# 지금까지의 대화를 말풍선으로 다시 그리기
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])
        if show_metrics and m.get("metrics"):
            st.caption(m["metrics"])


def stream_answer(messages, model_name, options, stats):
    """
    Ollama에 대화 전체를 보내고, 답변을 '조각(토큰) 단위로' 하나씩 돌려주는 제너레이터.
    yield: 값을 한 번에 다 돌려주지 않고 생길 때마다 하나씩 내보내는 문법 → 화면에 글자가 실시간으로 찍힘
    stats: 측정값(첫 글자 시간, 전체 시간, 토큰 수)을 담아 돌려줄 딕셔너리
    """
    payload = {
        "model": model_name,
        "messages": messages,
        "think": False,
        "stream": True,        # 완성본 대신 조각을 실시간으로 받음
        "options": options,
    }
    start = time.perf_counter()
    with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=TIMEOUT_SEC) as res:
        res.raise_for_status()
        # Ollama는 한 줄에 JSON 하나씩 보냄: {"message": {"content": "영"}, "done": false} ...
        for line in res.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            piece = data.get("message", {}).get("content", "")
            if piece:
                if "ttft" not in stats:                      # 첫 글자가 도착한 시점 기록
                    stats["ttft"] = time.perf_counter() - start
                yield piece
            if data.get("done"):                             # 마지막 줄에는 통계가 들어 있음
                stats["total"] = time.perf_counter() - start
                stats["tokens"] = data.get("eval_count", 0)
                stats["prompt_tokens"] = data.get("prompt_eval_count", 0)
                eval_sec = data.get("eval_duration", 0) / 1e9
                stats["speed"] = stats["tokens"] / eval_sec if eval_sec else 0
                stats["done_reason"] = data.get("done_reason", "")


# ===== 사용자 입력 처리 =====
if question := st.chat_input("예) 20대인데 영천에서 받을 수 있는 귀농 지원이 있나요?"):
    # 이전 대화 (이번 질문을 기록하기 전 상태). 모델에는 역할과 내용만 보냄
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    # 1) 사용자 질문을 기록하고 말풍선으로 표시
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        stats, sources = {}, []
        try:
            # 2) 모델에 보낼 메시지 만들기
            if use_rag:
                # 후속 질문("그건 몇 살까지예요?")은 단독으로는 검색이 안 되므로 직전 질문을 붙여서 검색
                prev_q = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
                t0 = time.perf_counter()
                api_messages, hits = rag.build_messages(question, k=top_k, history=history,
                                                        search_query=f"{prev_q} {question}".strip(),
                                                        decompose=use_decomp)
                stats["search"] = time.perf_counter() - t0   # 검색에 걸린 시간 (질문 임베딩 + 유사도 계산, 분해 시 qwen3 호출 포함)
                if use_decomp:
                    st.caption("🔎 검색어: " + " / ".join(rag.last_queries))   # 질문을 어떻게 나눴는지 화면에 표시
                options = {**GEN_OPTIONS, "num_ctx": RAG_NUM_CTX}
                sources = [{"n": n, "label": rag.source_label(c), "url": c["url"], "score": s,
                            "preview": c["text"][:150].replace("\n", " ") + "…"}
                           for n, (s, c) in enumerate(hits, start=1)]
            else:
                api_messages = ([{"role": "system", "content": system_prompt}] if system_prompt.strip() else []) \
                               + history + [{"role": "user", "content": question}]
                options = GEN_OPTIONS

            # 3) 답변을 실시간으로 화면에 찍기 (st.write_stream: 조각을 이어 붙이고 끝나면 전체 문장을 돌려줌)
            answer = st.write_stream(stream_answer(api_messages, model, options, stats))
        except requests.exceptions.ConnectionError:
            answer = "⚠️ Ollama에 연결할 수 없습니다. 시작 메뉴에서 Ollama를 실행했는지 확인하세요."
            st.error(answer)
        except FileNotFoundError:
            answer = "⚠️ 검색 색인(index 폴더)이 없습니다. step5_index.py를 먼저 실행하세요."
            st.error(answer)
        except requests.exceptions.RequestException as e:
            answer = f"⚠️ 오류: {type(e).__name__}"
            st.error(answer)

        if sources:
            show_sources(sources)

        # 4) 측정값 한 줄: 첫 글자까지 시간이 '사용자가 느끼는 속도'
        metrics = ""
        if stats.get("total"):
            metrics = (f"첫 글자 {stats.get('ttft', 0):.1f}초 · 전체 {stats['total']:.1f}초 · "
                       f"입력 {stats.get('prompt_tokens', 0)}토큰 · 답변 {stats['tokens']}토큰 · {stats['speed']:.0f} tokens/s")
            if "search" in stats:
                metrics = f"검색 {stats['search']:.2f}초 · " + metrics
            if stats.get("done_reason") == "length":
                metrics += " · ✂ 길이 상한에서 잘림"
            if show_metrics:
                st.caption(metrics)

    # 5) 답변도 대화 기록에 저장 (다음 질문 때 함께 보내기 위해)
    st.session_state.messages.append({"role": "assistant", "content": answer, "metrics": metrics, "sources": sources})
