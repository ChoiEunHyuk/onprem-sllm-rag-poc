"""
RAG 공통 모듈: 검색(R) → 프롬프트 조립(A)을 담당한다. 답변 생성(G)은 이 모듈을 쓰는 쪽(평가 스크립트, 챗봇 화면)이 한다.
평가 스크립트(step3_eval.py --rag)와 챗봇 화면(app.py)이 '똑같은' 검색·프롬프트를 쓰도록 한 곳에 모아 둔 것.
"""
import json
from pathlib import Path

import numpy as np
import requests

OLLAMA_EMBED_URL = "http://127.0.0.1:11434/api/embed"  # localhost 대신 127.0.0.1: Windows에서 localhost는 IPv6(::1)부터 시도해 호출마다 약 2초 손실 (12/3 step6_speed_check.py 측정)
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"  # localhost 대신 127.0.0.1: Windows에서 localhost는 IPv6(::1)부터 시도해 호출마다 약 2초 손실 (12/3 step6_speed_check.py 측정)
GEN_MODEL = "qwen3:8b"     # 질문 나누기에 쓰는 모델 (답변 모델과 같은 것 → 추가 VRAM 없음)
INDEX_DIR = Path("index")
TOP_K = 5   # 모델에게 넘길 조각 수 (검색 측정 EXP-09: Hit@5 89%)

# ----- 질문 분해 설정 (6단계, 12/3) -----
DECOMP_PER_QUERY = 3   # 나눈 검색어 하나당 가져올 조각 수
DECOMP_MAX_CHUNKS = 8  # 합친 뒤 모델에 넘길 최대 조각 수 (8개 ≈ 3,000토큰 → num_ctx 6144 안에 들어감)

# 질문을 '문서에 쓰일 법한 검색어'로 바꾸고, 여러 주제를 물으면 주제별로 나누라는 지시
DECOMP_PROMPT = (
    "당신은 귀농귀촌 정책 문서를 검색하기 위한 검색어를 만드는 도우미입니다.\n"
    "사용자 질문을 읽고 문서 검색에 쓸 검색어를 1~3개 만드세요.\n"
    "규칙:\n"
    "1. 질문이 여러 주제(예: 지역, 지원사업, 자금·융자, 자격)를 함께 물으면 주제마다 검색어를 하나씩 만드세요.\n"
    "2. 주제가 하나면 검색어도 하나만 만드세요.\n"
    "3. 검색어는 공공 문서·신문 기사에 쓰일 법한 짧은 명사형 문장으로 쓰세요. 예: '영천 사과 재배 적지', '청년농업인 영농정착 지원 자격'\n"
    "4. 질문에 있는 지역명(예: 영천)과 작물명은 검색어에 유지하세요.\n"
    '5. 다른 설명 없이 JSON만 출력하세요. 형식: {"queries": ["검색어1", "검색어2"]}'
)

# RAG용 시스템 프롬프트: EXP-05의 "지어내지 마라"에 '문서로만 답하라'와 '출처 번호 표시'를 더함
RAG_SYSTEM_PROMPT = (
    "당신은 경상북도 영천시 귀농귀촌 상담 챗봇입니다.\n"
    "규칙:\n"
    "1. 사용자 메시지의 [참고 문서]에 있는 내용만 근거로 한국어로 간결하게 답하세요.\n"
    "2. 문서에 없는 전화번호, 주소, 금액, 지명, 날짜는 절대 지어내지 마세요. "
    "문서에서 답을 찾을 수 없으면 '제공된 자료에서는 확인할 수 없습니다'라고 답하세요.\n"
    "3. 답변의 각 내용 뒤에 근거로 쓴 문서 번호를 [1], [2]처럼 표시하세요.\n"
    "4. 문서끼리 내용이 다르면 더 최근 연도의 문서를 우선하세요."
)

# ----- 색인 불러오기 (처음 한 번만 읽고 재사용) -----
_index = {}


def load_index():
    """index 폴더의 벡터·원문·정보를 메모리에 올린다. 이미 올렸으면 그대로 돌려줌"""
    if not _index:
        _index["info"] = json.loads((INDEX_DIR / "info.json").read_text(encoding="utf-8"))
        _index["vectors"] = np.load(INDEX_DIR / "vectors.npy")
        _index["meta"] = [json.loads(l) for l in (INDEX_DIR / "meta.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return _index


# ----- R: 검색 -----
def retrieve(query, k=TOP_K):
    """질문과 의미가 가장 가까운 조각 k개를 [(유사도, 조각정보), ...] 로 돌려준다"""
    idx = load_index()
    res = requests.post(OLLAMA_EMBED_URL, json={"model": idx["info"]["model"], "input": [query]}, timeout=60)
    res.raise_for_status()
    q = np.array(res.json()["embeddings"][0], dtype=np.float32)
    q /= np.linalg.norm(q)                         # 길이 1로 맞춤 → 내적 = 코사인 유사도
    scores = idx["vectors"] @ q                    # 조각 587개와의 유사도 한 번에 계산
    top = np.argsort(-scores)[:k]                  # 점수 높은 순 k개
    return [(float(scores[i]), idx["meta"][i]) for i in top]


# ----- 질문 분해 (Query Decomposition) -----
def decompose_query(question):
    """
    여러 주제가 섞인 질문을 주제별 검색어 1~3개로 나눈다.
    예: '20대, 사과 농사, 어느 지역에 지원은?' → ['영천 사과 재배 적지', '청년농업인 지원 사업', '귀농 창업 주택 자금 융자']
    실패하면(모델 오류·JSON 형식 아님) 원래 질문 하나만 돌려줌 → 기존 방식과 똑같이 동작
    """
    payload = {
        "model": GEN_MODEL,
        "messages": [{"role": "system", "content": DECOMP_PROMPT},
                     {"role": "user", "content": question}],
        "think": False,
        "stream": False,
        "format": "json",   # Ollama 기능: 출력을 JSON 형식으로 강제 → 파싱 실패를 줄임
        # num_ctx 6144: 답변 호출과 같은 값이어야 함. 다르면 Ollama가 모델을 매번 다시 올려서 수 초씩 느려짐
        "options": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 42, "num_predict": 200, "num_ctx": 6144},
    }
    try:
        res = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=60)
        res.raise_for_status()
        queries = json.loads(res.json()["message"]["content"]).get("queries", [])
        queries = [q.strip() for q in queries if isinstance(q, str) and q.strip()][:3]   # 문자열만, 최대 3개
        return queries or [question]
    except (requests.exceptions.RequestException, ValueError, KeyError, AttributeError):
        return [question]


def retrieve_multi(question, queries, per_query=DECOMP_PER_QUERY, max_chunks=DECOMP_MAX_CHUNKS):
    """
    원래 질문 + 나눈 검색어마다 따로 검색한 뒤, 겹치는 조각은 하나로 합친다.
    합칠 때는 '돌아가며 한 개씩'(라운드 로빈) 뽑는다 → 한 주제가 자리를 다 차지하지 못하게 함
    """
    ranked_lists = [retrieve(question, per_query)] + [retrieve(q, per_query) for q in queries]
    merged, seen = [], set()
    for rank in range(per_query):                 # 각 목록의 1위들 → 2위들 → 3위들 순서로
        for hits in ranked_lists:
            if rank < len(hits):
                score, chunk = hits[rank]
                if chunk["chunk_id"] not in seen:  # 이미 뽑은 조각은 건너뜀
                    seen.add(chunk["chunk_id"])
                    merged.append((score, chunk))
    return merged[:max_chunks]


# 마지막 검색에 쓴 검색어 (평가 CSV·챗봇 화면에 보여 주기용)
last_queries = []


def source_label(chunk):
    """출처 표시용 이름. PDF는 쪽 번호까지. 예: '2026년도 청년농업인영농정착지원사업 시행지침 (22쪽)'"""
    return f"{chunk['title']} ({chunk['page']}쪽)" if chunk.get("page") else chunk["title"]


# ----- A: 프롬프트 조립 -----
def build_user_message(question, hits):
    """찾은 조각에 번호를 붙여 질문 앞에 넣는다. 이 번호가 답변의 [1], [2] 출처 표시가 됨"""
    docs = "\n\n".join(f"[{n}] {source_label(c)}\n{c['text']}" for n, (_, c) in enumerate(hits, start=1))
    return f"[참고 문서]\n{docs}\n\n[질문]\n{question}"


def build_messages(question, k=TOP_K, history=None, search_query=None, decompose=False):
    """
    모델에 보낼 메시지 목록과 검색 결과를 함께 돌려준다.
    history: 이전 대화 [{"role", "content"}] (챗봇 화면용). 평가는 None
    search_query: 검색에 쓸 문장 (없으면 question). 챗봇은 '그건 몇 살까지?' 같은 후속 질문을 위해 직전 질문을 붙여 검색
    decompose: True면 질문을 주제별 검색어로 나눠 따로 검색한 뒤 합침 (k 대신 DECOMP_MAX_CHUNKS 사용)
    """
    global last_queries
    query = search_query or question
    if decompose:
        last_queries = decompose_query(query)          # ① 질문 나누기 (qwen3 한 번 더 호출)
        hits = retrieve_multi(query, last_queries)      # ② 나눈 검색어마다 검색 → ③ 합치기
    else:
        last_queries = [query]
        hits = retrieve(query, k)
    messages = [{"role": "system", "content": RAG_SYSTEM_PROMPT}]
    messages += history or []                      # 이전 대화는 문서 없이 그대로 (입력 길이 절약)
    messages.append({"role": "user", "content": build_user_message(question, hits)})
    return messages, hits
