"""
평가 질문 28개를 모델에 물어보고 결과를 CSV로 저장하는 스크립트
실행 예:
  기준 점수      : .venv/Scripts/python.exe step3_eval.py
  시스템 프롬프트: .venv/Scripts/python.exe step3_eval.py --exp sysprompt --sys
  RAG            : .venv/Scripts/python.exe step3_eval.py --exp rag --rag
  RAG + 질문 분해: .venv/Scripts/python.exe step3_eval.py --exp rag_decomp --rag --decomp
  시험용 질문    : .venv/Scripts/python.exe step3_eval.py --exp test_rag --rag --questions test_questions.json
"""
import argparse                 # 명령어 뒤에 붙이는 옵션(--exp, --sys, --rag)을 읽기 위한 라이브러리
import csv                      # CSV(엑셀로 열 수 있는 표 파일) 저장용
import json                     # questions.json 파일을 읽기 위한 라이브러리
import re
import time                     # 응답시간 측정용
from datetime import datetime   # 결과 파일 이름에 날짜·시간을 붙이기 위해
from pathlib import Path        # 파일·폴더 경로를 다루는 도구

import requests                 # Ollama API에 HTTP 요청을 보내는 라이브러리

# ===== 설정 (실험 조건을 바꿀 때는 여기만 수정) =====
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"  # localhost 대신 127.0.0.1: Windows에서 localhost는 IPv6(::1)부터 시도해 호출마다 약 2초 손실 (12/3 step6_speed_check.py 측정)
MODEL = "qwen3:8b"
QUESTIONS_FILE = "questions.json"   # 평가 질문 28개가 들어 있는 파일
RESULT_DIR = Path("results")        # 결과 CSV를 저장할 폴더
TIMEOUT_SEC = 120                  # 한 문항 최대 대기 시간(초). 넘으면 그 문항만 실패 처리하고 다음으로

# 생성 옵션: Qwen3 공식 권장값(non-thinking 모드) + 재현용 시드 + 출력 길이 상한
GEN_OPTIONS = {
    "temperature": 0.7,  # 무작위성. 0(greedy)은 Qwen3에서 무한 반복을 일으킬 수 있어 공식 권장값 사용
    "top_p": 0.8,        # 확률 상위 80% 단어 안에서만 고르기
    "top_k": 20,         # 후보 단어를 상위 20개로 제한
    "min_p": 0,
    "seed": 42,          # 난수 시드 고정 → 같은 조건이면 다시 돌려도 같은 결과
    "num_predict": 1024, # 답변 최대 1024토큰. 반복 루프에 빠져도 여기서 강제로 멈춤
}
# RAG는 문서 조각 5개(약 2,000~3,000토큰)가 입력에 붙는다.
# 기본 입력 한도(num_ctx 4096) = 입력 + 답변 합계라서, 답변까지 더하면 넘칠 수 있음
# → 넘치면 Ollama가 앞부분(시스템 프롬프트!)부터 잘라 버리므로 RAG일 때만 6144로 늘린다
RAG_NUM_CTX = 6144

# 챗봇 화면(app.py)과 똑같은 시스템 프롬프트. --sys 옵션을 줄 때만 사용
SYSTEM_PROMPT = (
    "당신은 경상북도 영천시 귀농귀촌 상담 챗봇입니다. 한국어로 간결하게 답하세요. "
    "확실하지 않은 전화번호, 주소, 금액, 지명은 지어내지 말고 "
    "'정확한 정보는 영천시 농업기술센터나 귀농귀촌종합센터에 확인이 필요합니다'라고 답하세요."
)

# 모델이 "모른다/확인 필요"라고 답했는지 찾는 표현들 → '회피' 열에 표시 (지어내지 않고 물러선 답변)
HEDGE_WORDS = ["확인이 필요", "확인하시기 바랍니다", "문의하시기 바랍니다", "알 수 없", "정확한 정보는", "확인할 수 없"]


def ask(messages, options):
    """메시지 목록을 보내고 (답변, 걸린 시간, 생성 토큰 수, 속도, 종료 이유, 입력 토큰 수)를 돌려준다"""
    payload = {
        "model": MODEL,
        "messages": messages,
        "think": False,      # thinking 끄기 (2단계 측정: 응답 79% 단축)
        "stream": False,     # 완성된 답을 한 번에 받기
        "options": options,
    }
    start = time.perf_counter()
    res = requests.post(OLLAMA_URL, json=payload, timeout=TIMEOUT_SEC)
    res.raise_for_status()
    elapsed = time.perf_counter() - start

    data = res.json()
    answer = data["message"]["content"]
    tokens = data.get("eval_count", 0)
    eval_sec = data.get("eval_duration", 0) / 1e9
    speed = tokens / eval_sec if eval_sec else 0
    # done_reason: "stop"=정상 종료, "length"=1024토큰 상한에 걸려 잘림(반복 루프 의심)
    done_reason = data.get("done_reason", "")
    prompt_tokens = data.get("prompt_eval_count", 0)   # 모델이 읽은 입력 길이 (RAG면 문서 조각만큼 늘어남)
    return answer, elapsed, tokens, speed, done_reason, prompt_tokens


def normalize(text):
    """비교하기 쉽게 공백과 쉼표를 지운다. 예: '7,500만 원' → '7500만원'"""
    return text.replace(" ", "").replace(",", "")


def keyword_score(answer, keywords):
    """
    답변에 핵심 키워드가 몇 개 들어 있는지 비율(0~1)로 계산한다. (자동 채점 '참고용')
    'A|B' 형식은 A나 B 중 하나만 있어도 맞은 것으로 친다.
    """
    if not keywords:
        return 0.0
    ans = normalize(answer)
    hit = 0
    for kw in keywords:
        options = [normalize(k) for k in kw.split("|")]   # "화북|자양" → ["화북", "자양"]
        if any(opt in ans for opt in options):            # 하나라도 답변에 있으면 적중
            hit += 1
    return hit / len(keywords)


def find_forbidden(answer, forbidden):
    """틀린 정보로 확인된 단어(예: 농림해양부)가 답변에 나오면 그 단어 목록을 돌려준다"""
    return [w for w in forbidden if w in answer]


def is_hedge(answer):
    """답변에 '확인이 필요' 같은 회피 표현이 있으면 True"""
    return any(w in answer for w in HEDGE_WORDS)


def main():
    # 0) 명령어 옵션 읽기
    #    --exp 이름 : 결과 파일 이름 앞부분 (기본 baseline)
    #    --sys      : 시스템 프롬프트를 넣어서 질문 (EXP-05)
    #    --rag      : 문서 검색 결과를 붙여서 질문 (RAG 전용 시스템 프롬프트 포함)
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="baseline", help="실험 이름 (결과 파일명에 사용)")
    parser.add_argument("--sys", action="store_true", help="시스템 프롬프트 사용")
    parser.add_argument("--rag", action="store_true", help="RAG 사용 (검색 + 문서 붙이기)")
    parser.add_argument("--k", type=int, default=5, help="RAG에서 붙일 조각 수")
    parser.add_argument("--decomp", action="store_true", help="질문을 주제별 검색어로 나눠 검색 (--rag와 함께)")
    # 6단계(12/3): 개발용 28문항(questions.json)과 별도로, 결과를 보고 고치지 않는 시험용 질문 파일을 지정
    parser.add_argument("--questions", default=QUESTIONS_FILE, help="질문 파일 (기본 questions.json, 시험용 test_questions.json)")
    args = parser.parse_args()

    if args.rag:
        import rag                      # RAG일 때만 불러옴 (검색 색인이 없어도 기준 점수 측정은 되도록)
        rag.load_index()                # 색인을 미리 메모리에 올림
        options = {**GEN_OPTIONS, "num_ctx": RAG_NUM_CTX}
        mode = f"RAG (조각 {args.k}개, num_ctx {RAG_NUM_CTX})"
        if args.decomp:
            mode = f"RAG + 질문 분해 (검색어당 {rag.DECOMP_PER_QUERY}개, 최대 {rag.DECOMP_MAX_CHUNKS}개, num_ctx {RAG_NUM_CTX})"
    else:
        options = GEN_OPTIONS
        mode = "시스템 프롬프트" if args.sys else "없음"

    # 1) 질문 파일 읽기 (utf-8: 한글이 깨지지 않게)
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    print(f"모델: {MODEL} / 질문 {len(questions)}개 ({args.questions}) / 실험: {args.exp} / 모드: {mode}\n")

    # 2) 결과 파일 경로 정하기. 예: results/rag_20261202_1700.csv
    RESULT_DIR.mkdir(exist_ok=True)   # results 폴더가 없으면 만든다
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_path = RESULT_DIR / f"{args.exp}_{stamp}.csv"

    fields = ["번호", "유형", "질문", "기대정답", "모델답변", "응답시간(초)", "입력토큰", "생성토큰",
              "속도(tokens/s)", "종료이유", "키워드적중률", "금지어", "회피", "인용번호", "검색어", "검색시간(초)", "검색조각",
              "채점(정답/부분/오답/환각)"]
    rows = []

    # 3) CSV 파일을 먼저 열어 두고, 한 문항 끝날 때마다 바로 저장 (중간에 멈춰도 결과가 남음)
    #    utf-8-sig: 엑셀에서 열었을 때 한글이 깨지지 않는 인코딩
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for q in questions:
            # 4) 모드에 따라 모델에 보낼 메시지 만들기
            hits = []
            search_sec = 0.0
            if args.rag:
                t0 = time.perf_counter()
                messages, hits = rag.build_messages(q["question"], k=args.k, decompose=args.decomp)   # 검색(R) + 문서 붙이기(A)
                search_sec = time.perf_counter() - t0   # 질문 분해 시 qwen3 호출 시간까지 포함
            else:
                messages = []
                if args.sys:
                    messages.append({"role": "system", "content": SYSTEM_PROMPT})
                messages.append({"role": "user", "content": q["question"]})

            # 5) 답변 생성(G). 실패해도 멈추지 않고 기록만 남기고 다음 문항으로
            try:
                answer, elapsed, tokens, speed, done_reason, prompt_tokens = ask(messages, options)
            except requests.exceptions.RequestException as e:   # 타임아웃·연결 오류 등
                answer, elapsed, tokens, speed, done_reason, prompt_tokens = f"[오류] {type(e).__name__}", TIMEOUT_SEC, 0, 0, "error", 0

            score = keyword_score(answer, q["keywords"])
            bad = find_forbidden(answer, q["forbidden"])
            hedge = is_hedge(answer)
            cites = sorted(set(re.findall(r"\[(\d+)\]", answer)))   # 답변에 적힌 출처 번호 [1], [3] …

            # 진행 상황 한 줄 출력. 금지어 ⚠, 회피 ↩, 길이 초과로 잘림 ✂, 오류 ✖ 표시
            flags = ""
            if hedge:
                flags += " ↩ 회피"
            if bad:
                flags += f" ⚠ 금지어: {', '.join(bad)}"
            if done_reason == "length":
                flags += " ✂ 1024토큰에서 잘림(반복 의심)"
            if done_reason == "error":
                flags += " ✖ 오류"
            extra = f" | 입력 {prompt_tokens:4d}토큰 | 인용 {','.join(cites) or '-'}" if args.rag else ""
            if args.decomp:
                extra += f" | 검색 {search_sec:.1f}초 · 검색어 {len(rag.last_queries)}개"
            print(f"[{q['no']:2d}/{len(questions)}] {elapsed:5.1f}초 | 키워드 {score:4.0%}{extra} | {q['question'][:24]}...{flags}")

            row = {
                "번호": q["no"],
                "유형": q["type"],
                "질문": q["question"],
                "기대정답": q["expected"],
                "모델답변": answer,
                "응답시간(초)": round(elapsed, 1),
                "입력토큰": prompt_tokens,
                "생성토큰": tokens,
                "속도(tokens/s)": round(speed, 1),
                "종료이유": done_reason,
                "키워드적중률": round(score, 2),
                "금지어": ", ".join(bad),
                "회피": "O" if hedge else "",
                "인용번호": ",".join(cites),
                "검색어": " / ".join(rag.last_queries) if args.rag else "",   # 질문 분해로 만든 검색어 (분해 안 하면 원래 질문)
                "검색시간(초)": round(search_sec, 2),
                # 몇 번 조각이 어느 문서였는지 (채점할 때 '근거를 제대로 썼나' 확인용)
                "검색조각": " | ".join(f"[{n}] {c['chunk_id']} ({s:.2f})" for n, (s, c) in enumerate(hits, start=1)),
                "채점(정답/부분/오답/환각)": "",   # 사람이 직접 채우는 칸
            }
            writer.writerow(row)
            f.flush()          # 버퍼에 쌓아 두지 말고 지금 바로 디스크에 쓰기
            rows.append(row)

    # 6) 요약 출력 → 노션 실험 기록에 옮길 숫자 (오류 문항은 시간 평균에서 제외)
    n = len(rows)
    ok = [r for r in rows if r["종료이유"] != "error"]
    avg = lambda key: sum(r[key] for r in ok) / len(ok) if ok else 0
    print("\n===== 요약 =====")
    print(f"평균 응답시간     : {avg('응답시간(초)'):.1f}초 (오류 제외)")
    if args.rag:
        print(f"평균 검색 시간    : {avg('검색시간(초)'):.2f}초 (답변 시간 별도)")
    print(f"평균 입력 길이    : {avg('입력토큰'):.0f}토큰")
    print(f"평균 답변 길이    : {avg('생성토큰'):.0f}토큰")
    print(f"회피(확인 필요)   : {sum(1 for r in rows if r['회피'])}문항")
    if args.rag:
        print(f"출처 번호 표시    : {sum(1 for r in rows if r['인용번호'])}/{n}문항")
    print(f"키워드 평균 적중률: {sum(r['키워드적중률'] for r in rows) / n:.0%}  (참고용 자동 점수)")
    print(f"키워드 전부 적중  : {sum(1 for r in rows if r['키워드적중률'] == 1.0)}/{n}문항")
    print(f"금지어 등장       : {sum(1 for r in rows if r['금지어'])}문항")
    print(f"길이 초과로 잘림  : {sum(1 for r in rows if r['종료이유'] == 'length')}문항")
    print(f"오류              : {n - len(ok)}문항")
    print(f"결과 파일         : {out_path}")


if __name__ == "__main__":
    main()
