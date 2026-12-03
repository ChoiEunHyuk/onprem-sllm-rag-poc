import time       # 응답시간을 재기 위한 시계 기능
import requests   # HTTP 요청을 보내는 라이브러리 (Java의 RestTemplate, curl과 같은 역할)

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"  # localhost 대신 127.0.0.1: Windows에서 localhost는 IPv6(::1)부터 시도해 호출마다 약 2초 손실 (12/3 step6_speed_check.py 측정)
MODEL = "qwen3:8b"                               # 사용할 모델 이름 (ollama list에 나오는 이름)


def ask(question):
    """질문 하나를 보내고 (답변, 걸린 시간, 토큰 수, 속도)를 돌려주는 함수"""

    # 요청 본문(JSON). 백엔드에서 API에 보내는 request body와 똑같습니다
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": question}],  # 대화 내용. role=user는 "사용자가 한 말"
        "think": False,    # thinking(생각 과정) 끄기 → 아까 측정한 대로 응답이 79% 빨라짐
        "stream": False,   # 답을 한 글자씩 받지 않고 완성된 답을 한 번에 받기
    }

    start = time.perf_counter()                                   # 시계 시작
    res = requests.post(OLLAMA_URL, json=payload, timeout=300)    # POST 요청 전송 (최대 300초 대기)
    res.raise_for_status()                                        # HTTP 에러(404, 500 등)면 여기서 바로 멈춤
    elapsed = time.perf_counter() - start                         # 시계 정지 → 실제 걸린 시간(초)

    data = res.json()                              # 응답 JSON을 Python 딕셔너리로 변환
    answer = data["message"]["content"]            # 모델이 만든 답변 텍스트
    tokens = data.get("eval_count", 0)             # 생성한 토큰 수
    eval_sec = data.get("eval_duration", 0) / 1e9  # 생성에 걸린 시간 (나노초 → 초)
    speed = tokens / eval_sec if eval_sec else 0   # 초당 토큰 수 = --verbose의 eval rate와 같은 값
    return answer, elapsed, tokens, speed


# 이 파일을 직접 실행했을 때만 아래 코드가 돈다는 뜻 (Java의 main 메서드 같은 역할)
if __name__ == "__main__":
    question = "영천시에서 귀농하는 20대가 받을 수 있는 지원사업을 알려줘"

    times = []                       # 매 회 응답시간을 모아 둘 리스트
    for i in range(3):               # 같은 질문을 3번 반복 (첫 회가 느린지 확인하는 용도)
        answer, elapsed, tokens, speed = ask(question)
        times.append(elapsed)
        print(f"[{i + 1}회] 응답 {elapsed:.1f}초 / {tokens}토큰 / {speed:.1f} tokens/s")

    print(f"\n평균 응답시간: {sum(times) / len(times):.1f}초")   # 보고서에 쓸 숫자
    print("\n--- 마지막 답변 ---")
    print(answer)