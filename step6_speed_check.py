"""
6단계: 검색이 왜 2초나 걸리는지 원인을 찾는 진단 스크립트 (코드 수정 없이 측정만)
실행: .venv/Scripts/python.exe step6_speed_check.py

의심 원인 두 가지를 각각 따로 잰다
  A) 주소 문제: 'localhost'가 IPv6(::1)로 먼저 연결을 시도했다가 실패하고 IPv4(127.0.0.1)로 넘어가며 매번 약 2초를 잃는다 (Windows에서 흔함)
  B) 모델 재적재: 임베딩 모델(bge-m3)이 호출할 때마다 GPU에 다시 올라간다
"""
import time

import requests

HOSTS = {"localhost": "http://localhost:11434", "127.0.0.1": "http://127.0.0.1:11434"}
EMBED_MODEL = "bge-m3"
GEN_MODEL = "qwen3:8b"
QUERY = "청년농업인 영농정착지원사업은 몇 살까지 신청할 수 있나요?"
REPEAT = 3


def show_loaded(base):
    """지금 GPU에 올라가 있는 모델 목록 (ollama ps와 같은 정보)"""
    models = requests.get(f"{base}/api/ps", timeout=10).json().get("models", [])
    for m in models:
        print(f"    - {m['name']:<16} VRAM {m.get('size_vram', 0) / 1e9:.2f}GB")
    if not models:
        print("    - (올라간 모델 없음)")


def embed_once(base):
    """임베딩 한 번 호출. (전체 걸린 시간, Ollama 내부 처리 시간, 그중 모델 적재 시간)을 초 단위로 돌려준다"""
    t0 = time.perf_counter()
    res = requests.post(f"{base}/api/embed", json={"model": EMBED_MODEL, "input": [QUERY]}, timeout=120)
    res.raise_for_status()
    wall = time.perf_counter() - t0                    # 파이썬에서 잰 시간 = 사용자가 기다리는 시간
    data = res.json()
    server = data.get("total_duration", 0) / 1e9       # Ollama 안에서 실제로 일한 시간
    load = data.get("load_duration", 0) / 1e9          # 그중 모델을 GPU에 올리는 데 쓴 시간
    return wall, server, load


def chat_once(base):
    """답변 모델을 짧게 한 번 호출 (RAG와 같은 num_ctx) → 그 뒤 임베딩 모델이 내려가는지 보기 위함"""
    requests.post(f"{base}/api/chat", json={
        "model": GEN_MODEL, "messages": [{"role": "user", "content": "안녕"}],
        "think": False, "stream": False, "options": {"num_predict": 5, "num_ctx": 6144},
    }, timeout=120).raise_for_status()


def measure(label, base):
    print(f"\n[{label}] 임베딩 {REPEAT}번 연속")
    for i in range(REPEAT):
        wall, server, load = embed_once(base)
        gap = wall - server                            # Ollama 밖에서 사라진 시간 (연결·전송)
        print(f"  {i + 1}회: 전체 {wall:5.2f}초 = Ollama 처리 {server:5.2f}초 (모델 적재 {load:4.2f}초) + 연결·전송 {gap:5.2f}초")


def main():
    base = HOSTS["127.0.0.1"]
    print("현재 GPU에 올라간 모델:")
    show_loaded(base)

    # A) 주소 비교: 같은 일을 주소만 바꿔서
    measure("주소 localhost (지금 rag.py 설정)", HOSTS["localhost"])
    measure("주소 127.0.0.1", HOSTS["127.0.0.1"])

    # B) 답변 모델 호출 뒤에 임베딩 모델이 다시 올라가는지
    print("\n[답변 모델(qwen3) 호출 직후] 임베딩 1번 — RAG에서 질문마다 일어나는 순서")
    chat_once(base)
    wall, server, load = embed_once(base)
    print(f"  전체 {wall:5.2f}초 = Ollama 처리 {server:5.2f}초 (모델 적재 {load:4.2f}초) + 연결·전송 {wall - server:5.2f}초")

    print("\n측정 후 GPU에 올라간 모델:")
    show_loaded(base)

    print("\n[읽는 법]")
    print("  · '연결·전송'이 localhost에서만 약 2초 → 원인 A (주소). 127.0.0.1로 바꾸면 해결")
    print("  · '모델 적재'가 매번 1초 이상 → 원인 B (재적재). keep_alive 또는 동시 적재 설정 필요")
    print("  · 둘 다 0.1초 안팎인데 전체가 느리면 → 다른 원인 (결과를 그대로 보내 주세요)")


if __name__ == "__main__":
    main()
