"""
5단계-3: 조각(청크) 587개를 bge-m3로 임베딩해서 파일로 저장하는 스크립트 (= 검색용 색인 만들기)
입력: chunks.jsonl
출력: index/vectors.npy (조각별 1024차원 좌표), index/meta.jsonl (조각 원문·출처), index/info.json
실행: .venv/Scripts/python.exe step5_index.py
"""
import json
import time
from pathlib import Path

import numpy as np      # 숫자 배열(행렬) 계산 라이브러리. 벡터 저장과 유사도 계산에 사용
import requests

OLLAMA_EMBED_URL = "http://127.0.0.1:11434/api/embed"  # localhost 대신 127.0.0.1: Windows에서 localhost는 IPv6(::1)부터 시도해 호출마다 약 2초 손실 (12/3 step6_speed_check.py 측정)
EMBED_MODEL = "bge-m3"
CHUNKS_FILE = Path("chunks.jsonl")
INDEX_DIR = Path("index")
BATCH = 16              # 한 번에 16개 조각씩 보냄 (한 개씩 보내는 것보다 훨씬 빠름)


def embed(texts):
    """문장 목록을 보내 벡터 목록을 받는다. 길이가 1이 되도록 정규화해서 돌려줌"""
    res = requests.post(OLLAMA_EMBED_URL, json={"model": EMBED_MODEL, "input": texts}, timeout=300)
    res.raise_for_status()
    vecs = np.array(res.json()["embeddings"], dtype=np.float32)
    # 정규화: 모든 벡터의 길이를 1로 맞춤 → 이후 '내적(곱해서 더하기)'만 하면 코사인 유사도가 됨
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def cosine(a, b):
    """정규화된 두 벡터의 코사인 유사도 (1에 가까울수록 의미가 비슷)"""
    return float(np.dot(a, b))


def sanity_check():
    """임베딩이 한국어 의미를 제대로 잡는지 3문장으로 확인: 비슷한 문장끼리 점수가 더 높아야 정상"""
    v = embed(["사과 농사 지원금", "과수 재배 보조사업", "영천시의 면적과 인구"])
    similar, different = cosine(v[0], v[1]), cosine(v[0], v[2])
    print(f"[점검] '사과 농사 지원금' ↔ '과수 재배 보조사업' : {similar:.3f}")
    print(f"[점검] '사과 농사 지원금' ↔ '영천시의 면적과 인구': {different:.3f}")
    print("       → " + ("정상 (비슷한 문장 점수가 더 높음)\n" if similar > different else "⚠ 이상: 모델 이름·한글 인코딩 확인\n"))


def main():
    sanity_check()

    chunks = [json.loads(line) for line in CHUNKS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"조각 {len(chunks)}개 임베딩 시작 (모델: {EMBED_MODEL}, {BATCH}개씩)")

    start = time.perf_counter()
    all_vecs = []
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        # 제목을 앞에 붙여 임베딩 → "어느 문서의 조각인지" 맥락이 좌표에 반영됨 (짧은 조각의 검색 품질 향상)
        texts = [f"{c['title']}\n{c['text']}" for c in batch]
        all_vecs.append(embed(texts))
        done = min(i + BATCH, len(chunks))
        print(f"\r  {done}/{len(chunks)}", end="")
    elapsed = time.perf_counter() - start
    vectors = np.vstack(all_vecs)    # 조각 수 × 1024 크기의 행렬 하나로 합치기

    # 저장: 벡터는 numpy 파일, 원문·출처는 같은 순서로 jsonl (n번째 벡터 = n번째 줄)
    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", vectors)
    with (INDEX_DIR / "meta.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    info = {"model": EMBED_MODEL, "count": len(chunks), "dims": int(vectors.shape[1]),
            "seconds": round(elapsed, 1), "size_mb": round(vectors.nbytes / 1e6, 2)}
    (INDEX_DIR / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n\n완료: {info['count']}개 × {info['dims']}차원, {info['seconds']}초, 벡터 파일 {info['size_mb']}MB → {INDEX_DIR}\\")


if __name__ == "__main__":
    main()
