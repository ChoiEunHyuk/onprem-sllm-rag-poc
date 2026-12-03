"""
5단계-4: 검색 정확도 측정 (답변 모델 없이 '검색'만 평가)
28문항마다 질문을 임베딩 → 가장 가까운 조각 k개 검색 → 그 안에 정답 근거(키워드)가 다 들어 있는지 확인
출력: results/retrieval_날짜.csv + 요약 (Hit@1, Hit@3, Hit@5)
실행: .venv/Scripts/python.exe step5_retrieval_eval.py
"""
import csv
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import requests

OLLAMA_EMBED_URL = "http://127.0.0.1:11434/api/embed"  # localhost 대신 127.0.0.1: Windows에서 localhost는 IPv6(::1)부터 시도해 호출마다 약 2초 손실 (12/3 step6_speed_check.py 측정)
INDEX_DIR = Path("index")
QUESTIONS_FILE = "questions.json"
RESULT_DIR = Path("results")
TOP_K = 5


def normalize(text):
    """비교용 정리: 공백·쉼표·가운뎃점(·‧ㆍ) 제거. 예: '상‧하반기' → '상하반기', '7,500만 원' → '7500만원'"""
    return re.sub(r"[\s,·‧ㆍ]", "", text)


def coverage(text, keywords):
    """키워드 그룹 중 몇 개가 text에 들어 있는지 비율. 'A|B'는 둘 중 하나만 있으면 됨"""
    t = normalize(text)
    hit = sum(any(normalize(o) in t for o in kw.split("|")) for kw in keywords)
    return hit / len(keywords) if keywords else 0.0


def main():
    info = json.loads((INDEX_DIR / "info.json").read_text(encoding="utf-8"))
    vectors = np.load(INDEX_DIR / "vectors.npy")
    meta = [json.loads(l) for l in (INDEX_DIR / "meta.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    questions = json.loads(Path(QUESTIONS_FILE).read_text(encoding="utf-8"))
    print(f"색인: {info['count']}개 조각, 모델 {info['model']} / 질문 {len(questions)}개 / Top-{TOP_K}\n")

    # 질문 28개를 한 번에 임베딩 (색인과 반드시 같은 모델!)
    res = requests.post(OLLAMA_EMBED_URL, json={"model": info["model"], "input": [q["question"] for q in questions]}, timeout=300)
    res.raise_for_status()
    qvecs = np.array(res.json()["embeddings"], dtype=np.float32)
    qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True)

    # 핵심 한 줄: (질문 28개 × 1024) @ (1024 × 조각 587개) = 질문별·조각별 코사인 유사도 표(28 × 587)
    scores = qvecs @ vectors.T

    rows, hits = [], {1: 0, 3: 0, 5: 0}
    for i, q in enumerate(questions):
        top = np.argsort(-scores[i])[:TOP_K]          # 점수가 높은 순서로 조각 번호 5개
        # Hit@k: 상위 k개 조각을 합친 글에 정답 키워드가 '전부' 들어 있으면 성공
        #        (#28처럼 정답이 여러 문서에 흩어진 질문도 공정하게 평가하기 위해 '합친 글' 기준)
        cov = {k: coverage("\n".join(meta[j]["text"] for j in top[:k]), q["keywords"]) for k in (1, 3, 5)}
        for k in hits:
            hits[k] += cov[k] == 1.0
        mark = "✅" if cov[5] == 1.0 else ("△" if cov[5] > 0 else "❌")
        best = meta[top[0]]
        print(f"[{q['no']:2d}] {mark} @1 {cov[1]:4.0%} @3 {cov[3]:4.0%} @5 {cov[5]:4.0%} | 1위 {scores[i][top[0]]:.3f} {best['chunk_id']}")

        rows.append({
            "번호": q["no"], "유형": q["type"], "질문": q["question"], "키워드": " / ".join(q["keywords"]),
            "커버@1": round(cov[1], 2), "커버@3": round(cov[3], 2), "커버@5": round(cov[5], 2),
            "1위_점수": round(float(scores[i][top[0]]), 3),
            "검색결과_top5": " | ".join(meta[j]["chunk_id"] for j in top),
            "1위_조각_앞부분": best["text"][:150].replace("\n", " "),
        })

    RESULT_DIR.mkdir(exist_ok=True)
    out = RESULT_DIR / f"retrieval_{info['model'].replace(':', '-')}_{datetime.now():%Y%m%d_%H%M}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    n = len(questions)
    print("\n===== 검색 정확도 (정답 키워드가 상위 k개 안에 전부 있는 비율) =====")
    for k in (1, 3, 5):
        print(f"Hit@{k}: {hits[k]}/{n} ({hits[k] / n:.0%})")
    print(f"결과 파일: {out}")


if __name__ == "__main__":
    main()
