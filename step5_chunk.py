"""
5단계-2: 수집한 문서에서 글자를 뽑고, 검색하기 좋은 크기의 조각(청크)으로 자르는 스크립트
입력: docs 폴더의 .txt(웹 페이지)와 .pdf(지침)
출력: chunks.jsonl (조각 하나당 한 줄: 출처·쪽 번호·본문)
실행: .venv/Scripts/python.exe step5_chunk.py
"""
import json
import re
from pathlib import Path

from pypdf import PdfReader   # PDF에서 글자를 뽑는 라이브러리 (순수 파이썬, BSD 라이선스)

DOCS_DIR = Path("docs")
SOURCES_FILE = "sources.json"
OUT_FILE = Path("chunks.jsonl")   # jsonl: 한 줄에 JSON 하나씩. 큰 데이터를 줄 단위로 다루기 쉬움

CHUNK_SIZE = 500      # 조각 하나의 목표 길이(글자). 한국어 500자 ≈ 모델 입력 토큰 300~500개
OVERLAP = 100         # 앞 조각의 끝 100자를 다음 조각 앞에 겹쳐 넣음 → 문장이 경계에서 잘려도 의미가 이어짐
MIN_CHUNK = 50        # 이보다 짧은 조각(쪽 번호, 머리글만 남은 것)은 버림


def hangul_ratio(text):
    """글자 중 한글 비율. PDF 추출이 깨지면(이상한 기호만 나오면) 이 값이 낮아짐 → 품질 점검용"""
    letters = re.findall(r"\S", text)
    if not letters:
        return 0.0
    return len(re.findall(r"[가-힣]", text)) / len(letters)


def normalize(text):
    """공백 정리: 연속 공백은 하나로, 3줄 이상 빈 줄은 1줄로"""
    text = re.sub(r"[ \t　]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    """
    글을 size 글자 안팎으로 자른다. 단, 아무 데서나 자르지 않고
    size 근처의 '줄바꿈 → 문장 끝(다. 요.) → 공백' 순서로 자연스러운 경계를 찾아 자른다.
    """
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            # 조각 뒷부분(절반 이후)에서 가장 마지막 경계를 찾는다
            for sep in ["\n", "다. ", "요. ", ". ", " "]:
                pos = window.rfind(sep, size // 2)
                if pos != -1:
                    end = start + pos + len(sep)
                    break
        piece = text[start:end].strip()
        if len(piece) >= MIN_CHUNK:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)   # 겹치기만큼 뒤로 물러나서 다음 조각 시작
    return chunks


def load_documents():
    """docs 폴더의 문서를 (출처 정보, 쪽 번호, 글자) 목록으로 읽는다"""
    sources = {s["id"]: s for s in json.loads(Path(SOURCES_FILE).read_text(encoding="utf-8"))}
    pages = []   # [(source_id, page_no, text)]
    for src_id in sources:
        txt, pdf = DOCS_DIR / f"{src_id}.txt", DOCS_DIR / f"{src_id}.pdf"
        if pdf.exists():
            reader = PdfReader(pdf)
            for i, page in enumerate(reader.pages, start=1):   # PDF는 쪽 단위로 읽어서 쪽 번호를 남김 → 답변에 "지침 12쪽" 출처 표시 가능
                pages.append((src_id, i, normalize(page.extract_text() or "")))
        elif txt.exists():
            body = txt.read_text(encoding="utf-8").split("---\n", 1)[-1]   # 머리말(제목·출처) 제외한 본문
            pages.append((src_id, None, normalize(body)))
        else:
            print(f"⚠ 파일 없음: {src_id}")
    return sources, pages


def main():
    sources, pages = load_documents()
    records, stats = [], {}

    for src_id, page_no, text in pages:
        for k, piece in enumerate(split_text(text)):
            s = sources[src_id]
            records.append({
                "chunk_id": f"{src_id}#p{page_no or 0}-{k}",   # 조각 고유 이름. 예: guide_youth_2026#p12-0
                "source_id": src_id,
                "title": s["title"],
                "url": s["url"],
                "kind": s["kind"],
                "page": page_no,
                "text": piece,
            })
            st = stats.setdefault(src_id, {"chunks": 0, "chars": 0, "hangul": []})
            st["chunks"] += 1
            st["chars"] += len(piece)
            st["hangul"].append(hangul_ratio(piece))

    with OUT_FILE.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")   # ensure_ascii=False: 한글을 그대로 저장

    # 문서별 요약 + 품질 경고
    print(f"{'문서':<26} {'조각':>5} {'평균길이':>7} {'한글비율':>7}")
    for src_id, st in stats.items():
        ratio = sum(st["hangul"]) / len(st["hangul"])
        warn = "  ⚠ 추출 품질 확인" if ratio < 0.4 else ""
        print(f"{src_id:<26} {st['chunks']:>5} {st['chars'] // st['chunks']:>7} {ratio:>7.0%}{warn}")
    print(f"\n총 {len(records)}개 조각 → {OUT_FILE}")

    # 눈으로 확인할 샘플: PDF 조각 하나 출력
    sample = next((r for r in records if r["page"]), records[0] if records else None)
    if sample:
        print(f"\n--- 샘플: {sample['chunk_id']} ---\n{sample['text'][:300]}")


if __name__ == "__main__":
    main()
