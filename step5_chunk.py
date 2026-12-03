"""
5단계-2: 수집한 문서에서 글자를 뽑고, 검색하기 좋은 크기의 조각(청크)으로 자르는 스크립트
입력: docs 폴더의 .txt(웹 페이지)와 .pdf(지침)
출력: chunks.jsonl (조각 하나당 한 줄: 출처·쪽 번호·본문)
      chunks_removed.txt (잡음으로 판단해 지운 줄 목록 → 사람이 눈으로 검토)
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
REMOVED_LOG = Path("chunks_removed.txt")

# ----- 웹 문서 잡음 제거 (6단계, 12/3) -----
# 웹 페이지 본문에 메뉴·공유 버튼·사진 설명이 섞여 조각의 의미 좌표가 엉뚱한 쪽으로 끌려감
# (예: 사과 기사 첫 조각이 '안동 멜론' 사진 설명으로 시작 → '영천 사과 적지' 질문에 검색 안 됨)
# 특정 문서·질문용이 아니라 모든 웹 문서에 같은 규칙을 적용한다
MENU_MAX_LEN = 15     # 이 길이 이하이고 문장으로 끝나지 않는 줄 = 메뉴·버튼 이름 후보
MENU_MIN_RUN = 4      # 그런 줄이 이만큼 이상 연달아 나오면 메뉴 덩어리로 판단
SENT_END = re.compile(r"(다|요|죠|까)[.?!]?$|[.?!]$")                      # 문장 끝 모양
CAPTION = re.compile(r"^▲|(기자|사진|제공|제)\s*$|/\s*\S+\s*제공")          # 사진 설명 모양 (▲로 시작, '○○ 기자'·'○○ 제공'으로 끝남)
KEEP_LINK = re.compile(r"www\.|https?://|\.(go|or|co)\.kr|\.com")           # 주소는 정보이므로 지우지 않음


def is_short_label(line):
    """짧고 문장으로 끝나지 않는 줄 (예: '홈으로', '공유하기', '기획행정')"""
    return len(line) <= MENU_MAX_LEN and not SENT_END.search(line)


def is_tech_junk(line):
    """한글·공백 없이 영문 기호로 된 긴 줄 (예: '/WEB-INF/jsp/...', 'fnctId=bbs'). 전화번호·날짜·주소는 제외"""
    return (len(line) >= 10 and " " not in line and not re.search(r"[가-힣]", line)
            and re.search(r"[A-Za-z_/=]", line) and not KEEP_LINK.search(line))


def remove_noise(text, kind):
    """
    웹 문서에서 메뉴 덩어리·기술 찌꺼기·사진 설명 줄을 지운다. (지운 줄, 이유) 목록도 함께 돌려줌
    안전장치: 숫자가 든 줄은 지우지 않는다 (12/3 '최대 억원' 버그의 교훈)
              숫자가 든 줄이 20% 이상인 덩어리는 표로 보고 통째로 남긴다 (예: 입교주택 면적·보증금 표)
    """
    lines = text.split("\n")
    keep = [True] * len(lines)
    removed = []

    # ① 메뉴 덩어리: 짧은 줄이 4줄 이상 연달아 나오는 구간
    i = 0
    while i < len(lines):
        j = i
        while j < len(lines) and lines[j].strip() and (is_short_label(lines[j].strip()) or is_tech_junk(lines[j].strip())):
            j += 1
        if j - i >= MENU_MIN_RUN:
            run = lines[i:j]
            digit_ratio = sum(bool(re.search(r"\d", l)) for l in run) / len(run)
            if digit_ratio < 0.2:                                  # 표가 아니면
                for k in range(i, j):
                    if not re.search(r"\d", lines[k]) or is_tech_junk(lines[k].strip()):
                        keep[k] = False
                        removed.append(("메뉴", lines[k]))
            i = j
        else:
            i += 1

    # ② 기술 찌꺼기: 덩어리 밖에 홀로 있는 것도 지움
    for k, line in enumerate(lines):
        if keep[k] and is_tech_junk(line.strip()):
            keep[k] = False
            removed.append(("기술", line))

    # ③ 사진 설명: 뉴스의 앞 3줄 안에서만 찾음 (본문 중간 문장을 잘못 지우지 않도록)
    if kind == "뉴스":
        seen = 0
        for k, line in enumerate(lines):
            if not keep[k] or not line.strip():
                continue
            seen += 1
            if seen > 3:
                break
            if CAPTION.search(line.strip()):
                keep[k] = False
                removed.append(("사진설명", line))

    return "\n".join(l for k, l in enumerate(lines) if keep[k]), removed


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
    removed_all = []   # [(source_id, 이유, 지운 줄)]
    for src_id in sources:
        txt, pdf = DOCS_DIR / f"{src_id}.txt", DOCS_DIR / f"{src_id}.pdf"
        if pdf.exists():
            reader = PdfReader(pdf)
            for i, page in enumerate(reader.pages, start=1):   # PDF는 쪽 단위로 읽어서 쪽 번호를 남김 → 답변에 "지침 12쪽" 출처 표시 가능
                pages.append((src_id, i, normalize(page.extract_text() or "")))
        elif txt.exists():
            body = txt.read_text(encoding="utf-8").split("---\n", 1)[-1]   # 머리말(제목·출처) 제외한 본문
            body, removed = remove_noise(body, sources[src_id]["kind"])      # 웹 문서 잡음 제거
            removed_all += [(src_id, why, line) for why, line in removed]
            pages.append((src_id, None, normalize(body)))
        else:
            print(f"⚠ 파일 없음: {src_id}")
    return sources, pages, removed_all


def main():
    sources, pages, removed_all = load_documents()

    # 지운 줄 기록 → 정보가 잘못 지워지지 않았는지 사람이 확인
    with REMOVED_LOG.open("w", encoding="utf-8") as f:
        for src_id, why, line in removed_all:
            f.write(f"{src_id}\t{why}\t{line}\n")
    by_src = {}
    for src_id, why, _ in removed_all:
        by_src[src_id] = by_src.get(src_id, 0) + 1
    print(f"잡음 제거: {len(removed_all)}줄 ({', '.join(f'{k} {v}' for k, v in by_src.items())}) → {REMOVED_LOG}\n")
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
