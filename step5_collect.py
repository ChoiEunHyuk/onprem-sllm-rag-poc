"""
5단계-1: RAG에 넣을 공개 문서 수집 스크립트
sources.json에 적힌 URL을 내려받아 docs 폴더에 저장한다.
  - 웹 페이지 → 본문 글자만 뽑아 .txt로 저장
  - PDF·HWP 파일 → 원본 그대로 저장 (글자 추출은 다음 단계에서)
실행: .venv/Scripts/python.exe step5_collect.py           (전체 수집)
      .venv/Scripts/python.exe step5_collect.py --retry   (실패·확인 필요 문서만 다시)
"""
import csv
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup   # HTML에서 본문 글자만 골라내는 라이브러리

SOURCES_FILE = "sources.json"   # 수집할 문서 목록 (제목, URL, 어떤 평가 문항의 근거인지)
DOCS_DIR = Path("docs")         # 저장 폴더
RAW_DIR = DOCS_DIR / "raw"      # 원본 HTML 보관 폴더 (RAG에는 안 들어감)
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PoC-collector"}  # 일부 사이트는 브라우저처럼 보여야 응답
MIN_CHARS = 300                 # 본문이 이보다 짧으면 추출 실패로 보고 경고


def detect_ext(content):
    """파일 앞부분(매직 넘버)을 보고 실제 파일 형식을 판별한다. URL 끝이 .pdf가 아니어도 PDF일 수 있기 때문"""
    if content[:4] == b"%PDF":
        return ".pdf"
    if content[:4] == b"\xd0\xcf\x11\xe0":     # 옛 MS Office·한글(HWP) 공통 형식
        return ".hwp"
    if content[:2] == b"PK":                    # zip 기반: HWPX, DOCX 등
        return ".hwpx"
    return ".html"


# 본문 영역에 흔히 붙는 이름. [수정 12/3] 'cont'가 'container'(페이지 전체 틀)까지 잡아서 제외 → cont(?!ainer)
BODY_PATTERN = re.compile(r"(article|content|view|body|cont(?!ainer)|txt)", re.I)


# 줄을 바꿔야 하는 '문단' 태그. span·b·strong 같은 글자 꾸밈 태그는 여기 없으므로 줄을 바꾸지 않는다
BLOCK_TAGS = ["p", "div", "br", "li", "tr", "td", "th", "table", "ul", "ol", "dd", "dt",
              "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"]


def clean_lines(tag):
    """태그 안의 글자를 문단 단위 줄로 뽑고, 빈 줄을 지운다

    [수정 12/3] 예전에는 get_text("\n")으로 '모든 태그'마다 줄을 바꾼 뒤 한 글자 줄을 지웠다.
    → <span>세대당 최대 </span><span>3</span><span>억원</span> 처럼 숫자가 따로 담긴 페이지에서
      '3'이 한 글자 줄이 되어 삭제됨 ("최대 억원"). 농식품부 Q&A에서 숫자 283개 중 46개 손실.
    → 이제는 문단 태그 앞뒤에만 줄바꿈을 넣고, 나머지는 이어 붙인다. 한 글자 줄도 지우지 않는다.
    """
    for t in tag.find_all(BLOCK_TAGS):
        t.insert_before("\n")                      # 문단 시작 전에 줄바꿈
        t.insert_after("\n")                       # 문단 끝난 뒤에 줄바꿈
    text = tag.get_text("")                        # 구분자 없이 이어 붙임 → '최대 ' + '3' + '억원' = '최대 3억원'
    lines = [re.sub(r"[ \t\u00a0]+", " ", line).strip() for line in text.splitlines()]   # 연속 공백·&nbsp; 정리
    return "\n".join(line for line in lines if line)                                     # 빈 줄만 삭제


def html_to_text(raw_bytes):
    """HTML에서 메뉴·광고·스크립트를 지우고 본문 글자만 남긴다"""
    # 바이트를 그대로 넘기면 BeautifulSoup이 페이지의 인코딩(UTF-8, EUC-KR 등)을 알아서 판별함
    soup = BeautifulSoup(raw_bytes, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript", "iframe"]):
        tag.decompose()                         # 본문이 아닌 태그 삭제

    # [수정 12/3] 뉴스 사이트는 기사 본문에 itemprop="articleBody"(검색엔진용 표준 표시)를 붙인다 → 있으면 그것만 쓴다
    #   (없으면 '글자가 가장 많은 영역'을 고르는데, 이때 옆 칸 다른 기사·사건사고 목록까지 딸려 왔음)
    article_body = soup.find(attrs={"itemprop": "articleBody"})
    if article_body and len(article_body.get_text(strip=True)) >= 100:
        return clean_lines(article_body)

    # [수정] 예전 방식은 '처음 찾은' 본문 후보를 썼다 → 관공서 사이트의 빈 영역(id="contentHeader" 등)을 집어서 0글자가 됨
    #        이제는 후보를 전부 모은 뒤 '글자가 가장 많은' 영역을 본문으로 고른다
    candidates = (soup.find_all("article")
                  + soup.find_all(id=BODY_PATTERN)
                  + soup.find_all(class_=BODY_PATTERN))
    best = max(candidates, key=lambda t: len(t.get_text(strip=True)), default=None)
    text = clean_lines(best) if best else ""

    # 그래도 짧으면 페이지 전체(body)에서 뽑는다 (메뉴가 조금 섞여도 본문이 없는 것보다 낫다)
    if len(text) < MIN_CHARS and soup.body:
        text = clean_lines(soup.body)
    return text


def body_length(txt_path):
    """이미 저장된 .txt에서 머리말(---) 아래 본문 길이를 센다. 손으로 붙여 넣은 파일을 덮어쓰지 않기 위해 사용"""
    if not txt_path.exists():
        return 0
    content = txt_path.read_text(encoding="utf-8", errors="ignore")
    return len(content.split("---\n", 1)[-1])


def main():
    # --retry: 이미 OK인 문서는 건너뛰고 실패·확인 필요 문서만 다시 받기
    retry = "--retry" in sys.argv
    sources = json.loads(Path(SOURCES_FILE).read_text(encoding="utf-8"))
    DOCS_DIR.mkdir(exist_ok=True)
    RAW_DIR.mkdir(exist_ok=True)
    report = []   # 수집 결과 요약 (manifest.csv로 저장)

    for s in sources:
        txt_path = DOCS_DIR / f"{s['id']}.txt"
        pdf_path = DOCS_DIR / f"{s['id']}.pdf"
        # 다시 받기 모드: 충분한 본문이 이미 있으면(자동 수집 성공 또는 손으로 붙여 넣음) 건너뜀
        if retry and (body_length(txt_path) >= MIN_CHARS or pdf_path.exists()):
            path = txt_path if txt_path.exists() else pdf_path
            size = body_length(txt_path) if txt_path.exists() else pdf_path.stat().st_size
            print(f"[{'건너뜀(이미 OK)':<16}] {s['id']:<26} {size:>8,} | {s['title'][:30]}")
            report.append({"id": s["id"], "파일": str(path), "크기": size, "상태": "OK",
                           "유형": s["kind"], "근거문항": ",".join(map(str, s["covers"])), "URL": s["url"]})
            continue

        try:
            res = requests.get(s["url"], headers=HEADERS, timeout=30)
            res.raise_for_status()
            ext = detect_ext(res.content)

            if ext == ".html":
                (RAW_DIR / f"{s['id']}.html").write_bytes(res.content)   # 원본 HTML도 보관 (본문 추출이 안 될 때 원인 확인용)
                text = html_to_text(res.content)
                # 맨 위에 출처 정보를 붙여 저장 → 나중에 챗봇이 답변할 때 출처를 보여 줄 수 있음
                header = f"제목: {s['title']}\n출처: {s['url']}\n유형: {s['kind']}\n수집일: {date.today()}\n---\n"
                path = DOCS_DIR / f"{s['id']}.txt"
                path.write_text(header + text, encoding="utf-8")
                size, status = len(text), ("확인 필요(본문 짧음)" if len(text) < MIN_CHARS else "OK")
            else:
                path = DOCS_DIR / f"{s['id']}{ext}"
                path.write_bytes(res.content)   # PDF·HWP는 원본 그대로
                size = len(res.content)
                status = "OK" if ext == ".pdf" else "HWP: 한글에서 열어 PDF로 저장 필요"
        except requests.exceptions.RequestException as e:
            path, size, status = "-", 0, f"실패: {type(e).__name__}"

        print(f"[{status:<16}] {s['id']:<26} {size:>8,} | {s['title'][:30]}")
        report.append({"id": s["id"], "파일": str(path), "크기": size, "상태": status,
                       "유형": s["kind"], "근거문항": ",".join(map(str, s["covers"])), "URL": s["url"]})
        time.sleep(1)   # 사이트에 부담 주지 않도록 1초 간격

    with (DOCS_DIR / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=report[0].keys())
        w.writeheader()
        w.writerows(report)

    ok = sum(1 for r in report if r["상태"] == "OK")
    print(f"\n완료: {ok}/{len(report)}개 OK → docs\\manifest.csv 확인")


if __name__ == "__main__":
    main()
