# onprem-sllm-rag-poc

망분리(외부 API 사용 불가) 환경을 가정해 **로컬 PC에 소형 LLM을 올리고, 공개 정책 문서를 근거로 답하는 RAG 챗봇**을 만드는 PoC입니다.
첫 적용 사례는 **영천시 귀농귀촌 정책 Q&A**입니다.

> 예) "20대, 예산 15억, 사과 농사를 짓고 싶다 → 어느 지역에 자리 잡을 수 있고, 받을 수 있는 지원은?"

## 현재 결과 (평가 질문 28문항, 사람 채점)

| 실험 | 조건 | 정답 | 부분 | 오답 | 환각 | 평균 응답 |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-04 | 모델만 (RAG 없음) | 4 (14%) | 8 | 2 | **14** | 21.0초 |
| EXP-05 | 시스템 프롬프트만 | 4 (14%) | 5 | 12 | 7 | 3.4초 |
| EXP-07 | RAG (조각 5개) | 21 (75%) | 5 | 2 | 0 | 4.7초 |
| **EXP-10** | **RAG + 문서 정제 (현재 기준)** | **23 (82%)** | 4 | 1 | **0** | 4.9초 |
| EXP-11 | EXP-10 + 질문 분해 | 21 (75%) | 5 | 2 | 0 | 4.8초 + 검색 9.7초 |
| EXP-12 | EXP-10 + 웹 문서 잡음 제거 | 23 (82%) | 4 | 0 | 1 | 4.5초 + 검색 2.1초 |

- 검색 정확도(EXP-09): Hit@5 25/28 (89%), Hit@1 17/28 (61%)
- VRAM: 6.6GB / 8GB (qwen3:8b 5.9GB + bge-m3 0.69GB, 둘 다 100% GPU)
- 채점 기준: 정답 / 부분(일부 누락) / 오답 / 환각(없는 지명·금액·기관을 지어냄)

### 지금까지 배운 것
- **RAG가 핵심**: 시스템 프롬프트는 환각을 줄일 뿐 정답을 늘리지 못함. RAG로 정답 14% → 75%, 환각 50% → 0%
- **답을 길게 시키면 정확도가 떨어짐**: '자세히' 프롬프트(EXP-08)는 정답 21 → 19, 환각 0 → 2
- **환각의 원인이 문서일 수 있음**: 수집 코드가 한 글자 숫자를 지워 '최대 3억원'이 '최대 억원'이 됐고, 모델이 '1억'으로 채워 넣음 → 수집 코드 수정으로 정답 75% → 82%
- **질문 분해는 효과 없음**(EXP-11): 정답 23 → 21, 검색 시간 +9.7초. #25의 정답 조각은 기사 첫머리의 다른 지역 사진 설명 때문에 검색되지 않는 것이라 질문을 나눠도 해결되지 않음 → 기본값 꺼짐 유지
- **자동 키워드 점수는 참고만**: 긴 답은 키워드를 많이 담을 뿐, 사람 채점과 반대 방향으로 움직이기도 함

## 구조

```
[준비: 한 번]  공개 문서 수집 → 500자 조각으로 나누기 → 조각마다 임베딩(의미 좌표) → index/ 저장
                step5_collect.py   step5_chunk.py          step5_index.py

[질문마다]     질문 임베딩 → 가까운 조각 검색(R) → 조각 + 질문으로 프롬프트 조립(A) → qwen3:8b 답변 생성(G)
                                  rag.py                                                 app.py / step3_eval.py
```

| 구성 | 사용 |
| --- | --- |
| 모델 서버 | [Ollama](https://ollama.com) (`localhost:11434`) |
| 생성 모델 | `qwen3:8b` (Q4_K_M, 5.6GB, thinking 끔) |
| 임베딩 모델 | `bge-m3` (1024차원, 한국어 지원) |
| 벡터 저장 | numpy 파일 (조각 593개라 DB 없이 충분. 확장 시 pgvector 예정) |
| 화면 | Streamlit (`localhost:8501`) |

## 실행 환경 (측정 기준)

- Windows 11, RTX 3070 Laptop 8GB (드라이버 621.40), RAM 32GB
- Python 3.x + 가상환경 `.venv`
- Ollama 실행 중, 모델 두 개 내려받기 완료

```powershell
ollama pull qwen3:8b
ollama pull bge-m3
```

## 실행 방법

```powershell
# 0) 가상환경과 패키지 (처음 한 번)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install requests numpy beautifulsoup4 pypdf streamlit

# 1) 문서 준비 (처음 한 번, 문서가 바뀌면 다시)
.\.venv\Scripts\python.exe step5_collect.py          # sources.json의 공개 문서 19개 수집 → docs/
.\.venv\Scripts\python.exe step5_chunk.py            # 500자 조각 → chunks.jsonl
.\.venv\Scripts\python.exe step5_index.py            # bge-m3 임베딩 → index/

# 2) 챗봇 화면
.\.venv\Scripts\python.exe -m streamlit run app.py   # http://localhost:8501

# 3) 평가
.\.venv\Scripts\python.exe step5_retrieval_eval.py                       # 검색 정확도 Hit@1/3/5
.\.venv\Scripts\python.exe step3_eval.py                                 # 모델만 (기준 점수)
.\.venv\Scripts\python.exe step3_eval.py --exp rag --rag                 # RAG
.\.venv\Scripts\python.exe step3_eval.py --exp rag_decomp --rag --decomp # RAG + 질문 분해
```

평가 결과는 `results/*.csv`에 저장되며, 마지막 열(채점)은 사람이 채웁니다.

## 파일

| 파일 | 단계 | 하는 일 |
| --- | --- | --- |
| `step2_call.py` | 2 | Ollama API 호출, 응답 시간·속도 측정 |
| `questions.json` | 3 | 평가 질문 28개 (기대 정답, 키워드, 금지어) |
| `step3_eval.py` | 3·6 | 28문항 자동 실행 → CSV. `--sys`, `--rag`, `--k`, `--decomp` |
| `app.py` | 4 | Streamlit 챗봇. RAG 켜기/끄기, 조각 수, 질문 분해, 근거 문서·측정값 표시 |
| `rag.py` | 5 | 검색(R) + 프롬프트 조립(A) 공통 모듈. 평가와 챗봇이 같은 코드 사용 |
| `sources.json` | 5 | RAG에 넣는 공개 문서 목록 |
| `step5_collect.py` | 5 | 문서 수집 (웹 본문 추출, PDF 저장) |
| `step5_chunk.py` | 5 | PDF 글자 추출 + 500자/겹침 100자 조각 |
| `step5_index.py` | 5 | bge-m3 임베딩 색인 |
| `step5_retrieval_eval.py` | 5 | 검색 정확도 측정 |

`docs/`, `index/`, `chunks.jsonl`, `results/`는 스크립트로 다시 만들 수 있어 저장소에 넣지 않습니다. 뉴스 기사 원문은 저작권 때문에 올리지 않습니다.

## 남은 과제

- [x] 복합 질문 대응: 질문 분해(`--decomp`) 측정 → 효과 없음, 기본 꺼짐 (EXP-11)
- [x] 웹 문서 잡음(메뉴·공유 버튼·사진 설명) 제거 → 점수 변화 없음, 정리 차원에서 유지 (EXP-12)
- [ ] #25(사과 적지): 잡음을 지워도 검색 안 됨 → 키워드 검색(BM25) 혼합 검토
- [ ] 검색 1회 2.1초: 임베딩 호출이 느린 원인 확인 (정상이면 0.1초대)
- [ ] 시험용 질문(미공개) 세트로 일반화 성능 측정
- [ ] 문서 밖 질문에 "모른다"고 답하는지 측정
- [ ] 뉴스 문서를 영천시 원문(보도자료·공고)으로 교체
- [ ] 공간 질의 연계: 예산·작물 조건 → 지역 추천 (PostGIS/pgvector)
- [ ] 서빙 확장: vLLM, 쿠버네티스 배포, 동시 처리량·비용 측정
- [ ] 망분리 반입 절차: 모델 파일·pip 패키지 오프라인 설치

## 데이터와 보안

- 공개된 정책 문서와 기사만 사용합니다. 회사 내부 코드, 고객 데이터, 개인정보는 넣지 않습니다.
- 모든 추론은 로컬에서 실행되며 외부 API를 호출하지 않습니다. (문서 수집 단계만 인터넷 사용)
