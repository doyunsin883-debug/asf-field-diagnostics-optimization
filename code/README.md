# 핵심 코드 스냅샷

이 폴더는 제출 프로젝트에서 실제 사용한 구현의 **선별본**입니다. 데이터·모든 중간파일·원본 프로젝트의 나머지 모듈을 함께 넣지 않았으므로 `python code/qaad_experiment.py`처럼 이 저장소만으로 바로 실행할 수 있는 완전 패키지가 아닙니다. 코드를 읽어 방법과 수치의 출처를 확인하기 위한 공개입니다.

| 파일 | 역할 | 의존성·주의 |
|---|---|---|
| `original_v9_optimization.py` | 작은 통합 MILP·경로 후보와 2024 연간 운영의 원래 구현 | 원본 프로젝트의 정제자료·도로행렬 필요. 소규모 기관 제한은 **배치 단위**였음 |
| `qaad_experiment.py` | 원본 연간 운영함수를 불러 QAAD 혼잡비용과 실험별 결과를 생성 | 원본 프로젝트와 이전 시점 재분석 코드·입력자료 필요 |
| `evaluate_qaad.py` | 대표값 선택·정책 비교·그림·검증표 생성 | QAAD 실험 결과 CSV 필요 |
| `exact_event_benchmark.py` | **이벤트 수를 반영한** 소규모 MILP 대 빔탐색 재검증 | 원본 코드와 OSRM 10업무 행렬 필요 |

원본 배치 용량 MILP와 이벤트 가중 용량 재검증을 서로 다른 실험으로 유지했습니다. 코드 스냅샷에 포함된 데이터 경로, 출력 파일명, 이전 버전명은 실제 작업 아카이브의 의존성을 설명할 뿐 공개 저장소의 실행 경로를 보증하지 않습니다.

공개된 표는 [`../results/`](../results/)에 있고, 해석 범위는 [`../docs/METHODS_AND_DATA.md`](../docs/METHODS_AND_DATA.md)와 [`../docs/RESULTS_AND_LIMITATIONS.md`](../docs/RESULTS_AND_LIMITATIONS.md)를 참고해 주세요.

