# 부록 A. pororo를 사용한 한글 자연어 처리
Pororo: 2021년 초 카카오브레인에서 다양한 한글 자연어 처리 작업을 위한 python 라이브러리 출시(https://github.com/kakaobrain/pororo)
문서: https://kakaobrain.github.io/pororo/index.html

### A.1 광학 문자 인식
- 이미지에서 문자를 읽는 광학 문자 인식 작업
- ocr = Pororo(task='ocr')
- 영어와 한국어 지원
- 파일이나 URL 전달 가능
- 모델은 (카카오) 내부 데이터와 AI hub의 한국어 글자체 이미지 AI 데이터를 사용하여 훈련됨

### A.2 이미지 캡셔닝
- 이미지를 설명하는 텍스트를 만드는 작업
- ocr = Pororo(task='caption', lang='ko')
- 한국어, 영어, 중국어, 일본어 지원
- 트랜스포머 기반의 영어 모델만 사용 그 외 언어는 기계 번역 모델을 사용하여 번역

### A.3 기계 번역
- 페이스북에서 개발한 fairseq의 트랜스포머 모델 사용
- ocr = Pororo(task='translation', lang='multi')
- 한국어, 영어, 중국어, 일본어 지원
- (카카오) 내부 데이터를 사용하여 훈련
- transformer.large.multi.mtpg: 인코더와 디코더 각각 6개 층
- transformer.large.multi.fast.mtpg: 인코더 12개와 디코더 1개 층, 성능을 약간 희생하면서 2배 정도 빠른 속도

### A.4 텍스트 요약
- 비교적 긴 텍스트를 짧은 문장 몇 개로 압축
- ocr = Pororo(task='summary', lang='ko', model='abstractive')
- 한국어, 영어, 중국어, 일본어 지원
- abstractive 모델: 텍스트 내용을 완전한 문장 하나로 요약, SKT에서 개발한 KoBART 이용, 데이콘 문서 추출요약 경진대회와 AI 허브 데이터를 이용한 학습
- bullet 모델: 텍스트를 짧은 문장 몇 개로 요약
- extractive 모델: 텍스트에서 가장 중요한 3개 문장을 추출, 페이스북에서 개발한 RoBERT를 훈련시켜서 사용

### A.5 감성 분석
- 텍스트를 긍정 또는 부정으로 분류하는 작업
- ocr = Pororo(task='sentiment',  lang='ko', model='brainbert.base.ko.shopping')
- 한국어, 일본어 지원
- 비유적인 표현은 쉽게 감지하기 어려움 ex 달팽이 같은 놀라운 배송 속도
- brainbert.base.ko.shopping: 네이버 쇼핑 리뷰 데이터를 사용하여 훈련, 영화 리뷰 관련 감정은 잘 못잡아냄
- brainbert.base.ko.nsmc: 네이버 영화 리뷰 데이터를 사용하여 훈련, 택배 관련 감정은 잘 못잡아냄

### A.6 자연어 추론
- 두 문장 사이의 관계가 함의(entailment), 모순(contradiction), 중립(neutral)인지 추론
- ocr = Pororo(task='nli', lang='ko')
- 한국어, 영어, 중국어, 일본어 지원
- RoBERTa 구조를 사용하여 훈련한 모델
- 함의와 모순은 잘 감지, 그러나 인과 관계를 감지하기는 어려움 ex) '비가 온다', '옷이 비에 젖다' -> 중립

### A.7 제로샷 토픽 분류
- 텍스트 훈련에서 사용하지 않은 처음 본 클래스 레이블에 할당
- ocr = Pororo(task='zero-topic', lang='ko')
- 한국어, 영어, 중국어, 일본어 지원
- '{주어진 문장}'과 '이 문장은 {클래스}에 관한 것이다' 두 문장에 대한 자연어 추론을 수행하고, 중립을 제외한 모순과 함의 결과를 소프트맥스에 통과시켜 확률로 변환 -> 함의에 대한 확률값 -> 높으면 두 문장의 의미적 포함관계로 생각될 수 있어서 클래스 분류
- 한글 이외의 언어에서 결과 잘못 변환하는 버그
