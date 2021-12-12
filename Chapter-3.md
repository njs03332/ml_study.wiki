## 3장. 신경망의 기본 구성 요소
### 3.1 퍼셉트론: 가장 간단한 신경망
* 퍼셉트론 perceptron
   * 가장 간단한 신경망
   * 유닛 unit 이 하나 있는 신경망
   * 복잡한 신경망의 구성 요소
* 퍼셉트론 유닛
   * 입력 x, 출력 y, 3개의 다이얼로 구성됨
      * 3개의 다이얼: 가중치 w (weight), 절편 b (bias), 활성화 함수 f (function)
      * 가중치, 절편 : 데이터에서 학습
      * 활성화 함수: 신경망에서 데이터의 복잡한 관계를 감지하는데 사용
         * 신경망과 타깃 출력을 기반으로 설계자의 직관에 따라 결정됨
         * 수학적으로 표현한다면 -> y = f(wx + b)
         * 퍼셉트론은 선형함수의 형태를 띄는 모델과 비선형 함수의 형태를 띄는 활성화 함수의 조합
         * 아핀 변환 affine transform : 선형 함수 표현인 wx + b 를 지칭함
![perceptrons](https://user-images.githubusercontent.com/25769209/136383513-af33cc51-6f3f-4ee3-bc5e-07e990d04f2c.jpeg)

### 3.2 활성화 함수
* 널리 사용하는 비선형 함수 4가지 - 시그모이드, 하이퍼볼릭 탄젠트, 렐루, 소프트맥스

#### 3.2.1 시그모이드 sigmoid
* 신경망 분야의 초창기부터 사용한 활성화 함수
* 임의의 실숫값을 받아 0과 1 사이의 범위로 압축
* 식: f(x) = 1 / (1+ (e^-x) )
* 미분할 수 있는 부드러운 함수
* pytorch : `torch.sigmoid()`
* 특징
   * **입력 범위 대부분에서 매우 빠르게 포화되어, 아래 문제를 야기함** [링크1](https://deepai.org/machine-learning-glossary-and-terms/exploding-gradient-problem) [링크2](https://www.analyticsvidhya.com/blog/2021/06/the-challenge-of-vanishing-exploding-gradients-in-deep-neural-networks/)
      * 그레이디언트 소실 문제 vanishing gradient problem
         * 그레이디언트가 0이 되는 문제
      * 그레이디언트 폭주 문제 exploding gradient problem
         * 그레이디언트가 발산하여 부동소수 오버플로가 발생하는 문제
   * 그래서 신경망에서 시그모이드 활성화 함수는 거의 출력층에서만 사용 - **출력을 확률로 압축**하는데 사용

#### 3.2.2 하이퍼볼릭 탄젠트 hyperbolic tangent (tanh)
* 시그모이드 함수의 변종 (시그모이드 함수의 선형 변환. 책 65페이지 참고)
* 식: f(x) = tanh x = (e^x - e^-x) / (e^x + e^-x)
* 시그모이드처럼 하이버폴릭 탄젠트도 압축함수
* 시그모이드와 달리 실숫값의 범위를 (-무한, +무한)의 input을 받아 (-1, +1)로 바꿈 
* pytorch : torch.tanh()

#### 3.2.3 렐루 rectified linear unit (ReLU)
* 최근 딥러닝 혁신과 연관된, 가장 중요한 활성화 함수
* 식: f(x) = max(0, x)
* 음숫값을 0으로 자름
* pytorch : torch.nn.ReLU()
* 특징
   * 음수를 제거해 그레디언트 소실문제에 도움이 됨
   * 그러나 '죽은 렐루' 문제가 발생할 수 있음
      * 시간이 지나서 신경망의 특정 출력이 0이 되면 다시 돌아오지 않는 문제
   * '죽을 렐루' 문제를 줄이기 위해 등장한 변종: 리키 렐루 (LeakyReLU), PReLU (parametric ReLU)
      * 식: f(x) = max(x, ax) (변종 둘다 동일한 식)
      * PReLU : 누수 파라미터 a는 학습되는 파라미터
      * 리키 렐루 : 누수 파라미터 a는 사전에 설정하는 하이퍼파라미터

#### 3.2.4 소프트맥스 softmax
* 시그모이드 함수처럼 신경망 유닛의 출력을 0과 1 사이로 압축
* 모든 출력의 합으로 각 출력을 나누어 k개 클래스에 대한 이산 확률 분포를 만듦
* 식: p.67 참고
![softmax](https://user-images.githubusercontent.com/25769209/136386016-b1916012-79e1-427b-b19c-c867a1fef957.png)
* pytorch : torch.nn.Softmax()
* 특징
   * 출력의 합이 1 - 분류 작업의 출력을 해석하는데 유용 (이진 분류: 시그모이드, 다중분류: 소프트맥스)
   * 보통 확률 기반의 목적 함수인 범주형 크로스 엔트로피(3.3.2) 와 함께 사용

### 3.3 손실 함수
* 손실 함수: 정답과 예측을 입력으로 받아 실숫값 점수를 만듦. 이 점수가 높을 수록 모델의 예측 성능은 나빠짐
* 가장 널리 사용하는 손실함수 3가지 - 평균 제곱 오차 손실, 범주형 크로스 엔트로피 손실, 이진 크로스 엔트로피 손실

#### 3.3.1 평균 제곱 오차 손실 mean squared error (MSE)
* 신경망 출력과 타깃이 연속값인 회귀 문제에서 널리 사용
* 식: p.69 참고
* 예측과 타깃값의 차이를 제곱하여 평균한 값
* 회귀 문제에서 사용할 수 있는 다른 손실 함수
   * 평균 절댓값 오차 mean absolute error (MAE)
   * 평균 제곱근 오차 root mean squared error (RMSE)
   * 둘다 출력과 타깃 사이의 거리를 실숫값으로 계산
* pytorch: torch.nn.MSELoss()

#### 3.3.2 범주형 크로스 엔트로피 손실 (categorical cross-entropy 손실)
* 일반적으로 출력을 클래스 소속 확률에 대한 예측으로 이해할 수 있는 다중 분류 문제에서 사용
* 타깃: 모든 클래스에 대한 다항 분포를 나타내는 원소 n개로 이루어진 벡터
   * 하나의 클래스만 정답이면 이 벡터는 원-핫 벡터
* 출력: 원수 n개로 구성된 벡터. 다항 분포에 대한 신경망의 예측을 나타냄
* 식: p.69 참고
![cross_entropy](https://user-images.githubusercontent.com/25769209/136386446-fef08e39-fd2c-455a-b422-1a253618afdd.png)
* 타깃 벡터와 출력 벡터를 비교하여 손실 계산
* 정답 클래스의 확률은 1에 가깝고 다른 클래스의 확률은 0에 가까운 상태가 바람직함
* pytorch: torch.nn.CrossEntropyLoss()
- `CrossEntropyLoss()` 클래스를 사용하면, 소프트맥스 함수를 사용하지 않고 확률 분포를 최적화할 수 있음. 
  - 입력값이 클수록 기하급수적으로 값이 커지는 지수 함수의 특징을 보완하기 위해, 소프트맥스 함수의 분모, 분자에서 가장 큰 출력값을 빼준다.
  - 여기에 로그를 취해 로그 확률을 계산한다: `nn.LogSoftmax()`
  - 로그 확률을 이용해 크로스 엔트로피 손실을 계산한다: `nn.NLLLoss()`
  - `nn.CrossEntropyLoss()`는 이 두 클래스를 감싸서 편리하게 사용할 수 있도록 해줌
-> `nn.CrossEntropyLoss() = nn.LogSoftmax() + nn.NLLLoss()`

\+ 신경망 출력과 손실함수 간의 미묘한 관계를 결정하는 정보 4가지 (코드 작성시 유의할 점?)
   \- 1. 수의 범위 제한
   \- 2. 소프트맥스 함수에 사용한 지수함수의 입력이 음수이면 기하급수적으로 작은 숫자가 됨. 양수이면 기하급수적으로 큰 숫자가 됨
   \- 3. 신경망의 출력은 소프트맥스 함수를 적용하기 직전의 벡터로 가정
   \- 4. 로그함수는 지수함수의 역함수이고 log(exp(x)) 는 x와 동일 (로그함수 밑이 파이토치 로그처럼 자연상수 e일때 해당)
-> 이 4가지 정보를 기반으로 소프트맥스의 지수함수와 크로스 엔트로피의 로그함수를 간소화해서 너무 작거나 큰 값을 피함

#### 3.3.3 이진 크로스 엔트로피 손실
* 클래스 두 개를 구별하는 이진분류 문제에서 유용. 범주형 크로스 엔트로피 함수는 다중 클래스 분류 문제에서 유용
* pytorch: torch.nn.BCELoss()

### 3.4 지도 학습 훈련 알아보기
* **결정 경계 (decision boundary) (= 초평면 hyperplane)**
   * 2차원 데이터 포인트를 클래스 두 개중 하나로 분류하고자 한다면, 직선 하나를 학습하겠다는 의미.
   * 여기서 이 직선을, 한 클래스 포인트를 다른 클래스와 구별하는 결정경계 또는 초평면 이라고 함

#### 3.4.1 예제 데이터 만들기
* get_toy_data() 함수 내용 확인
#### 3.4.2 모델 선택
* 퍼셉트론 사용. 퍼셉트론의 활성화 함수는 시그모이드
* 퍼셉트론의 출력은 데이터 포인트가 클래스 1일 확률
#### 3.4.3 확률을 클래스로 변환하기
* 이진 분류 문제 이므로 결정경계를 적용해 출력 확률을 두 개의 클래스로 바꾸어야 함. 1 또는 0
* 일반적으로 결정경계는 0.5. 하지만 실전에서 만족스러운 분류 정밀도 precision을 얻으려면 검증데이터 셋으로 이 하이퍼파라미터를 튜닝해야함
#### 3.4.4 손실 함수 선택
* 모델의 출력이 확률이라면 가장 적절한 손실함수는 크로스 엔트로피 기반의 손실 함수
* 이진 출력을 만들므로 이진 크로스 엔트로피 손실 함수 사용
#### 3.4.5 옵티마이저 선택
* 옵티마이저: 손실함수가 예측과 타깃사이에서 측정한 오차 신호를 가지고 모델의 가중치를 업데이트
* 학습률 learning ratio: 오차 신호가 가중치 업데이트에 얼마나 영향을 미치는지 조절하는 하이퍼 파라미터
   * 다양한 학습률을 시도하여 결과를 비교해야 함
   * 큰 학습률은 가중치를 크게 바꾸고 수렴에 영향을 미칠 수 있음
   * 작은 학습률은 훈련 진행 속도가 심하게 느려질 수 있음
* 현재 선호하는 옵티마이저
   * Adagrad
   * Adam - 예시에서 선택
   * 둘 다 적응형 옵티마이저로, 시간에 따라 업데이트 정보를 사용 
   * 항상 여러 옵티마이저를 시도해봐야 하고, 학습률은 기본값을 가장 먼저 사용하는 것을 권장
#### 3.4.6 모두 합치기: 그레이디언트 기반의 지도 학습
* 각 파라미터의 그레이디언트는 이 파라미터에 대한 손실값의 순간 변화율(=기울기)을 의미함. 각 파라미터가 손실함수에 얼마나 많이 기여하는지 알 수 있다는 의미
* 에포크 : 완전한 훈련 반복 한 번을 의미
* 에포크 당 배치 개수가 데이터 셋의 배치 개수와 같다면, 에포크가 데이터셋에 대한 완전한 반복 한 번이 됨
* 지정된 에포크 횟수나 다른 종료조건을 만족할 때까지 훈련하게 됨 (훈련 중지시점: 3.5.3)

### 3.5 부가적인 훈련 개념
* 그레이디언트 기반 지도 학습 아이디어
   * 1 . 모델 정의 - 2. 출력 계산 - 3. 손실함수로 그레이디언트 계산 -> 4. 최적화 알고리즘을 사용하여 그레이디언트로 모델 파라미터 업데이트
   * 다시 2번 부터 반복
* 훈련과정에 중요한 부가개념 5개

#### 3.5.1 모델 성능 올바르게 측정하기: 평가지표 evaluation metric
* 가장 널리 사용하는 평가지표: 정확도 accuracy
   * 훈련하는 동안 만나지 못한 데이터에 대해 올바르게 예측한 비율
#### 3.5.2 모델 성능 올바르게 측정하기: 데이터 분할
* 진짜 데이터 분포에 잘 일반화 시키는 최종 목표를 위해, 데이터를 분할하여 사용
* 1. 데이터셋 3개로 나누기 - train / validation / test
   * 클래스 비율이 같도록 유지
   * 일반적인 분할 비율: 훈련 70%, 검증 15%, 테스트 15%
* 2. k-겹 교차 검증 사용 k-fold cross validation
   * 데이터셋을 같은 크기의 폴드 k개로 나누고, 1개를 평가에 사용하고, k-1개를 훈련에 사용
   * 평가에 사용할 폴드를 바꿔가며 반복
   * 최종 정확도는 평균과 표준편차 계산
   * 작은 데이터셋에는 k-fold CV를 적용하는 것이 (computational cost가 큼에도 불구하고) 특히 필요하고 유용함. 작은 데이터셋의 경우 train/validation/test 분할을 잘못하면 과도하게 낙관적이거나, 비관적인 결과를 얻을 수 있기 때문.
#### 3.5.3 훈련 중지 시점 파악하기
* 조기 종료 early stopping : 에포크마다 성능을 기록하고, 성능이 더 좋아지지 않으면 훈련 종료
   * 인내 patience : 훈련 종료 전에 기다리는 에포크 횟수
* 수렴: 모델이 어떤 데이터셋에서 개선되지 않는 지점
   * 실전에서는 시간이 오래걸리고, 과대적합을 만들 수 있어서 완전히 수렴되도록 기다리는 일은 드뭄
#### 3.5.4 최적의 하이퍼파라미터 찾기
* 하이퍼파라미터: 모델의 파라미터 개수와 값에 영향을 미치는 모든 모델 설정
* ex) 손실함수, 옵티마이저, 옵티마이저 학습률, 층크기, 조기 종료 전 인내할 에포크 수 등
#### 3.5.5 규제 regularization
* 규제: 훈련 데이터에 특화된 가중치에 어떤 규제값을 적용하여 오버피팅을 예방
* L2 규제: 이상치가 포함된 값을 좀 더 부드럽게 만듦
* L1 규제: 대부분의 모델 파라미터를 0에 가깝게 만들어서 중요한 가중치만 취하는 방식
![regularizatoin](https://user-images.githubusercontent.com/25769209/136390169-731da4b6-3165-4b22-9b95-7988c770006d.png)
위 그림에서 빨간 점에 해당하는 data point들에 대한 모델을 만드는 데에 있어 과적합된 파란 선보다는 초록 선이 더 나은 설명이기 때문

### 3.6 예제: 레스토랑 리뷰 감성 분류하기
* 퍼셉트론과 지도학습 훈련 방법을 사용해 옐프 레스토랑 리뷰의 긍정/부정을 분류하는 작업

#### 3.6.1 옐프 리뷰 데이터셋
* 작은 데이터셋을 훈련, 검증, 테스트 세트로 분할
   * 모델 파라미터를 추정하는데 훈련세트 사용
   * 모델의 구조를 결정하는 하이퍼 파라미터를 선택하는데 검증세트 사용
   * 마지막 평가와 보고에 테스트세트 사용
* 코드 참고: https://github.com/rickiepark/nlp-with-pytorch/blob/main/chapter_3/3_5_yelp_dataset_preprocessing_LITE.ipynb

---

* 참고할만한 사이트: PyTorch로 시작하는 딥 러닝 입문 https://wikidocs.net/book/2788

#### 3.6.3 Vocabulary, Vectorizer, DataLoader 클래스
91쪽.
- 원 핫 벡터의 제약: 희소한 배열, 단어 순서를 무시한다
- 다음 장에서 이러한 제약을 줄이는 다른 방법 소개 -> CNN

#### 3.6.4 퍼셉트론 분류기
- pyTorch `nn.Module`에 대하여
  - `forward` 함수만 정의하고 나면, (변화도를 계산하는) `backward` 함수는 autograd 를 사용하여 자동으로 정의됨
  - 모델의 학습 가능한 매개변수들은 `.parameters()` 에 의해 반환됨
  - `forward()` 함수는 객체를 데이터와 함께 호출하면 자동으로 실행됨 
    - 예) model이란 이름의 객체를 생성 후, `model(입력 데이터)`와 같은 형식으로 객체를 호출하면 자동으로 forward 연산이 수행됨
  - `state_dict()` : In PyTorch, the learnable parameters (i.e. weights and biases) of a torch.nn.Module model are contained in the model’s parameters (accessed with model.parameters()). A state_dict is simply a Python dictionary object that maps each layer to its parameter tensor.

참고자료: https://wikidocs.net/60036, https://tutorials.pytorch.kr/beginner/blitz/neural_networks_tutorial.html, https://pytorch.org/tutorials/recipes/recipes/what_is_state_dict.html

#### 3.6.5 모델 훈련
- 모델 저장: `torch.save`
  - https://jdjin3000.tistory.com/17
- `args`의 `early_stopping_criteria` = patience에 해당
  - patience: 개선이 안된다고 바로 종료시키지 않고, 개선을 위해 몇번의 에포크를 기다릴지 설정하는 값
  - 예) 5번 이상 연속으로 손실이 나빠지면 훈련을 조기종료함
  - `update_train_state` 함수에서 `if loss_t >= train_state['early_stopping_best_val']:`
    - 연속 5번 이상 손실이 특정값(`train_state['early_stopping_best_val']`)보다 크면 stop early
- `loss_t = loss.item()`
  - `t.item()` for a tensor t simply converts it to python's default float32
  - we use `t.item()` to maintain running loss instead of t because PyTorch tensors store history of its values which might overload your GPU very soon
  - https://stackoverflow.com/questions/61092523/what-is-running-loss-in-pytorch-and-how-is-it-calculated
- Learning rate scheduler
  - 학습이 진행되면서 학습률을 그 상황에 맞게 가변적으로 적당하게 변경될 수 있다면 더 낮은 손실값을 얻을 수 있습니다. 이를 위해 학습률을 스케쥴이 필요합니다.
  - 예) `ReduceLROnPlateau`: 원하는 에폭마다, 이전 학습률 대비 변경폭에 따라 학습률을 감소시켜주는 방식
  - http://www.gisdeveloper.co.kr/?p=8443
