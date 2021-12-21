## 4장. 자연어 처리를 위한 피드 포워드 신경망
- Perceptron은 XOR과 같은 복잡한 패턴 (비선형적)을 학습할 수 없음
- 피드 포워드 신경망 (feed-forward network): 데이터가 한 방향으로 흐르는 신경망
  - 다층 퍼셉트론 (MLP): 많은 퍼셉트론이 있는 층을 여러 개 쌓아올린 구조
  - 합성곱 신경망 (CNN): 디지털 신호 처리에 사용하는 window filter에 영향을 받아 만든 신경망
    - 입력에 있는 국부 패턴을 학습할 수 있음
    - 컴퓨터 비전, 자연어처리 (단어/문장 같은 순차 데이터에서 부분 구조를 감지) 에 적합
- 순환 신경망 (RNN): 이전 계산 결과가 현재 계산에 정보를 제공하는 피드백(순환)이 있음

### 4.1 다층 퍼셉트론
- 가장 간단한 형태의 MLP
입력 벡터 -> 선형 층 -> 은닉 벡터 -> 선형 층 -> 출력벡터
- MLP에는 많은 퍼셉트론이 모여있으므로, 층의 출력은 출력값 하나가 아닌 벡터가 됨
- 두 Linear 층 사이에는 필수적으로 비선형 함수를 포함해야 함
- 출력 벡터의 크기: 이진 분류에서는 1, 다중 분류에서는 클래스 개수와 같음
- MLP의 성능은, 모델이 선형으로 구분하기 같은 중간 표현을 학습할 수 있는 데서 비롯됨

#### 4.1.1. 간단한 예: XOR
- perceptron vs. MLP: MLP는 XOR 문제에서 결정 경계를 훨씬 정확하게 학습함
  - MLP의 경우, 마지막 층을 통과할 때 직선 하나로 데이터셋을 나눌 수 있도록 신경망이 데이터 공간을 비트는 방법을 배움
  - perceptron의 경우 추가 층이 없으므로 선형으로 구분되도록 데이터를 변형하지 못함

#### 4.2.6 MLP 규제: 가중치 규제와 구조적 규제 (드롭아웃)
- 규제 (regularization): 과대적합 문제를 해결하는 방법
- 가중치 규제 - L1, L2 
- 드롭아웃 (dropout): 훈련 시에 인접한 두 층에 속하는 유닛 사이의 연결을 랜덤하게 끊음
  - 심층 신경망은 유닛 사이에서 상호 적응 (coadaptation)을 만들기도 함
  - 상호 적응이란, 다른 유닛 간의 연결을 희생하는 대가로 두 유닛 사이의 연결이 지나치게 강해지는 것
  - 이러한 과대적합을 방지하기 위해, 유닛 간 의존이 불가능하도록 함으로써 모델이 안정됨
  - 드롭 확률 하이퍼파라미터 필요 (보통 0.5)  
  - 드롭아웃은 심층 신경망 모델에서 매우 중요함
  - 드롭아웃은 훈련 시에만 적용하고, 평가할 때는 적용하지 않아야 함

### 4.3 합성곱 신경망
- CNN은 공간상의 부분 구조를 감지하는 데 적합
  - MLP를 사용하는 경우, 파라미터 개수가 너무 많아짐
  - CNN은 파라미터 공유를 활용해 훨씬 적은 파라미터로 같은 정보를 효율적으로 감지
  - 소수의 가중치를 사용해 입력 데이터 텐서를 스캔하면서 부분 구조의 유무를 표현하는 출력 텐서를 만든다

#### 4.3.1 CNN 하이퍼파라미터
- 커널 (kernel) = window filter
  - 작은 정방형 행렬이 입력 행렬의 여러 위치에 체계적으로 적용됨
- 합성곱 연산을 수행할 때마다 커널과 입력 행렬의 각 원소를 곱한 후 모두 더함
- CNN은 하이퍼파라미터를 지정해 동작을 제어하고 경사하강법으로 최적의 하이퍼파라미터를 찾음
- 합성곱 연산의 차원
  - PyTorch에서는 Conv1d, Conv2d, Conv3d 클래스 제공
  - 1차원 (예: 시계열 / NLP), 2차원 (예: 이미지), 3차원 (예: 비디오)
- 채널
  - 입력의 각 포인트에 있는 특성 차원을 의미
  - 예) 이미지에서는 픽셀마다 RGB의 3차원, NLP에서는 단어마다 어휘 사전의 크기만큼의 차원이 있음
  - PyTorch에서 입력채널 개수 = in_channels, 출력 채널의 개수 = out_channels
  - 적절한 출력 채널 개수 설정
    - 1에서 1024 사이
    - 일반적으로 입력 채널의 개수에서 2배 이상 줄이지 않음
  - 입력/출력 채널수와 커널의 개수, 채널수 간의 관계 ([그림 참고](https://ndb796.tistory.com/477))
    - 입력 채널 수 = 커널 채널 수 (입력: 6\*6\*3, 커널: 3\*3\*3 -> 입력의 마지막 수 = 커널의 마지막 수)
    - 커널 수 (필터 수) = 출력 채널 수 (커널: filter 2개, 출력: 4\*4\*2 -> 합성곱 커널의 갯수(채널x. 필터 수) = 출력 채널 수)
- 커널 크기
  - 커널 행렬의 너비
  - 커널 크기가 크면 합성곱마다 얻어지는 정보의 양 커짐, 츌력의 크기는 줄어듦
  - NLP에서의 n-그램과 유사 - 작고 자주 등장하는 패턴 감지 / 크고 가끔 등장하는 패턴 감지
- 스트라이드 (stride)
  - 합성곱 간의 스텝 크기 제어
  - stride = 커널 크기 : 커널 연산이 겹치지 않음
  - 스트라이드를 높여 의도적으로 출력 텐서 크기를 줄여 정보를 요약할 수 있음
- 패딩 (padding)
  - 합성곱을 할 때 특성맵의 전체 크기가 의도치 않게 줄어듦
  - 패딩 - 입력 텐서의 각 차원마다 앞 뒤에 0을 추가하여 인공적으로 늘려줌으로써, 합성곱을 더 많이 수행할 수 있도록 함
- 다일레이션 (dilation)
![스크린샷 2021-10-21 오후 9 23 24](https://user-images.githubusercontent.com/37107740/138276419-4b91890a-eb63-408b-b9ac-d5d6d4823c23.png)
  - 커널 원소 사이에 스텝 / 구멍 뚫린 커널
  - 파라미터 개수를 늘리지 않고 넓은 입력 공간을 요약하는 데 유용
  - 합성곱 층을 쌓을 때 유용
  - 연속된 다일레이션 합성곱은 수용장의 크기를 기하급수적으로 늘려줌
  - 수용장(receptive field): 신경망이 예측을 만들기 전에 바라보는 입력 공간의 크기
     - 위 그림에서는 다일레이션이 2일 때, 수용장의 크기는 5*5

### 4.4 예제: CNN으로 성씨 분류하기

#### BatchNormalization 추가 시 성능 향상
테스트 손실: 1.8788902064164479 (기존 1.818398882945379)
테스트 정확도: 72.13541666666667 (기존 56.77083333333333)

```python
        self.convnet = nn.Sequential(
            nn.Conv1d(in_channels=initial_num_channels, 
                      out_channels=num_channels, kernel_size=3),
            nn.BatchNorm1d(num_channels), # 추가
            nn.ELU(),
            nn.Conv1d(in_channels=num_channels, out_channels=num_channels, 
                      kernel_size=3, stride=2),
            nn.BatchNorm1d(num_channels), # 추가
            nn.ELU(),
            nn.Conv1d(in_channels=num_channels, out_channels=num_channels, 
                      kernel_size=3, stride=2),
            nn.BatchNorm1d(num_channels), # 추가
            nn.ELU(),
            nn.Conv1d(in_channels=num_channels, out_channels=num_channels, 
                      kernel_size=3),
            nn.BatchNorm1d(num_channels), # 추가
            nn.ELU()
        )
        self.fc = nn.Linear(num_channels, num_classes)
```

#### ELU 활성함수
https://excelsior-cjh.tistory.com/177
<br>

#### Vocabulary Set 형태
{'@': 0, 'T': 1, 'o': 2, 't': 3, 'a': 4, 'h': 5, 'A': 6, 'b': 7, 'u': 8, 'd': 9, 'F': 10, 'k': 11, 'r': 12, 'y': 13, 'S': 14, 'e': 15, 'g': 16, 'C': 17, 'm': 18, 'H': 19, 'i': 20, 'K': 21, 'n': 22, 'W': 23, 's': 24, 'f': 25, 'G': 26, 'M': 27, 'l': 28, 'B': 29, 'z': 30, 'N': 31, 'I': 32, 'w': 33, 'D': 34, 'Q': 35, 'j': 36, 'E': 37, 'R': 38, 'Z': 39, 'c': 40, 'Y': 41, 'J': 42, 'L': 43, 'O': 44, '-': 45, 'P': 46, 'X': 47, 'p': 48, ':': 49, 'v': 50, 'U': 51, '1': 52, 'V': 53, 'x': 54, 'q': 55, 'é': 56, 'É': 57, "'": 58, 'ß': 59, 'ö': 60, 'ä': 61, 'ü': 62, 'ú': 63, 'à': 64, 'ò': 65, 'è': 66, 'ó': 67, 'Ś': 68, 'ą': 69, 'ń': 70, 'á': 71, 'ż': 72, 'õ': 73, 'í': 74, 'ñ': 75, 'Á': 76}
<br>

#### Tensor Size

```python
import torch
import torch.nn as nn

init_num_channels=77 # feature dim = voca size
num_channels=256
batch_size=128
max_surname_len=17 # surname 중 가장 긴 것

x = torch.rand(batch_size,init_num_channels,max_surname_len) # 128, 77, 17
print('input_size:', x.shape)
conv1d = nn.Conv1d(init_num_channels, num_channels, kernel_size=3) # 77, 256
print('kernel_size:', conv1d.weight.shape)
out = conv1d(x)
print('output_size:',out.shape)

# input_size: torch.Size([128, 77, 17])
# kernel_size: torch.Size([256, 77, 3])
# output_size: torch.Size([128, 256, 15])
```

- conv1d에서의 kernel size ?
(Input Size) = (Batch_size, init_num_channels, max_surname_len) = (128, 77, 17)

```python
# 배치 하나만 표현했을 때,
[ [ [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    ...
    [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],

                        ... ...
 
    [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    ...
    [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] ] ]
```

<p align="center"><img src="https://user-images.githubusercontent.com/50584633/146201988-c2505984-3e08-41f8-b1b9-450dfcb1adaa.png" alt="drawing" width="700"></p>

참고: https://sanghyu.tistory.com/24

### 4.5 CNN에 관한 추가 내용
* CNN이 널리 사용되는데 중요한 역할을 하는 핵심적인 추가 요소 소개
* 현대적인 CNN 구조에서는 보통 이런 기법을 동시에 사용

#### 4.5.1 풀링 pooling
- 고차원 특성 맵을 저차원 특성 맵으로 요약하는 연산
- 통계적으로 약하고 크기가 큰 특성 맵을 강하고 작은 특성 맵으로 개선 할 수 있음
- 특성 맵의 국부적인 영역에 적용하는 합, 평균, 최댓값과 같은 산술 연산 
   - 각각 합 풀링, 평균 풀링, 최대 풀링 이라고 함
   - 최대 풀링 예시 (출처: https://wikidocs.net/62306)
   - <img width="378" alt="image" src="https://user-images.githubusercontent.com/26505830/139271015-c069f95e-a33f-46bf-917d-c851a3d79123.png">

#### 4.5.2 배치 정규화 batch normalization (BatchNorm) ??????????
- CNN을 만들 때 자주 사용되는 층
- CNN의 출력에 적용되어 활성화값의 평균이 0이고 단위 분산이 되도록 만들어 줌
- 모델이 파라미터 초기화에 덜 민감하게 만들고 학습률 튜닝을 단순화
- 참고
   - https://wiserloner.tistory.com/1162
   - https://sacko.tistory.com/44

#### 4.5.3 NiN 연결 (1x1 합성곱)
- NiN : network-in-network
- kernerl_size=1 인 합성곱 커널을 사용
- 1x1 합성곱은 채널에 걸쳐 동작하는 완전 연결 층과 비슷함 
   - 채널이 많은 특성 맵을 얕은 특성 맵으로 매핑하는데 유용
   - 소량의 파라미터로 비선형성을 추가로 주입할 수 있는 저렴한 방법
- 참고: https://oi.readthedocs.io/en/latest/computer_vision/cnn/nin.html

#### 4.5.4 잔차 연결 / 잔차 블록
- 잔차 연결 : residual connection (= 스킵 연결 skip connection)
- 층이 100개 이상인 진짜 깊은 신경망을 가능하게 한 CNN의 중요한 트렌드
- 잔차 블록 (residual block) 의 출력 = conv(입력) + 입력
   - conv: 합성곱 함수
- 합성곱 출력에 입력을 더하려면 같은 크기를 유지해야 함
   - 이를 위해 보통 합성곱 하기 전에 패딩을 추가 (0을 추가하여 크기 동일하게 맞춤)
- 참고: https://velog.io/@kangtae/논문리뷰-Identity-Mappings-in-Deep-Residual-Networks
