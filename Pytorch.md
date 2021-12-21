### Squeeze, Unsqueeze

#### Squeeze
- SurnameClassifier의 forward 메소드 내에 존재
- dimension이 1인 차원을 제거 ex) [1, 20, 17] -> [20, 17]
- 해당 코드에서는 squeeze(dim=2)인데, 이는 dim=2 (즉 3번째)가 1이라면 제거하고 그렇지 않으면 제거하지 않음

#### Unsqueeze
- predict_nationality 추론 시 코드에 존재
- dimension이 1인 차원을 생성 ex) unsqueeze(0) [20, 17] -> [1, 20, 17]
- classifier에 3차원으로 학습 시켰으므로, test에서는 배치크기를 1로 생각하는 것?