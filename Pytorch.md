### Squeeze, Unsqueeze

#### Squeeze
- SurnameClassifier의 forward 메소드 내에 존재
- dimension이 1인 차원을 제거 ex) [1, 20, 17] -> [20, 17]
- 해당 코드에서는 squeeze(dim=2)인데, 이는 dim=2 (즉 3번째)가 1이라면 제거하고 그렇지 않으면 제거하지 않음

#### Unsqueeze
- predict_nationality 추론 시 코드에 존재
- dimension이 1인 차원을 생성 ex) unsqueeze(0) [20, 17] -> [1, 20, 17]
- classifier에 3차원으로 학습 시켰으므로, test에서는 배치크기를 1로 생각하는 것?

### Tensor Size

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
