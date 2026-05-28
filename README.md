# Deep-Learning-from-scratch

1. DataHandler (데이터 관리자)
데이터의 전처리, 정규화, 미니 배치를 담당하며 각 Handler에게 데이터를 공급합니다.

역할: 원본 데이터를 신경망이 소화할 수 있는 형태로 가공하고 분배합니다.

Input: 원본 데이터셋 파일 경로 또는 배열, 배치 크기(Batch size), 정규화 옵션 등.

Output: 학습/검증/테스트에 사용할 입력 특징 데이터(X)와 정답 레이블(Y)의 묶음(Batch). (주로 2차원 리스트 형태)

2. TrainingHandler (학습 지휘자)
학습 루프(Epoch)를 돌며 DNN을 훈련시킵니다.

역할: DataHandler로부터 훈련 데이터를 받아 DNN을 순전파/역전파시키고 가중치를 업데이트합니다.

Input: 초기화된 DNN 객체, 훈련용 데이터를 공급할 DataHandler 객체, 하이퍼파라미터(Epoch 수, 학습률 등).

Output: 학습이 완료된 최종 DNN 객체, 에포크별 훈련 손실(Training Loss) 기록 리스트.

3. ValidationHandler (검증 지휘자)
학습 중간(또는 에포크 끝)에 모델이 과적합(Overfitting)되지 않았는지 평가합니다.

역할: 역전파(학습)는 수행하지 않고, 오직 순전파만 실행하여 성능을 측정합니다.

Input: 학습 중인 DNN 객체, 검증용 데이터를 공급할 DataHandler 객체.

Output: 해당 에포크의 검증 손실(Validation Loss) 및 정확도(Accuracy) 수치.

4. TestHandler (최종 평가자)
모든 학습이 끝난 후, 모델이 한 번도 본 적 없는 데이터로 최종 성능을 평가합니다.

역할: ValidationHandler와 거의 동일하지만, 학습 과정에 전혀 관여하지 않는 독립적인 평가를 수행합니다.

Input: 최종 학습이 완료된 DNN 객체, 테스트용 데이터를 공급할 DataHandler 객체.

Output: 최종 테스트 손실 및 정확도, 모델의 최종 예측값(Predictions) 리스트.

5. DNN (네트워크 총괄)
전체 신경망의 층(Layer)들을 배열로 관리하고, 손실(Loss)을 계산합니다.

역할: Handler의 요청을 받아 입력 데이터를 첫 번째 Layer부터 마지막 Layer까지 통과시키고, 반대로 오차를 맨 끝에서 처음으로 역전파시킵니다.

순전파 Input: Handler가 넘겨준 1개의 데이터 샘플 또는 미니 배치 (List[float] 형태).

순전파 Output: 신경망의 최종 예측값 (List[float] 형태).

역전파 Input: 최종 예측값과 정답(Y) 간의 오차를 기반으로 계산된 최초의 손실 기울기(Loss Gradient).

역전파 Output: 없음 (내부적으로 각 Layer의 역전파 메서드를 순차적으로 호출하기만 함).

6. Layer (노드 관리자)
자신이 소속된 은닉층 또는 출력층의 Node 객체들을 리스트로 관리합니다.

역할: 이전 층의 출력을 받아 자신의 모든 Node에게 분배하고, Node들의 결과를 모아 다음 층으로 전달합니다.

순전파 Input: 이전 Layer(또는 원본 데이터)에서 넘어온 출력값 리스트 (List[float]).

순전파 Output: 현재 Layer에 속한 모든 Node들의 계산 결과를 모은 리스트 (List[float]).

역전파 Input: 다음 Layer에서 넘어온 오차(Delta) 리스트 (List[float]).

역전파 Output: 현재 Layer의 연산을 거쳐 이전 Layer로 다시 넘겨줄 오차 리스트 (List[float]).

7. Node (최소 연산 단위)
실제 수학적 연산(가중치 곱셈, 편향 덧셈, 활성화 함수 적용, 미분)이 일어나는 곳입니다.

역할: 자신에게 할당된 가중치를 이용해 단일 출력값을 만들고, 자신의 기울기(Gradient)를 기억합니다.

순전파 Input: 이전 Layer에서 넘어온 출력값 리스트 (List[float]).

순전파 Output: 수식을 거친 단일 실수값 (float).

역전파 Input: 다음 Layer로부터 자신에게 할당된 단일 오차값 (float).

역전파 Output: 이전 Layer의 각 노드에게 돌려줄 자신의 오차 기여도 리스트 (List[float]).