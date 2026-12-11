# YOLOv3 기반 사진 속 인물 모자이크 처리

OpenCV의 DNN 모듈과 사전 학습된 YOLOv3 모델을 활용해, 사진 속 사람을 검출하고 해당 영역에 픽셀 모자이크를 적용하는 프로젝트입니다.

## 1. 프로젝트 개요

### 개발 배경 및 목적

인터넷에 사진을 공유할 때 초상권 보호를 위해 인물을 가려야 하는 경우가 많습니다.

기존 수업에서 다룬 YOLOv3 객체 검출 예제를 확장하여, 검출된 바운딩 박스(ROI) 좌표에 축소·확대 기반 픽셀 모자이크 알고리즘을 자동 적용하도록 했습니다.

### 주요 기능

- YOLOv3 모델을 이용한 다중 객체 검출 및 NMS 중복 박스 제거

- 모자이크 대상 클래스 선택 필터링 (target_classes 설정을 통해 특정 객체만 선택 처리)

- 모자이크 강도(mosaic_level) 조절 기능

- 원본 이미지를 보존한 채 모자이크 결과 이미지(mosaic_result.jpg) 자동 저장



## 2. 데모 및 예시

### 원본 이미지 (image1.jpg)
![원본 이미지](images/image1.jpg)


### 모자이크 적용 결과 (mosaic_result1.jpg)
![모자이크 결과](images/mosaic_result1.jpg)





## 3. 개발 환경 및 사용한 패키지

### 사용한 패키지 및 버전

| 패키지명 | 버전 | 용도 |
| :--- | :---: | :--- |
| `opencv-python` | `4.14.0.94` | 이미지 입출력, YOLOv3 DNN 추론, 영역 리사이즈(모자이크 처리) |
| `numpy` | `2.5.4` | 이미지 배열 슬라이싱(ROI 추출) 및 검출 점수 행렬 연산 |



### 패키지 설치 방법
`pip install opencv-python==4.14.0.94 numpy==2.5.4`


## 4. 실행 방법

### (1) 파일 준비

GitHub 파일 용량 제한으로 인해 대용량 가중치 파일(yolov3.weights)은 포함되어 있지 않습니다. 같은 폴더에 yolov3.weight 를 준비한 뒤 실행해주세요.
실행 전 아래 파일들을 소스 코드와 같은 디렉토리에 위치시켜 주세요.

- `mosaic.py` (실행 파일)
- `yolov3.cfg` (YOLOv3 네트워크 설정 파일)
- `coco.names`(COCO 데이터셋 80개 클래스 이름 파일)
- `yolov3.weights` (YOLOv3 사전 학습 가중치 파일 - Darknet 공식 사이트에서 다운로드)
- 테스트용 이미지 (ex: `image1.jpg`)


### (2) 프로그램 실행

프로젝트 폴더로 이동한 후 아래 파일을 실행합니다.

`mosaic.py`


### (3) 주요 설정 변경 (선택 사항)

코드 내 아래 변수를 수정하여 모자이크 강도를 조절할 수 있습니다.

`mosaic_level = 12`

숫자가 클수록 모자이크 블록이 커집니다.


### (4) 결과 확인

실행 시 Mosaic Result 창으로 결과 이미지가 출력되며, 아무 키나 누르면 창이 
닫힙니다. 

images 폴더에 mosaic_result.jpg가 저장됩니다.




## 5. 참고 자료

OpenCV 공식 문서 (DNN 모듈 및 이미지 리사이즈): https://docs.opencv.org/

YOLOv3 공식 페이지 (Darknet / cfg & weights): https://pjreddie.com/darknet/yolo/

COCO Dataset 클래스 목록: https://cocodataset.org/

수업 실습 코드: OpenCV DNN 기반 YOLOv3 객체 검출 실습 예제 코드 참고 및 확장