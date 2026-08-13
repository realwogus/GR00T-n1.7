# 액션 전문가 데이터 로딩 최적화

## 목표

CPU worker가 전체 shard를 디코딩하고 전처리하는 동안 GPU가 장시간 유휴 상태에 빠지는
문제를 줄인다. 실제로 관찰된 패턴은 CPU 작업이 약 10분간 진행된 뒤 GPU 작업이 약
10초간 진행되는 형태였다.

## 원인

기존 파이프라인에는 서로 영향을 키우는 두 가지 비용이 있었다.

1. `ShardedMixtureDataset`은 첫 sample을 반환하기 전에 `get_shard()`가 완전한 Python
   list를 반환할 때까지 기다렸다. 기본값인 `shard_size=1024`에서는 DataLoader가 batch를
   구성하기 전에 1,024개 sample 전체를 디코딩하고 전처리해야 했다.
2. `ShardedSingleStepDataset.shard_dataset()`은 각 episode를
   `1 / episode_sampling_rate`개의 조각으로 나눴다. 기본 sampling rate인 `0.1`에서는
   하나의 episode가 최대 10개 shard에 분산됐다. 각 조각을 로딩할 때 호출되는
   `LeRobotEpisodeLoader.__getitem__()`은 설정된 모든 카메라 영상의 전체 프레임을
   디코딩한다. 따라서 이후 shard에서 같은 영상을 다시 디코딩할 수 있었다.

`episode_sampling_rate`는 step의 90%를 버리는 방식으로 동작하지 않았다. 모든 step을
10개 그룹으로 나눈 뒤 모든 그룹을 그대로 유지했다.

추가 분석 결과, OpenCV 영상 backend에도 큰 병목이 있었다. episode 전체를 읽을 때
`indices`가 `[0, 1, 2, ...]`처럼 연속적이어도 각 프레임마다
`CAP_PROP_POS_FRAMES`를 설정한 뒤 `read()`를 호출했다. H.264/HEVC 같은 압축 영상에서
프레임 seek는 이전 keyframe부터 다시 디코딩할 수 있으므로, 긴 영상에서는 일반적인
순차 디코딩보다 훨씬 느려질 수 있다.

## 적용한 변경

### Shard 점진적 스트리밍

- 이전 `get_shard()` 동작과 호환되는 fallback을 포함한 `ShardedDataset.iter_shard()`를
  추가했다.
- `ShardedSingleStepDataset.iter_shard()`는 처리한 timestep을 즉시 하나씩 반환한다.
- 호환성을 위해 `get_shard()`는 유지하며, 필요할 때 `list(iter_shard(...))`를 생성한다.
- `ShardedMixtureDataset.__iter__()`은 완전한 shard list를 만드는 background future를
  기다리지 않고 `iter_shard()`를 직접 사용한다.

예상 동작은 다음과 같다.

```text
변경 전: shard 전체 디코딩/전처리 -> 첫 DataLoader batch -> GPU
변경 후: episode 하나 디코딩 -> 필요한 sample 처리 -> 첫 DataLoader batch -> GPU
```

이 변경은 shard 전체가 준비될 때까지 기다리는 초기 지연을 제거한다. 또한 처리된 sample
수에 비례해 RAM 사용량이 증가하는 문제를 방지한다.

### Episode locality 유지

- 각 episode는 정확히 하나의 논리적 shard에만 할당된다.
- episode 내부의 timestep 순서는 seed를 기반으로 계속 shuffle한다.
- shard 크기를 대략 균등하게 유지하기 위해 episode를 현재 가장 작은 shard에 순차적으로
  할당한다.
- episode를 온전히 유지하면서 episode 수보다 많은 shard를 만들 수 없으므로, shard 수의
  최댓값을 episode 수로 제한한다.

이를 통해 한 번 디코딩한 episode 영상을 해당 episode의 모든 선택된 timestep에 재사용할
수 있으며, 하나의 episode가 여러 shard에 나뉘어 동일 영상을 반복 디코딩하는 문제를
제거한다.

### OpenCV 연속 프레임 디코딩 최적화

- `VideoCapture.read()`가 프레임을 읽은 뒤 내부 위치를 다음 프레임으로 자동 이동한다는
  점을 이용한다.
- 요청한 인덱스가 현재 디코더의 다음 위치와 같으면 `read()`만 호출한다.
- 프레임을 건너뛰거나 동일 프레임을 다시 요청하는 비연속 인덱스에서만
  `CAP_PROP_POS_FRAMES`를 사용해 seek한다.
- 디코딩 도중 오류가 발생하더라도 `VideoCapture.release()`가 항상 호출되도록 정리했다.

예상 동작은 다음과 같다.

```text
변경 전: seek(0) -> read -> seek(1) -> read -> seek(2) -> read -> ...
변경 후: read(0) -> read(1) -> read(2) -> ...
```

현재 학습 경로의 `LeRobotEpisodeLoader`는 episode 전체를 읽기 위해
`np.arange(actual_length)`를 전달하므로, 대부분의 영상 로딩에서 불필요한 frame seek가
제거된다. 비연속 인덱스를 사용하는 다른 호출 경로의 동작은 그대로 유지된다.

## 동작상 절충점과 남은 한계

- 하나의 episode가 목표 shard 크기보다 길면 실제 shard가 `shard_size`를 초과할 수 있다.
  sample을 스트리밍하므로 더 이상 처리된 전체 shard list가 메모리에 쌓이지는 않는다.
- shard 안에서 sample은 episode별로 묶인다. episode와 timestep 순서는 계속 shuffle하지만,
  decode locality를 유지하기 위해 기존의 materialized shard 전체 shuffle은 제거했다.
- episode를 여러 shard에 배치해서 발생하던 중복 디코딩은 제거했지만, epoch가 바뀌거나
  동일 shard를 다시 방문할 때 사용할 영구적인 decoded-video cache는 없다.
- random color jitter, crop, normalization, state dropout은 계속 online으로 수행한다.
  전처리 결과를 cache에 고정하지 않는다.
- OpenCV 최적화는 연속 디코딩의 불필요한 seek를 제거하지만 영상 codec, 해상도, 카메라 수,
  저장 장치 성능에 따른 디코딩 비용 자체는 남아 있다.

## 검증

Shard 스트리밍과 episode locality 변경 당시 다음 명령을 실행했다.

```bash
uv run --with ruff ruff check --fix \
  gr00t/data/interfaces.py \
  gr00t/data/dataset/sharded_single_step_dataset.py \
  gr00t/data/dataset/sharded_mixture_dataset.py \
  tests/gr00t/data/test_sharded_datasets.py

uv run --with ruff ruff format \
  gr00t/data/interfaces.py \
  gr00t/data/dataset/sharded_single_step_dataset.py \
  gr00t/data/dataset/sharded_mixture_dataset.py \
  tests/gr00t/data/test_sharded_datasets.py

uv run --with pytest pytest \
  tests/gr00t/data/test_sharded_datasets.py \
  tests/gr00t/data/test_dataset_factory.py -q
```

결과는 **15개 테스트 통과**였다. 추가한 테스트는 점진적 iteration이 첫 sample을 반환하기
전에 하나의 sample만 처리하는지, 그리고 하나의 episode가 여러 shard에 포함되지 않는지
검증한다.

OpenCV 변경에는 다음 회귀 테스트를 추가했다.

- `[0, 1, 2]`처럼 연속된 인덱스에서는 `CAP_PROP_POS_FRAMES`를 호출하지 않는지 검증한다.
- `[2, 3, 7, 7, 8]`처럼 비연속 또는 중복된 인덱스에서는 필요한 위치에서만 seek하는지
  검증한다.
- 모든 경로에서 `VideoCapture.release()`가 호출되는지 검증한다.

현재 개발 환경에서는 `py_compile`과 `git diff --check`를 통과했다. 다만 로컬 Python
환경에 `pytest`가 설치되어 있지 않아 새 OpenCV 테스트는 실행하지 못했다. 의존성이 설치된
학습 환경에서는 다음 명령으로 실행할 수 있다.

```bash
python -m pytest \
  tests/gr00t/utils/test_video_backend.py::TestOpenCVSequentialDecode -q
```

## 실제 학습 검증

학습 설정을 변경하지 않고 기존 명령을 실행한다.

```bash
./train_action_expert.sh
```

이전 실행과 다음 지표를 비교한다.

- `Creating custom train dataloader`부터 첫 학습 step까지 걸린 시간
- 최소 100 step 동안의 GPU utilization
- warm-up 이후 `samples/sec` 또는 `steps/sec`
- CPU utilization과 저장 장치 read throughput
- host RAM 사용량
- 동일 step 구간의 loss curve

기존 `Wait for shard ...` 로그는 전체 shard materialization을 기다리지 않으므로 사라진다.
OpenCV backend에서는 episode 전체를 읽을 때 연속 디코딩을 사용하므로 video decode 시간도
줄어들어야 한다. 그래도 GPU가 자주 대기한다면 episode별 decode 시간과 sample processor
시간을 각각 측정해야 한다.

## GPU 데이터 공급 부족이 계속될 때의 다음 단계

실제 데이터셋에서 다음 항목을 개별적으로 계측한다.

1. parquet 로딩 시간
2. 카메라와 episode별 영상 디코딩 시간
3. sample processor 및 augmentation 시간
4. batch collator 및 Qwen processor 시간
5. GPU 학습 step 시간

영상 디코딩이 병목이면 random augmentation은 online으로 유지하면서 episode 단위 decoded
image cache(LMDB, Zarr 또는 WebDataset)를 구축하는 방안을 고려한다. processor가 병목이면
이미지/state/action 처리를 vectorized batch collator로 옮긴다. 전처리된 tensor shard를
cache하는 방식은 random augmentation을 고정하고 cache를 모델 processor 설정에 강하게
결합하므로 권장하지 않는다.
