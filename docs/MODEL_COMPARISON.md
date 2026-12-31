# Model comparison

Published figures below were read on 1 January 2027 from the linked pages. They were measured on general benchmarks, **not on our videos**. Our own measurements belong in [EXPERIMENTS.md](EXPERIMENTS.md).

## Detection

| | YOLO11n (chosen) | YOLOv8n (baseline) |
|---|---|---|
| Input size | 640 px | 640 px |
| mAP@50:95 on COCO | **39.5** | 37.3 |
| Parameters | **2.6 M** | 3.2 M |
| Computation | **6.5 B FLOPs** | 8.7 B FLOPs |
| Published CPU latency (ONNX) | **8.66 ms** | 9.54 ms |
| Published GPU latency (TensorRT) | 0.399 ms | **0.328 ms** |

Sources: [YOLO11](https://docs.ultralytics.com/models/yolo11/), [YOLOv8](https://docs.ultralytics.com/models/yolov8/). Latencies come from server hardware and optimised formats, so they are not what a laptop with PyTorch gives.

**Why YOLO11n:** more accurate on COCO with fewer parameters and less computation. The "n" (nano) version suits a laptop and stays usable without a GPU. COCO already contains cars, motorcycles, buses and trucks, so no training is needed to start.

**Alternatives set aside:**

- *Background subtraction*: fast, but parked vehicles blend into the background, and they matter most here.
- *Two-stage detectors such as Faster R-CNN*: heavier, which is a drawback for live video on a laptop.
- *Fine-tuning*: justified only if our measurements show that pretrained weights are not good enough. It would also need a training set.

## Tracking

| | ByteTrack (chosen) | BoT-SORT |
|---|---|---|
| Main idea | Also matches low-confidence boxes with existing tracks | Adds camera motion compensation and optional appearance matching |
| MOTA, MOT17 | 80.3 | 80.5 |
| IDF1, MOT17 | 77.3 | 80.2 |
| HOTA, MOT17 | 63.1 | 65.0 |

Sources: [ByteTrack](https://arxiv.org/abs/2110.06864), [BoT-SORT](https://arxiv.org/abs/2206.14651). MOT17 contains **pedestrians**, and both papers use their own detectors, so the ranking may differ for vehicles in a car park.

**Why ByteTrack by default:** our camera is fixed, so camera motion compensation, the main addition of BoT-SORT without appearance matching, should bring little. ByteTrack is also simpler to explain. This is a hypothesis to test on the validation video: if BoT-SORT keeps IDs better, change `tracker.type` in `configs/settings.yaml`.

In our implementation, appearance matching is disabled for BoT-SORT.
