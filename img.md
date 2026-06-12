# img_process

`img_process` は、カメラ画像列に対してセマンティックセグメンテーション、YOLO11n + ByteTrack、IPMによる鳥瞰図生成を行うためのモジュール群です。WebアプリやNext.jsには依存していません。

## 配置

- `img_process/scr/image_pipeline.py`
  - 主要な処理モジュールです。
  - `AutomotiveImageProcessor` を import して使います。
  - 1枚ごとの `process_frame()` と、時間的に連続した画像列向けの `process_sequence()` を提供します。

- `img_process/scr/__init__.py`
  - `AutomotiveImageProcessor` と `CameraConfig` を公開するための初期化ファイルです。

- `img_process/model/segformer-b0-finetuned-ade-512-512/`
  - `nvidia/segformer-b0-finetuned-ade-512-512` のローカルモデル一式です。
  - ADE20Kの床っぽいラベル（`floor`, `sidewalk`, `road`, `grass`, `earth`, `field`, `sand`, `path`, `stairs`, `stairway`, `runway`, `dirt track`, `land`, `step`, `water`, `bed`）を使って床領域を抽出します。

- `img_process/model/yolo11n.pt`
  - YOLO11n の重みです。
  - COCOの全クラスを検出します。

- `img_process/model/bytetrack.yaml`
  - ByteTrack のトラッカー設定です。
  - `process_sequence()` や連続した `process_frame()` 呼び出しで target ID を維持するために使います。

## 基本的な使い方

必要な主なPythonパッケージ:

- `torch`
- `transformers`
- `ultralytics`
- `opencv-python`
- `Pillow`
- `numpy`

```python
from pathlib import Path

from img_process.scr import AutomotiveImageProcessor, CameraConfig

processor = AutomotiveImageProcessor(
    camera_config=CameraConfig(
        focal_mm=3.04,
        horizontal_fov_deg=62.2,
        vertical_fov_deg=48.8,
        height_mm=120.0,
        pitch_deg=0.0,
    ),
    device="auto",
)

result = processor.process_frame("frame.jpg")

result["overlay"].save("overlay.jpg")
result["bev"].save("bev.jpg")
print(result["detections"])
print(result["bevObjects"])
```

連続画像を処理する場合:

```python
image_paths = sorted(Path("frames").glob("*.jpg"))
results = processor.process_sequence(image_paths, output_dir="img_process_outputs")
```

## 出力

`process_frame()` は主に以下を返します。

- `overlay`
  - セマンティックセグメンテーション結果、主要領域のラベル名、YOLO bboxを重ねた `PIL.Image` です。

- `bev`
  - IPMで生成した鳥瞰図 `PIL.Image` です。

- `labels`
  - セマンティックセグメンテーションの主要ラベル集計です。

- `detections`
  - YOLO11n + ByteTrack の検出結果です。
  - `className`, `confidence`, `bbox`, `targetId` を含みます。

- `bevObjects`
  - 床っぽい領域以外の領域と床領域の下側境界から推定した接地点候補です。
  - `imageContact`, `groundMm`, `bevPoint` を含みます。

- `timings`
  - セグメンテーション、BEV生成、YOLO + ByteTrack、全体処理の時間です。

## IPMの前提

IPMは以下のカメラ条件を使います。

- 焦点距離: `3.04 mm`
- 水平FOV: `62.2 deg`
- 垂直FOV: `48.8 deg`
- カメラ高さ: `120 mm`
- ピッチ角: `0 deg` デフォルト

FOVと焦点距離から画像上の `fx`, `fy`, `cx`, `cy` を計算し、画像ピクセルから床平面へのレイ交差で実床座標を求めます。BEVはデフォルトで幅 `1600 mm`、奥行き `2400 mm` の範囲を `420 x 560 px` に描画します。

実機でカメラが下向きの場合は、`CameraConfig(pitch_deg=...)` を調整してください。
