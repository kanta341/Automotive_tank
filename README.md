# Automotive Tank

英語版はこちら: [README.en.md](README.en.md)

`automotive_tank` は、戦車型RC車両をPC支援で自動走行させるためのプロジェクトです。Raspberry Pi / Linux側からPCへカメラ映像をUDPで送り、PC側でリアルタイム認識、BEV生成、ローカルプランニング、制御指令生成を行い、再びLinux側へモーター指令を送ります。

![Automotive Tank prototype](img/IMG_1972.jpg)

現在の主な機能は以下です。

- Raspberry Pi / Linux側のカメラストリーミングとモーター制御
- PC側からのUDPキーボード操作
- セマンティックセグメンテーションのリアルタイムoverlay
- YOLO + ByteTrackによる人検出
- 固定カメラパラメータとIPMによるBEV生成
- モーター指令に基づく簡易自己位置推定
- BEV走行可能領域のローカルマッピング
- YOLOで検出した人への自動追従
- BEV占有グリッドに基づくローカル経路計画と障害物回避

モデル重みなどの大容量ローカル資産はGit管理しません。認識パイプラインを動かす環境では、必要なモデルを `img_process/model/` 以下に配置してください。

## ディレクトリ構成

```text
automotive_tank/
  README.md
  README.en.md
  .gitignore
  img.md
  img/
    IMG_1972.jpg
    IMG_1975.jpg
  img_process/
    scr/
      image_pipeline.py
    model/                  # ローカル専用。Git管理外
  tank_control/
    linux_tank_control.py
    pc_remote_client.py
    pc_vision_remote_client.py
    pc_auto_follow_client.py
    local_mapping.py
    pc_gamepad_remote_client.py
  webcam_control/
    linux_webcam_tank_control.py
    linux_webcam_tank_control_gyro.py
    linux_webcam_tank_control_gyro_auto.py
    pc_webcam_vision_remote_client.py
    pc_webcam_vision_remote_client_gyro.py
    pc_webcam_auto_follow_client_gyro.py
    auto_follow_planner.py
    auto_follow_controller.py
```

## 実行時の役割

Linux / Raspberry Pi側:

- H.264カメラ映像をPCのUDP `8000` 番へ送信
- PCからUDP `5005` 番で制御パケットを受信
- 左右モーター出力を滑らかに変化させて適用
- 砲台/砲身コマンドにも対応。ただし現在のキーボード系クライアントは中立値を送信
- ADS1115が使える場合はバッテリー電圧を監視

PC側:

- UDP映像ストリームを受信
- 戦車の制御パケットを送信
- 必要に応じてセマンティックセグメンテーション、YOLO人検出、ByteTrack ID付け、BEV表示を実行
- auto-follow実行時はモーター指令から車体姿勢を簡易推定
- BEVの走行可能/非走行可能情報をローカル占有マップへ統合

## Linux側の起動

戦車側で実行します。

```bash
python3 tank_control/linux_tank_control.py
```

デフォルトのPC映像送信先は以下です。

```text
172.20.10.2:8000
```

PCのIPが変わる場合は環境変数で指定します。

```bash
PC_VIDEO_IP=<PC_IP_ADDRESS> python3 tank_control/linux_tank_control.py
```

## PCキーボード操作

PC側で実行します。

```bash
python3 tank_control/pc_remote_client.py --linux-ip <LINUX_IP_ADDRESS>
```

キー操作:

- `w`: 両輪を前進
- `s`: 両輪を後退
- `d`: 左モーターを前進
- `c`: 左モーターを後退
- `a`: 右モーターを前進
- `z`: 右モーターを後退
- `space`: 指令を停止
- `q` または `Esc`: 終了

実機では、もともとの数値上の向きと実際のモーター回転方向が逆になっています。そのためPCクライアントでは、意味としての前進をLinuxへ送る時に負値、後退を送る時に正値へ変換しています。

Linuxへ送信されるデフォルト値:

- `w`: 両輪前進 -> `left=-1.00`, `right=-1.00`
- `s`: 両輪後退 -> `left=1.00`, `right=1.00`
- `d`: 左モーター前進 -> `left=-1.00`, `right=0.00`
- `c`: 左モーター後退 -> `left=1.00`, `right=0.00`
- `a`: 右モーター前進 -> `left=0.00`, `right=-1.00`
- `z`: 右モーター後退 -> `left=0.00`, `right=1.00`

低出力で試す場合:

```bash
python3 tank_control/pc_remote_client.py --linux-ip <LINUX_IP_ADDRESS> --motor-power 0.30
```

## PCビジョン + 手動制御

セグメンテーション、人検出、BEVを表示しながら手動操作する場合に使います。

```bash
python3 tank_control/pc_vision_remote_client.py --linux-ip <LINUX_IP_ADDRESS>
```

このクライアントは `pc_remote_client.py` と同じキーボード操作に加えて、以下のウィンドウを開きます。

- `Tank Segmentation + Person Detection`
  - セマンティックセグメンテーションoverlay
  - 主要領域のラベル表示
  - YOLO + ByteTrackによる人のbbox
- `Tank BEV`
  - 床らしいラベルを使ったIPMベースのbird's-eye view

BEVで床・走行可能領域として扱うラベルには、`floor`, `sidewalk`, `road`, `grass`, `earth`, `field`, `sand`, `path`, `stairs`, `stairway`, `runway`, `dirt track`, `land`, `step`, `water`, `bed` を含めています。

通常のビジョンクライアントでは、リアルタイム画像上にデバッグ文字列を重ねません。overlay上の文字はセグメンテーション領域ラベルのみです。

主なオプション:

```bash
python3 tank_control/pc_vision_remote_client.py \
  --linux-ip <LINUX_IP_ADDRESS> \
  --device auto \
  --vision-width 640 \
  --vision-height 360 \
  --camera-height-mm 120 \
  --camera-pitch-deg 0
```

認識パイプラインで使うモデル:

- SegFormer: `img_process/model/segformer-b0-finetuned-ade-512-512/`
- YOLO: `img_process/model/yolo11n.pt`
- ByteTrack: `img_process/model/bytetrack.yaml`

画像処理パイプラインの詳細は [img.md](img.md) を参照してください。

## USB Webカメラ実行

Raspberry PiのCSIカメラコネクタが使えない場合は、`webcam_control/` のUSB Webカメラ版を使います。

Linux / Raspberry Pi側:

```bash
python3 webcam_control/linux_webcam_tank_control.py
```

PC側:

```bash
python3 webcam_control/pc_webcam_vision_remote_client.py --linux-ip <LINUX_IP_ADDRESS>
```

Linux側スクリプトは `linux_tank_control.py` と同じ制御パケット形式・モーター制御ロジックを保ちつつ、`rpicam-vid` の代わりに `ffmpeg` で `/dev/video0` を取得します。USBカメラの解像度やフォーマット設定は [webcam_control/README.md](webcam_control/README.md) を参照してください。

gyro対応USB Webカメラ版では、IPMのカメラピッチ補正に2種類のIMU情報を使います。走行中はY軸ジャイロ角を使い、カメラ画像がほぼ静止している時は加速度センサの重力方向へ補正して、ジャイロドリフトを抑えます。

USB Webカメラで人追従を行う場合は、戦車側で `webcam_control/linux_webcam_tank_control_gyro_auto.py`、PC側で `webcam_control/pc_webcam_auto_follow_client_gyro.py` を使います。PC側はplanning moduleとcontrol moduleに分離されています。`auto_follow_planner.py` がBEV占有グリッドからローカル経路を生成し、`auto_follow_controller.py` がその経路を左右モーター指令へ変換します。plannerはYOLOの人検出方向へ追従し、人が見えない時は前方巡航し、BEV上の占有領域を避ける候補経路を選びます。BEVウィンドウには候補経路、選択経路、ターゲット点、障害物判定領域が直接表示されます。

## PC自動追従

カメラ認識に基づいて自動走行させる場合に使います。

```bash
python3 tank_control/pc_auto_follow_client.py --linux-ip <LINUX_IP_ADDRESS>
```

挙動:

- YOLO + ByteTrackで人が見えている場合、その人の画面内水平方向へ向かう
- 人が検出されない場合は基本的に前進
- BEVで前方通路に障害物を検出した場合、近傍障害物が少ない側へ旋回
- ビジョン処理が一時的にフレーム落ちした場合、すぐ停止せず直近のauto指令を送り続ける
- ビジョン結果が一定時間古くなった場合は安全側としてauto指令を停止
- PC側で左右モーター指令から車体位置を簡易推定し、各フレームのBEV走行可能情報をローカル占有マップへ統合
- 同じマップセルが走行可能/非走行可能の両方として観測された場合、後から得た観測を優先
- `space` でauto modeとmanual keyboard modeを切り替え
- manual modeでは `pc_remote_client.py` と同じ `w/s`, `d/c`, `a/z` を使用
- `q` または `Esc` で終了

主な調整オプション:

```bash
python3 tank_control/pc_auto_follow_client.py \
  --linux-ip <LINUX_IP_ADDRESS> \
  --follow-speed 0.55 \
  --cruise-speed 0.35 \
  --obstacle-distance-mm 900 \
  --obstacle-corridor-half-width-mm 260 \
  --vision-stale-stop-seconds 2.0 \
  --wheel-base-mm 170 \
  --max-wheel-speed-mm-s 450 \
  --map-resolution-mm 40 \
  --bev-obstacle-near-keep-mm 350
```

auto clientもキーボードクライアントと同じモーター向き補正を使います。意味としての前進は、Linuxへ送信する前に負の `left/right` 値へ変換されます。

Linux側コントローラーにも通信タイムアウトがあります。PC側auto clientはビジョン処理中でも50 HzでUDP制御パケットを送り続ける前提です。

ローカルマッピングはdead reckoningのみです。ホイールエンコーダや外部自己位置推定センサは使っていません。実機に合わせて以下を調整してください。

- `--max-wheel-speed-mm-s`: フル出力時の推定車輪速度
- `--wheel-base-mm`: 実効的な左右履帯/車輪間隔
- `--left-motor-scale`, `--right-motor-scale`: 左右モーター差の補正
- `--motor-ramp-per-s`: 指令値のランプ速度推定。デフォルト `2.5` はLinux側の `0.05 / 0.02 s` に対応
- `--map-size-mm`, `--map-resolution-mm`: ローカル占有マップのサイズとセル解像度
- `--bev-obstacle-near-keep-mm`: 非床領域を障害物として保持する奥行き

BEVの障害物マスクでは、connectedな非床領域の手前側だけを障害物として保持します。これは背の高い物体がIPMによって地面上へ引き伸ばされ、実際より奥まで非走行可能に見える問題を抑えるためです。同じblobの奥側セルは走行可能扱いに戻すため、別角度からの後続観測でマップを自然に上書きできます。

## UDP制御パケット

PCからLinuxのUDP `5005` 番へ以下を送ります。

```text
left,right,yaw,pitch,fire,isGameActive
```

例:

```text
1.00,1.00,0.00,0.00,0,1
```

値の範囲:

- `left`, `right`, `yaw`, `pitch`: `-1.0` から `1.0`
- `fire`: 予約。現在は `0`
- `isGameActive`: `0` または `1`

現在のキーボード系クライアントは以下を送ります。

```text
yaw=0.00
pitch=0.00
fire=0
```

Linux側は `left` と `right` をtarget値として受け取り、各モーター出力を `0.02 s` ごとに `0.05` ずつtargetへ近づけます。したがって `0.00` から `1.00` または `-1.00` へ変化するには約 `0.4 s` かかります。

## PC Gamepad Client

`pc_gamepad_remote_client.py` は今後の利用のために残しています。ただしpygameからゲームパッドとして見えている必要があります。

検出されているゲームパッド一覧:

```bash
python3 tank_control/pc_gamepad_remote_client.py --list-gamepads
```

`Found 0 gamepad(s).` と表示される場合は、キーボード操作またはビジョンクライアントを使ってください。

## 依存関係

PC側:

- Python 3
- OpenCV Python (`cv2`)
- NumPy
- Pillow
- PyTorch
- transformers
- ultralytics
- FFmpeg
- `pc_gamepad_remote_client.py` を使う場合のみpygame

Linux / Raspberry Pi側:

- Python 3
- `gpiozero`
- `pigpio`
- `rpicam-vid`
- `adafruit-circuitpython-ads1x15`
- `board`
- `busio`

## Git管理方針

Gitではソースコードとドキュメントのみを管理します。以下はローカルに置き、Git管理外にします。

- `img_process/model/`
- 生成物
- キャプチャ画像/動画
- 仮想環境
- Pythonキャッシュ

## プロジェクトメモ

このリポジトリのソフトウェアは、認識、BEV投影、ローカルマッピング、遠隔操作、自律制御のレイヤーを扱います。物理的な戦車プラットフォームとハードウェア側の製作は別の学生によるものです。このリポジトリでは、そのプラットフォーム上で自動運転に近い認識・経路計画・制御技術を小型RC車両に実装し、検証することを目的としています。
