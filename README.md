# Automotive Tank

English version: [README.en.md](https://github.com/kanta341/Automotive_tank/blob/main/README.en.md)

`automotive_tank` は、戦車型RC車両をPC支援で自動走行させるためのプロジェクトです。Raspberry Pi / Linux側からPCへカメラ映像をUDPで送り、PC側でリアルタイム認識、BEV生成、ローカルプランニング、制御指令生成を行い、再びLinux側へモーター指令を送ります。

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
  img_process/
    scr/
      image_pipeline.py
    model/                  # ローカル専用。Git管理外
  native/
    automotive_tank_native.cpp
    setup.py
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

画像処理パイプラインの実装は `img_process/scr/image_pipeline.py` にあります。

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

## ジャイロ・加速度センサによるIPM補正

gyro対応USB Webカメラ版では、IPMに使うカメラピッチ角を固定値だけにせず、MPU6050のジャイロと加速度センサで補正します。対象ファイルは `webcam_control/linux_webcam_tank_control_gyro.py`、`webcam_control/linux_webcam_tank_control_gyro_auto.py`、`webcam_control/pc_webcam_vision_remote_client_gyro.py`、`webcam_control/pc_webcam_auto_follow_client_gyro.py` です。

Linux側では起動時に戦車を静止させ、MPU6050のY軸ジャイロbiasと、加速度センサのX/Z重力ベクトルを基準値として取得します。その後、Y軸ジャイロ角を積分して `yAxisAngleDeg` としてPCへUDP送信し、同時に加速度センサから推定した重力基準の角度を `accelYAxisAngleDeg` として送ります。Y軸角が増える方向は、カメラが上向きになる方向として扱っています。

PC側では、カメラ画像のフレーム差分から「車体がほぼ止まっているか」を判定します。走行中は短時間の応答が滑らかなジャイロ積分角を使い、静止中は加速度センサの重力方向へ少しずつ補正します。これにより、ジャイロだけを積分した場合に起きる角度ドリフトを抑えつつ、走行中の細かい振動や加速度ノイズに過剰反応しないようにしています。

IPMでは、カメラが上を向くほど地面に対する見下ろし角が小さくなるため、PC側では以下の関係でBEV生成用pitchを更新します。

```text
ipm_pitch_deg = camera_base_pitch_deg - applied_y_axis_angle_deg
```

主な調整項目:

- `GYRO_CALIBRATION_SECONDS`: 起動時のジャイロbias・重力基準取得時間
- `GYRO_LOW_PASS_ALPHA`: ジャイロ角速度のローパスフィルタ係数
- `GYRO_DEADBAND`: 微小な角速度を0扱いするしきい値
- `ACCEL_Y_AXIS_SIGN`: 加速度由来の角度符号が逆の場合に `-1.0` を指定
- `--gyro-image-hold-motion-threshold`: 静止判定に使う画像差分しきい値
- `--stationary-accel-correction-alpha`: 静止中に重力角へ寄せる強さ

## Planning / Control

USB Webカメラで人追従を行う場合は、戦車側で `webcam_control/linux_webcam_tank_control_gyro_auto.py`、PC側で `webcam_control/pc_webcam_auto_follow_client_gyro.py` を使います。PC側はplanning moduleとcontrol moduleに分離されています。

- `webcam_control/auto_follow_planner.py`: BEV占有グリッドからローカル経路を生成
- `webcam_control/auto_follow_controller.py`: 生成された経路を左右モーター指令へ変換

planningは、自動運転で一般的に使われるローカルプランニングの考え方に寄せています。BEV上の `bevObstacleMask`, `bevTraversableMask`, `bevObservedMask` を占有グリッドとして扱い、戦車座標系の前方に複数の候補経路を生成し、その中から最も安全で目的に近い経路を選びます。

処理の流れ:

1. セマンティックセグメンテーションとIPMからBEVを作る
2. BEVを「障害物」「走行可能」「観測済み」のマスクとして扱う
3. YOLOで人が検出されている場合は、その人の画像内位置に応じてローカルターゲットを左右へずらす
4. 人が見えていない場合は、前方に巡航用ターゲットを置く
5. 戦車前方に定曲率の候補軌道を複数rolloutする
6. 各候補をコスト評価する
7. 最小コストの経路を選択し、control moduleへ渡す

候補経路のコストには以下を含めています。

- 障害物マスクとの衝突量
- 障害物からのclearance
- 未観測領域を通る割合
- 走行可能領域上に乗っている割合
- ローカルターゲットとの横方向誤差
- 前方への進行量
- 曲率の大きさ
- 経路の滑らかさ

control moduleでは、選ばれた経路上のlookahead点を見て、pure-pursuitに近い形で曲率を計算し、左右モーター出力へ変換します。人が見えている時は `follow-speed`、人を見失った時は `cruise-speed` を基準速度にし、選ばれた経路が障害物に近い場合は速度を落として回避寄りの動きにします。

BEVウィンドウにはplanningの判断材料を直接表示します。

- 灰色: rolloutした候補経路
- 緑: 選択された経路
- シアンの十字: ローカルターゲット
- 黄色: 前方の障害物判定領域
- オレンジ/青: 左右の障害物スコア領域

## C++ Native Module

リアルタイム処理のうち、BEVマスク生成とplanning候補経路評価はC++ native moduleとして切り出せるようにしています。実装は `native/automotive_tank_native.cpp` です。

現在native化している処理:

- `build_bev_masks`: IPM後の `traversable`, `obstacle`, `observed` マスク生成
- `rollout_candidates`: BEV占有グリッド上での候補経路生成とコスト評価

Python側はoptional importになっているため、native moduleがビルドされていない環境では従来のNumPy/OpenCV実装に自動でfallbackします。ビルドする場合:

```bash
cd automotive_tank/native
python3 -m pip install pybind11
python3 setup.py build_ext --inplace
```

SegFormerやYOLOの推論そのものはPyTorch/Ultralytics内部で低レベル実装が使われるため、単純にC++へ移すだけでは大きく速くならない可能性があります。一方で、BEV生成やplanningはPython側の配列生成・ループ・マスク参照が多いため、native化の効果を検証しやすい領域です。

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
