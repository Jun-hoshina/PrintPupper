# DS3235 サーボモータ パラメータ同定データ・検証資料

PrintPupper の 12 関節すべてに搭載されているデジタルサーボ **DS3235（270° 型）** を対象に、200 kHz オシロスコープ計測波形（PWM 入力・内部ポテンショメータ電圧・内部 DC モータ端子間電圧）から動特性（無駄時間・時定数・速度飽和・PID 閉ループモデル）を同定したデータと解析スクリプトです。

（※元の 200 kHz 生 CSV データ群は計 8.5 GB 以上あるため Git リポジトリには含めず、PWM 抽出＋1 kHz ダウンサンプリング済みの時系列データと、同定パラメータ・交差検証図・解析スクリプトのみを格納しています。）

---

## ファイル構成

| ファイル | 内容 |
|---|---|
| `ds3235_identified_params.json` | 最小二乗最適化により同定された線形 2 次モデル・非線形（PID＋DC モータ飽和）モデルのパラメータおよび角度キャリブレーション係数 |
| `ds3235_timeseries_1khz.csv` | 1 kHz にダウンサンプリング済みの実測データ（全 4 試験・7,132 行、わかりやすい列名付き CSV） |
| `ds3235_timeseries_1khz.npz` | 上記と同一データの NumPy 圧縮アーカイブ（`plot_cross_validation.py` 互換） |
| `ds3235_cross_validation.png` | 4 試験（30° ステップ・180° ステップ・ランダム・ランプ）における実測 vs 線形モデル vs 非線形モデルの交差検証プロット |
| `scripts/identify_motor.py` | 200 kHz 生 CSV から PWM 幅抽出・オフセット除去・極性判定・RK4 非線形最適化を行う同定スクリプト |
| `scripts/plot_cross_validation.py` | 同定済み JSON と 1 kHz NPZ データから交差検証グラフを再描画するスクリプト |
| `measurement_program/Load_cell2.py` | 計測時に使用したサーボ指令・データ収録プログラム |

---

## データ列名仕様（`ds3235_timeseries_1khz.csv`）

| 列名 | 単位 | 説明 |
|---|---|---|
| `test_case` | — | 試験種別：`step_30deg`（30° 刻みステップ）、`step_180deg`（180° 大ステップ）、`random_step`（ランダムステップ）、`ramp_triangle`（三角波／ランプ応答） |
| `time_s` | `s` | 試験開始からの経過時間（サンプリング周期 `1.0 ms` = `1 kHz`） |
| `target_angle_deg` | `deg` | PWM 入力パルス幅から角度換算した目標角度 |
| `actual_angle_deg` | `deg` | 内部ポテンショメータ電圧からキャリブレーション係数で換算した実測出力角度 |
| `target_pot_v` | `V` | 目標角度に対応するポテンショメータ相当電圧 |
| `actual_pot_v` | `V` | 内部ポテンショメータ実測電圧（範囲 `0.680–2.915 V`） |
| `motor_diff_v` | `V` | 内部 DC モータ端子間差分電圧（ゼロ点オフセット補正・極性統一済み） |

> `ds3235_timeseries_1khz.npz` には各試験プレフィックス（`30deg_`, `180deg_`, `random_`, `ramp_`）ごとに `t`, `target_pot`, `pot`, `motor`, `actual_angle`, `target_angle` の 6 配列が格納されています。

---

## 同定パラメータ一覧（`ds3235_identified_params.json`）

### 1. 線形 2 次伝達関数モデル（`linear`）
小振幅ステップ応答にフィットした閉ループ 2 次遅れ＋無駄時間モデル：

$$G(s) = \frac{K \omega_n^2}{s^2 + 2 \zeta \omega_n s + \omega_n^2} e^{-L s}$$

- `K = 0.9988`（DC ゲイン）
- `wn = 14.853 rad/s`（固有角周波数）
- `zeta = 0.8087`（減衰比）
- `delay = 0.004 s`（純無駄時間 `4.0 ms`）

### 2. 非線形モデル（`nonlinear`：PID コントローラ＋電圧飽和＋DC モータ 1 次遅れ）
大振幅ステップ（180°）・ランダム・ランプ応答まで一致する物理モデル：
- `Kv = -54.75`（速度ゲイン）, `Tm = 0.01659 s`（機械的時定数 `16.6 ms`）
- `Kp = -19.27`, `Ki = -0.961`, `Kd = 0.138`（内部 PID ゲイン）
- `Vmax = 4.012 V`（5V ベンチ電源計測時の実効モータ飽和電圧）, `Deadband = 0.0`
- `delay = 0.004 s`（純無駄時間 `4.0 ms`）

### 3. Isaac Lab Sim2Real アクチュエータモデルへの反映
- **無負荷最大速度**：180° ステップ実測で `220.8 deg/s = 3.85 rad/s`（平均印加電圧 `4.59 V`）。実機 2S LiPo 12 サーボ同時負荷時（`6.4–7.0 V`）にスケーリングし、**`velocity_limit = 5.8 rad/s`** に設定。
- **トルク-速度特性**：`ImplicitActuatorCfg` から **`DCMotorCfg`**（`effort_limit = saturation_effort = 3.0 Nm`, `stiffness = 20.0`, `damping = 0.45`, `friction = 0.04`, `armature = 0.008`）へ移行。
- **制御遅延**：35° ステップ応答の立ち上がり遅れ（モータ印加開始 `3–6 ms`・1° 到達 `22–24 ms`・$t_{63} = 126\text{–}133\text{ ms}$）に Raspberry Pi 5 の 100 Hz PWM 更新周期および 50 Hz RL 制御周期を加味し、学習時 **`min_delay = 1, max_delay = 3`（20–60 ms）**、評価基準 **`delay = 2`（40 ms）** として適用。

![DS3235 Cross Validation](ds3235_cross_validation.png)
