# PrintPupper — Raspberry Pi 5 Port & Isaac Lab Sim2Real RL Fork

> This repository is a fork of [r9kawai/PrintPupper](https://github.com/r9kawai/PrintPupper) (`v0.2.5_fix`) extended for **Raspberry Pi 5** hardware control and **Isaac Lab Sim2Real reinforcement learning** (blind IMU-only locomotion over slippery floors and small steps).
>
> 本リポジトリは [r9kawai/PrintPupper](https://github.com/r9kawai/PrintPupper)（`v0.2.5_fix`）のフォークです。**Raspberry Pi 5 への実機移植**と、**Isaac Lab による Sim2Real 強化学習（関節角度センサなし・IMU のみでの滑り床・段差歩行）**を追加・実機検証しています。

## Changes in This Fork / このフォークでの主な変更点

1. **Raspberry Pi 5 Port (`rp1_pio_pwm/`, `src/`)**
   - 外部 PWM ドライバ基板なしで、Pi 5 内蔵 RP1 PIO（`/dev/pio0`）による **12ch 100 Hz サーボ PWM**（0.1 µs 分解能・ハードウェア 500–2500 µs クランプ）を実装。
   - **DS3235 270° / 180° サーボプロファイル**（`rp1_pio_pwm/servo_profile.json`）、**MPU-6050 / MPU-6500 I2C IMU ドライバ**（100 Hz 相補フィルタ・姿勢安定化・自動チューニング）、およびキーボード操縦・キャリブレーションツールを追加。
   - *Native Raspberry Pi 5 RP1 PIO 12-channel 100 Hz PWM driver (0.1 µs resolution, 500–2500 µs hardware clamp), 270°/180° servo profiles, MPU-6050/6500 IMU complementary-filter driver, and keyboard control/calibration tools.*

2. **Isaac Lab Sim2Real RL Pipeline (`isaaclab/`)**
   - 閉ループ非平行リンクのダミー質量・慣性パッチを撤去し、実測総重量 **1719 g**・直接閉ループ接続・物理 `"force"` ドライブによるクリーンな URDF / USD パイプライン（`isaaclab/assets/`）を構築。
   - 関節角度センサを持たない実機向けに、**Asymmetric Actor-Critic**（Actor は IMU 角速度・重力ベクトル・速度指令・1.6 Hz 位相クロック・過去アクション履歴 10 ステップのみ／学習時 Critic のみ特権状態＋足元地形スキャン）を採用。
   - 滑りやすい床（摩擦 DR `0.25–1.20`＋`feet_slide`）、制御遅延 DR（0–40 ms）、質量/重心/サーボゲイン DR、外乱プッシュ、および 0.8–2.5 cm 段差・小階段環境で学習・アブレーション検証を実施。
   - *Clean 1719 g direct closed-loop URDF/USD pipeline (force drives, no dummy mass/inertia hacks), Asymmetric Actor-Critic blind locomotion (IMU + 10-step history + 1.6 Hz gait clock), friction/slip/delay/mass DR, and 0.8–2.5 cm step/rough-terrain training.*

3. **Pi 5 Real-Robot RL Deployment, Fall Recovery & Safety Suite (`src/rl/`)**
   - 追加ライブラリ不要の **純 NumPy MLP 推論エンジン**（歩行：`src/rl/policies/printpupper_candC_rough_v2.npz`、転倒復帰：`src/rl/policies/printpupper_recB_strict_linkage.npz`・ONNX 版も同梱、50 Hz リアルタイム推論 < 0.2 ms）を実装。
   - **転倒復帰（Fall Recovery）→ ニュートラル平滑補間 → 歩行シームレス復帰**に対応：
     - **アルゴリズム復帰（非 RL、`--recover algo`）**：IMU 重力方向（3D SO(3) 相補フィルタ・±180° 連続）で転倒側を自動判定し、閉リンク特異点を避けたキーフレーム軌道で復帰（実機初回テスト推奨）。
     - **強化学習復帰（RL、`--recover recB`）**：閉リンク伝達角マージン制約付きで学習した `RecB` ポリシーによる復帰。
   - 着地前安全確認ツール（`src/rl/verify_imu_frame.py`, `src/rl/verify_joint_signs.py`）、ソフトスタート、傾き非常停止、キーボード操作、CSV テレメトリ記録を同梱。
   - *Zero-dependency pure NumPy 50 Hz runner (`src/rl/run_rl_policy.py`) with 3D SO(3) IMU gravity filter, selectable Algorithmic (`--recover algo`) or RL (`--recover recB`) fall recovery handing off smoothly into the 1.67 Hz rough-terrain walking policy, stand verification utilities, soft-start, E-stop, keyboard control, and CSV telemetry logging.*

### Quick Start on Raspberry Pi 5 (RL Policy & Fall Recovery)
```bash
# 1. Verify IMU orientation in Isaac Lab body frame (servos OFF)
python3 src/rl/verify_imu_frame.py
# 2. Verify all 12 joint directions on calibration stand
python3 src/rl/verify_joint_signs.py
# 3. Run the trained 1.67 Hz trot rough-terrain policy with keyboard control
python3 src/rl/run_rl_policy.py --keyboard --log-csv src/rl/logs/run1.csv

# 4. Fall Recovery — Step A: Algorithmic (non-RL, recommended first for safety)
#    Start with recovery-only at 80% speed, then full speed + walking handoff:
python3 src/rl/run_rl_policy.py --recover algo --recover-only --recover-speed 0.8
python3 src/rl/run_rl_policy.py --recover algo --keyboard --log-csv src/rl/logs/rec_algo.csv

# 5. Fall Recovery — Step B: RL policy (RecB, strict 4-bar linkage margin)
python3 src/rl/run_rl_policy.py --recover recB --recover-only
python3 src/rl/run_rl_policy.py --recover recB --keyboard --log-csv src/rl/logs/rec_recB.csv
```

---

# PrintPupper  
## Release v0.2 2025 Aug 14
PrintPupper is an open-source quadruped robot that anyone can build. It is based on Pupper, developed by Stanford University, and has been redesigned to be cheaper and easier to build. With just a 3D printer and inexpensive parts, you can build a full-fledged quadruped robot with 12 joints.  
PrintPupper は誰でも作れるオープンソースの四足歩行ロボットです。スタンフォード大学の開発したPupperを元に、より安価に簡単に作れるよう再設計しました。3Dプリンタと安価な部品だけで12自由度の本格四足ロボを作れます。
  
![](etc/fig_ppv02_mainView.png)  
  
## printpupper.com  
[https://www.printpupper.com/](https://www.printpupper.com/)  
This portal site explains the assembly procedure with detailed figs.
このポータルサイトでは組立手順を詳細な図で説明しています。
  
・3DプリンターとAmazonで容易に入手できる安価な部品だけで作れる。  
・組立手順をWebで詳細に説明。  
・FreeCAD設計データ、KiCAD基板設計データなど全てGitHubで公開。  
・オリジナル設計よりも頑丈で壊れにくい。  
・USBジョイパッド対応。  
・キャリブレーション作業がジョイパッドだけで可能。  
・RC用大容量バッテリー搭載可能で40分の連続歩行。  
・拡張性あり、改造が容易、IMU搭載が可能。  
・Raspberry Pi 3以降または、Raspberry Pi Zero 2 W での作成が可能。  
  
・Can be built using only a 3D printer and inexpensive parts readily available on Amazon.  
・Assembly instructions are explained in detail on the Web.  
・FreeCAD design data, KiCAD board design data, etc. are all available on GitHub.  
・Sturdier and less likely to break than the original design.  
・Compatible with USB joypad.  
・Calibration can be done using only the joypad.  
・Can be equipped with a large-capacity RC battery for 40 minutes of continuous walking.  
・Expandable, easy to modify, and can be equipped with an IMU.  
・Can be built with a Raspberry Pi 3 or later, or a Raspberry Pi Zero 2 W.  
  
