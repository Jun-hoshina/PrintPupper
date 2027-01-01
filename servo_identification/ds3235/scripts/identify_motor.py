"""
サーボモータ パラメータ同定スクリプト (v2)
参考プロジェクト (sg90調査) のロジックを忠実に再現し、
200kHzデータに対応した汎用的な同定プログラム。

使い方:
  python identify_motor.py <モーターフォルダ名>
  例: python identify_motor.py sg90再調査
"""
import os
import sys
import glob
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import butter, filtfilt, lsim
from scipy.optimize import least_squares
import scipy.signal as sig_mod

# ==============================================================
# 定数
# ==============================================================
DT_RAW = 0.000005   # 200 kHz
FS_RAW = 200000
DOWNSAMPLE = 200     # → 1 kHz  (dt_ds = 0.001 s)
DT_DS = DT_RAW * DOWNSAMPLE   # 0.001 s
FS_DS = 1.0 / DT_DS            # 1000 Hz

# ==============================================================
# ユーティリティ関数 (参考 identify_tf.py 互換)
# ==============================================================
def smooth_signal(sig, cutoff_freq, fs, order=2):
    nyq = 0.5 * fs
    norm_cut = cutoff_freq / nyq
    if norm_cut >= 1.0:
        return sig
    b, a = butter(order, norm_cut, btype='low', analog=False)
    return filtfilt(b, a, sig)


def extract_pwm_pulse_width(pwm_signal, time, dt):
    """
    PWM電圧波形からパルス幅 (ms) を全サンプルについて復元する。
    参考: identify_tf.py の extract_pwm_pulse_width と同一ロジック。
    自動的に信号の反転を検知して対応する。
    """
    # 閾値自動検出: 正常なら 0~5V、反転なら -5~0V
    sig_max = np.max(pwm_signal)
    sig_min = np.min(pwm_signal)

    # PWM信号が反転している場合（差動接続が逆の場合）
    if sig_max < 1.0 and sig_min < -1.0:
        print("    PWM signal is inverted (negative). Negating...")
        pwm_signal = -pwm_signal
        sig_max = np.max(pwm_signal)
        sig_min = np.min(pwm_signal)

    threshold = (sig_max + sig_min) / 2.0
    if threshold < 0.5:
        threshold = 2.5

    is_high = pwm_signal > threshold
    edges = np.diff(is_high.astype(int))
    rising_edges = np.where(edges == 1)[0]
    falling_edges = np.where(edges == -1)[0]

    if len(rising_edges) == 0 or len(falling_edges) == 0:
        return np.zeros_like(pwm_signal)

    # エッジ対をそろえる
    if falling_edges[0] < rising_edges[0]:
        falling_edges = falling_edges[1:]
    if len(rising_edges) == 0 or len(falling_edges) == 0:
        return np.zeros_like(pwm_signal)
    if rising_edges[-1] > falling_edges[-1]:
        rising_edges = rising_edges[:-1]
    min_len = min(len(rising_edges), len(falling_edges))
    rising_edges = rising_edges[:min_len]
    falling_edges = falling_edges[:min_len]

    pulse_widths = (time[falling_edges] - time[rising_edges]) * 1000  # ms

    target_pw = np.zeros_like(pwm_signal)
    pw_idx = 0
    for i in range(len(target_pw)):
        if pw_idx < len(rising_edges) - 1 and i >= rising_edges[pw_idx + 1]:
            pw_idx += 1
        if pw_idx < len(pulse_widths):
            target_pw[i] = pulse_widths[pw_idx]
    # 最初のパルス前を埋める
    if len(pulse_widths) > 0 and len(rising_edges) > 0 and target_pw[0] == 0:
        target_pw[:rising_edges[0]] = pulse_widths[0]
    return target_pw


# ==============================================================
# データ読み込み (200kHz → PWM抽出 → ダウンサンプリング)
# ==============================================================
def load_data(filepath, noise_offset=0.0, motor_sign=1.0):
    """
    CSVを読み込み、PWMパルス幅を200kHzフルデータから抽出し、
    1kHzにダウンサンプリングしたDataFrameを返す。

    列の対応（ユーザ指示の通り）:
      Fx (C1) = PWM信号電圧
      Fy (C2) = ポテンショメータ電圧
      Fz (C3) = DCモータ差分電圧
    """
    print(f"  Loading {Path(filepath).name} ...")

    # チャンク読み込みで、PWMは200kHzフルで処理
    chunksize = 2000000
    pwm_chunks = []
    pot_chunks = []
    motor_chunks = []
    time_chunks = []

    for chunk in pd.read_csv(filepath, comment='#',
                             names=['Time', 'Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz'],
                             usecols=[0, 1, 2, 3],
                             chunksize=chunksize):
        pwm_chunks.append(chunk['Fx'].values)     # PWM (Fx)
        pot_chunks.append(chunk['Fy'].values)      # Pot (Fy)
        motor_chunks.append(chunk['Fz'].values)    # Motor (Fz)
        time_chunks.append(chunk['Time'].values)

    pwm_full = np.concatenate(pwm_chunks)
    pot_full = np.concatenate(pot_chunks)
    motor_full = np.concatenate(motor_chunks)
    time_full = np.concatenate(time_chunks)

    # PWM パルス幅を 200kHz フルデータから抽出
    print(f"    Extracting PWM pulse width at 200kHz ({len(pwm_full)} samples)...")
    pw_full = extract_pwm_pulse_width(pwm_full, time_full, DT_RAW)

    # ダウンサンプリング → 1kHz
    pw_ds = pw_full[::DOWNSAMPLE]
    time_ds = time_full[::DOWNSAMPLE]
    pot_ds = pot_full[::DOWNSAMPLE]
    motor_ds = motor_full[::DOWNSAMPLE]

    # スムージング（参考コードと同じ: cutoff=50Hz, fs=FS_DS=1kHz）
    pot_smooth = smooth_signal(pot_ds, cutoff_freq=50, fs=FS_DS)
    motor_smooth = smooth_signal(motor_ds, cutoff_freq=50, fs=FS_DS)

    # ノイズオフセット除去 & 極性補正
    motor_smooth = motor_sign * (motor_smooth - noise_offset)

    # Target Pot を公式仕様から計算
    # 公式仕様: 0.5ms → 0°, 2.4ms → 180° → angle = 94.7368*pw - 47.3684
    # ここでは Pot 電圧空間で作業するので、Pot の定常対応を使う
    # (後でキャリブレーションする)

    df = pd.DataFrame({
        'Time': time_ds,
        'Pulse_Width_ms': pw_ds,
        'Pot_Smooth': pot_smooth,
        'Motor_Smooth': motor_smooth,
    })

    del pwm_full, pot_full, motor_full, pw_full
    return df


def get_sorted_csvs(folder):
    """フォルダ内のCSVファイルをソート済みリストで返す"""
    csvs = sorted(glob.glob(os.path.join(folder, "*.csv")))
    return csvs


# ==============================================================
# キャリブレーション: PulseWidth → Target Pot
# ==============================================================
def calibrate_pw_to_pot(df_30deg):
    """
    30度刻みデータの定常状態から PulseWidth(ms) → Pot(V) の線形対応を推定。
    参考コードの CALIB_COEF / CALIB_INTERCEPT に相当。
    
    DS3225/DS3235等では servo.write(0) (PW≈0.54ms) で正しい角度に到達
    しないことがあるため、非単調なペアを外れ値として除外する。
    """
    pw = df_30deg['Pulse_Width_ms'].values
    pot = df_30deg['Pot_Smooth'].values

    # PWMの有効範囲のユニーク値を探す
    pw_rounded = np.round(pw, 2)
    unique_pws = np.unique(pw_rounded)
    valid_pws = unique_pws[(unique_pws >= 0.3) & (unique_pws <= 2.6)]

    if len(valid_pws) < 2:
        print("    Warning: Could not find valid PWM values for calibration.")
        pw_valid = pw[pw > 0.1]
        if len(pw_valid) < 2:
            pw_valid = pw[pw > 0.01]
        if len(pw_valid) < 2:
            pot_min = np.percentile(pot, 1)
            pot_max = np.percentile(pot, 99)
            return 1.0, pot_min
        pw_min = np.percentile(pw_valid, 5)
        pw_max = np.percentile(pw_valid, 95)
        pot_min = np.percentile(pot, 1)
        pot_max = np.percentile(pot, 99)
        coef = (pot_max - pot_min) / (pw_max - pw_min + 1e-9)
        intercept = pot_min - coef * pw_min
        return coef, intercept

    # 各PW値について定常期間のPotの中央値を取得
    pw_vals = []
    pot_vals = []
    for p in valid_pws:
        mask = np.abs(pw_rounded - p) < 0.02
        if np.sum(mask) > 50:
            indices = np.where(mask)[0]
            gaps = np.diff(indices)
            segments = np.split(indices, np.where(gaps > 10)[0] + 1)
            for seg in segments:
                if len(seg) > 200:
                    steady = seg[len(seg) // 2:]
                    pw_vals.append(p)
                    pot_vals.append(np.median(pot[steady]))
                    break  # 最初の安定区間のみ使用

    if len(pw_vals) < 2:
        pw_valid = pw[pw > 0.1]
        if len(pw_valid) < 2:
            pw_valid = pw[pw > 0.01]
        if len(pw_valid) < 2:
            pot_min = np.percentile(pot, 1)
            pot_max = np.percentile(pot, 99)
            return 1.0, pot_min
        pw_min = np.percentile(pw_valid, 5)
        pw_max = np.percentile(pw_valid, 95)
        pot_min = np.percentile(pot, 1)
        pot_max = np.percentile(pot, 99)
        coef = (pot_max - pot_min) / (pw_max - pw_min + 1e-9)
        intercept = pot_min - coef * pw_min
        return coef, intercept

    pw_vals = np.array(pw_vals)
    pot_vals = np.array(pot_vals)

    # --- 外れ値検出 & 除去 ---
    # 重複PW値をユニーク化する
    unique_pw_set = sorted(set(pw_vals))
    pw_unique = []
    pot_unique = []
    for up in unique_pw_set:
        idx = pw_vals == up
        pw_unique.append(up)
        pot_unique.append(np.median(pot_vals[idx]))
    pw_unique = np.array(pw_unique)
    pot_unique = np.array(pot_unique)

    if len(pw_unique) >= 3:
        # 全点でフィットして残差が大きいものを除外
        A_all = np.vstack([pw_unique, np.ones(len(pw_unique))]).T
        res_all = np.linalg.lstsq(A_all, pot_unique, rcond=None)
        coef_all, int_all = res_all[0]
        pred = coef_all * pw_unique + int_all
        residuals = np.abs(pot_unique - pred)
        median_res = np.median(residuals)
        mad = np.median(np.abs(residuals - median_res))
        threshold = median_res + 3 * max(mad, 0.05)

        inlier_mask = residuals < threshold
        # 最大PW付近の点は信頼度が高いので必ず含める
        max_pw_idx = np.argmax(pw_unique)
        inlier_mask[max_pw_idx] = True
        if len(pw_unique) > 2:
            sorted_idx = np.argsort(pw_unique)
            inlier_mask[sorted_idx[-2]] = True

        n_removed = np.sum(~inlier_mask)
        if n_removed > 0:
            print(f"    Removed {n_removed} outlier calibration points:")
            for i in range(len(pw_unique)):
                if not inlier_mask[i]:
                    print(f"      PW={pw_unique[i]:.2f}ms -> "
                          f"Pot={pot_unique[i]:.3f}V "
                          f"(residual={residuals[i]:.3f}V)")

        pw_fit = pw_unique[inlier_mask]
        pot_fit = pot_unique[inlier_mask]
    else:
        pw_fit = pw_unique
        pot_fit = pot_unique

    if len(pw_fit) < 2:
        pw_fit = pw_unique
        pot_fit = pot_unique

    A = np.vstack([pw_fit, np.ones(len(pw_fit))]).T
    result = np.linalg.lstsq(A, pot_fit, rcond=None)
    coef, intercept = result[0]

    pred = coef * pw_fit + intercept
    rmse = np.sqrt(np.mean((pot_fit - pred) ** 2))
    print(f"    Calibration: Pot = {coef:.4f} * PW(ms) + {intercept:.4f}")
    print(f"    Fit RMSE: {rmse:.4f} V ({len(pw_fit)} points)")
    return coef, intercept



# ==============================================================
# 角度変換
# ==============================================================
def compute_angle_transform(df_30deg):
    """Pot → Angle の変換係数を計算 (参考コードと同じ手法)"""
    pot = df_30deg['Pot_Smooth'].values
    pot_min = np.percentile(pot, 1)
    pot_max = np.percentile(pot, 99)
    coef_angle = 180.0 / (pot_max - pot_min)
    int_angle = -coef_angle * pot_min
    return coef_angle, int_angle, pot_min, pot_max


# ==============================================================
# 遅延時間推定 (参考コード互換)
# ==============================================================
def estimate_delay(df, coef_angle, int_angle, dt_ds=0.001):
    """Target_Angle のステップ変化に対するモータ電圧の反応遅延を推定"""
    ta = df['Pot_Smooth'].values * coef_angle + int_angle
    target_pot = df['Target_Pot'].values
    target_angle = target_pot * coef_angle + int_angle
    ta_diff = np.diff(target_angle)
    step_indices = np.where(np.abs(ta_diff) > 10)[0]

    delays = []
    for s_idx in step_indices:
        if s_idx + 200 >= len(df) or s_idx < 50:
            continue
        m_volt = df['Motor_Smooth'].iloc[s_idx:s_idx + 200].values
        baseline = np.mean(df['Motor_Smooth'].iloc[max(0, s_idx - 50):s_idx].values)
        deviation = np.abs(m_volt - baseline)
        react = np.where(deviation > 0.5)[0]
        if len(react) > 0:
            d = react[0] * dt_ds
            if 0.001 < d < 0.1:
                delays.append(d)

    if len(delays) > 0:
        return np.median(delays)
    return 0.007  # デフォルト


# ==============================================================
# 極性自動判定
# ==============================================================
def detect_motor_sign(filepath, noise_offset=0.0):
    """
    ポテンショメータの微分とモータ電圧の相関から極性を自動判定。
    正の相関 → motor_sign = +1
    負の相関 → motor_sign = -1 (逆接続)
    """
    df = pd.read_csv(filepath, comment='#',
                     names=['Time', 'Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz'],
                     usecols=[0, 2, 3], nrows=1000000)
    pot = df['Fy'].values[::DOWNSAMPLE]
    motor = df['Fz'].values[::DOWNSAMPLE] - noise_offset

    # スムージングしてから
    pot_s = smooth_signal(pot, cutoff_freq=50, fs=FS_DS)
    motor_s = smooth_signal(motor, cutoff_freq=50, fs=FS_DS)

    dpot = np.diff(pot_s)
    active = np.abs(dpot) > 0.001  # 動いている部分
    if np.sum(active) < 10:
        return 1.0

    corr = np.corrcoef(dpot[active], motor_s[:-1][active])[0, 1]
    print(f"  Motor-Pot correlation = {corr:.3f}")
    if corr < -0.2:
        return -1.0
    return 1.0


# ==============================================================
# 線形伝達関数同定 (参考 identify_tf.py 完全互換)
# ==============================================================
def identify_transfer_function(time, input_signal, output_signal,
                               order=2, initial_delay=0.007):
    """
    2次系モデル G(s) = K*wn²/(s² + 2ζwn·s + wn²) * e^(-Ls)
    """
    dt = DT_DS

    def simulate_tf(params):
        K, wn, zeta, delay = params
        sys = ([K * wn**2], [1, 2 * zeta * wn, wn**2])
        delay_steps = int(delay / dt)
        if delay_steps > 0:
            di = np.pad(input_signal[:-delay_steps], (delay_steps, 0),
                        'constant', constant_values=input_signal[0])
        else:
            di = input_signal
        T_uniform = np.arange(len(time)) * dt
        _, y_sim, _ = lsim(sys, U=di, T=T_uniform)
        return y_sim - output_signal

    p0 = [1.0, 20.0, 0.7, initial_delay]
    bounds = ([0.1, 1.0, 0.1, 0.0], [10.0, 200.0, 3.0, 0.2])
    res = least_squares(simulate_tf, p0, bounds=bounds, method='trf')
    K, wn, zeta, delay = res.x
    return ([K * wn**2], [1, 2 * zeta * wn, wn**2]), delay, res.x


# ==============================================================
# RK4 非線形閉ループシミュレーション (参考 simulate_full_system.py 互換)
# ==============================================================
def simulate_cl_rk4(t, target_pot, kv, tm, p_gain, ki, kd, deadband,
                    v_max, init_pot, coef_angle, int_angle, delay_s=0.007):
    """
    RK4法による非線形閉ループシミュレーション。
    target_pot: ポテンショメータ目標電圧 (絶対値)
    init_pot:   初期ポテンショメータ電圧
    動作空間は「角度 (deg)」で行い、出力も角度で返す。
    """
    dt = t[1] - t[0]
    N = len(t)
    delay_steps = int(delay_s / dt)
    v_buffer = np.zeros(delay_steps + 1)

    init_angle = init_pot * coef_angle + int_angle
    x1 = init_angle  # 角度
    x2 = 0.0         # 角速度
    integral_e = 0.0
    prev_e_active = 0.0

    y_angle = np.zeros(N)
    v_out = np.zeros(N)

    for i in range(N):
        y_angle[i] = x1
        # フィードバック: 角度 → Pot電圧
        current_pot = (x1 - int_angle) / coef_angle
        e = target_pot[i] - current_pot  # Pot電圧空間での偏差

        if e > deadband:
            e_active = e - deadband
        elif e < -deadband:
            e_active = e + deadband
        else:
            e_active = 0.0

        integral_e += e_active * dt
        deriv_e = (e_active - prev_e_active) / dt
        prev_e_active = e_active
        v_req = p_gain * e_active + ki * integral_e + kd * deriv_e
        v_actual = np.clip(v_req, -v_max, v_max)
        v_out[i] = v_actual

        # 遅延バッファ
        v_delayed = v_buffer[0]
        v_buffer[:-1] = v_buffer[1:]
        v_buffer[-1] = v_actual

        # RK4 プラント: dx1/dt = x2, dx2/dt = -(1/Tm)*x2 + (Kv/Tm)*v
        def f(x1_, x2_):
            return x2_, -(1.0 / tm) * x2_ + (kv / tm) * v_delayed

        k1a, k1b = f(x1, x2)
        k2a, k2b = f(x1 + 0.5 * dt * k1a, x2 + 0.5 * dt * k1b)
        k3a, k3b = f(x1 + 0.5 * dt * k2a, x2 + 0.5 * dt * k2b)
        k4a, k4b = f(x1 + dt * k3a, x2 + dt * k3b)
        x1 += dt / 6 * (k1a + 2 * k2a + 2 * k3a + k4a)
        x2 += dt / 6 * (k1b + 2 * k2b + 2 * k3b + k4b)

        # 物理的な限界（角度が発散しないように）
        if x1 > 250:
            x1 = 250
        if x1 < -70:
            x1 = -70

    return y_angle, v_out


# ==============================================================
# 非線形パラメータ最適化 (2段階: Global + Local)
# ==============================================================
def _estimate_initial_params(segments):
    """
    実データから非線形モデルのパラメータ初期推定値を算出する。
    各モーターの特性に応じた初期値を自動選定。
    """
    # モータ電圧の最大値からVmaxを推定
    all_motor_abs = []
    for seg in segments:
        all_motor_abs.append(np.abs(seg['motor']))
    all_motor = np.concatenate(all_motor_abs)
    vmax_est = np.percentile(all_motor, 98)
    if vmax_est < 1.0:
        vmax_est = 4.0

    # ステップ応答の立ち上がり時間からTmを大まかに推定
    tm_est = 0.03  # デフォルト
    for seg in segments:
        aa = seg['actual_angle']
        ta = seg['target_angle']
        diff_ta = np.diff(ta)
        steps = np.where(np.abs(diff_ta) > 5)[0]
        if len(steps) > 0:
            si = steps[0]
            if si + 50 < len(aa):
                step_mag = abs(ta[min(si + 100, len(ta) - 1)] - ta[si])
                if step_mag > 1:
                    # 63%到達時間の概算
                    target_val = aa[si] + 0.63 * (ta[min(si + 100, len(ta) - 1)] - aa[si])
                    post = aa[si:min(si + 200, len(aa))]
                    reached = np.where(
                        (np.abs(post - target_val) < abs(step_mag) * 0.1)
                    )[0]
                    if len(reached) > 0:
                        tm_est = reached[0] * 0.001
                        tm_est = np.clip(tm_est, 0.005, 0.2)

    print(f"    Data-driven estimates: Vmax~{vmax_est:.1f}V, Tm~{tm_est*1000:.1f}ms")
    return vmax_est, tm_est


def optimize_nonlinear(segments, coef_angle, int_angle, delay_s=0.007):
    """
    複数のセグメントに対して非線形モデルのパラメータを同時最適化。
    2段階アプローチ:
      1. differential_evolution による大域的探索
      2. least_squares による局所精密化
    最適化変数: [Kv, Tm, Kp, Ki, Kd, Vmax]
    """
    from scipy.optimize import differential_evolution

    vmax_est, tm_est = _estimate_initial_params(segments)

    def cost_residuals(params):
        """least_squares 用: 残差ベクトルを返す"""
        kv, tm, kp, ki, kd, vmax = params
        if tm < 0.001 or vmax < 0.5:
            return np.ones(5000) * 1e5

        total_err = []
        for seg in segments:
            t = seg['t']
            target_pot = seg['target_pot']
            actual_angle = seg['actual_angle']

            y_sim, _ = simulate_cl_rk4(
                t, target_pot, kv, tm, kp, ki, kd, 0.0, abs(vmax),
                target_pot[0],  # init_pot
                coef_angle, int_angle, delay_s
            )
            y_sim_shifted = y_sim - y_sim[0]
            actual_shifted = actual_angle - actual_angle[0]
            total_err.append(y_sim_shifted - actual_shifted)

        return np.concatenate(total_err)

    def cost_scalar(params):
        """differential_evolution 用: スカラーコスト"""
        r = cost_residuals(params)
        return np.sum(r**2)

    # --- Stage 1: 多点初期値での局所最適化 ---
    # 異なる初期値で複数回 least_squares を回し、最良解を選ぶ
    bounds_ls = (
        [-1000.0, 0.002, -100.0, -30.0, -2.0,  max(vmax_est * 0.5, 1.0)],
        [1000.0,  1.0,    100.0,  30.0,  2.0,  min(vmax_est * 2.0, 12.0)]
    )
    bounds_de = list(zip(bounds_ls[0], bounds_ls[1]))

    # 初期値候補: SG90寄り、中型モータ寄り、大型モータ寄り
    initial_guesses = [
        # SG90的 (参考プロジェクトの最適解に近い)
        [-105.0, 0.028, -9.6,  0.84, 0.006, min(vmax_est, 5.0)],
        # 大型サーボ (低ゲイン、大時定数)
        [-50.0,  0.08,  -5.0,  1.0,  0.01,  vmax_est],
        # 中型サーボ
        [-150.0, 0.02,  -15.0, 2.0,  0.1,   vmax_est],
        # 超高ゲイン
        [-300.0, 0.05,  -3.0,  5.0,  0.05,  vmax_est],
        # 低ゲイン・高Kp
        [-80.0,  0.1,   -20.0, 0.5,  0.02,  vmax_est * 0.8],
    ]

    print(f"  Stage 1: Multi-start local optimization ({len(initial_guesses)} starts)...")
    best_cost = np.inf
    best_params = None

    for i, p0 in enumerate(initial_guesses):
        # bounds にクリップ
        p0_clipped = [np.clip(p0[j], bounds_ls[0][j] * 0.99, bounds_ls[1][j] * 0.99)
                      for j in range(6)]
        try:
            res = least_squares(cost_residuals, p0_clipped, bounds=bounds_ls,
                                method='trf', max_nfev=300, verbose=0)
            if res.cost < best_cost:
                best_cost = res.cost
                best_params = res.x.copy()
                print(f"    Start {i+1}: cost={res.cost:.1f} (best so far)")
            else:
                print(f"    Start {i+1}: cost={res.cost:.1f}")
        except Exception as e:
            print(f"    Start {i+1}: failed ({e})")

    # --- Stage 2: differential_evolution による大域探索 ---
    print("  Stage 2: Global optimization (differential evolution)...")
    try:
        res_de = differential_evolution(
            cost_scalar, bounds_de,
            maxiter=200, tol=1e-6, seed=42,
            popsize=15, mutation=(0.5, 1.5), recombination=0.7,
            polish=False,  # 後で自前で局所最適化する
        )
        print(f"    DE cost: {res_de.fun:.1f}")
        if res_de.fun < best_cost:
            best_cost = res_de.fun
            best_params = res_de.x.copy()
            print("    DE found better solution!")
    except Exception as e:
        print(f"    DE failed: {e}")

    if best_params is None:
        print("  WARNING: All optimizations failed. Using fallback defaults.")
        return np.array([-105.0, 0.028, -9.6, 0.84, 0.006, 4.5])

    # --- Stage 3: 最良解を出発点にした精密局所最適化 ---
    print("  Stage 3: Refining best solution...")
    res_final = least_squares(cost_residuals, best_params, bounds=bounds_ls,
                              method='trf', max_nfev=2000, verbose=1)
    print(f"  Final optimization cost: {res_final.cost:.2f}")
    return res_final.x


# ==============================================================
# セグメント切り出し (参考 identify_tf.py / simulate_full_system.py 互換)
# ==============================================================
def extract_segments(df_30deg, df_rand, df_ramp, coef_angle, int_angle):
    """
    各データからシミュレーション用のセグメントを切り出す。
    returns: dict with keys '30deg', '180deg', 'random', 'ramp'
    """
    segs = {}

    # ---- 30度刻みデータ ----
    ta = df_30deg['Target_Pot'].values * coef_angle + int_angle
    ta_diff = np.diff(ta)

    # 30度ステップの位置
    step_indices = np.where(np.abs(ta_diff) > 10)[0]
    if len(step_indices) >= 3:
        # 30度ステップ (参考コードの step_indices[2] と同等)
        si = step_indices[2]
        w = slice(max(0, si - 100), min(len(df_30deg), si + 1000))
        segs['30deg'] = _make_seg(df_30deg, w, coef_angle, int_angle)
    else:
        print("  Warning: Could not find 30-deg steps in 30度刻み data")

    # 180度ステップ (30度刻みデータの最後180→0の遷移)
    huge_steps = np.where(np.abs(ta_diff) > 100)[0]
    if len(huge_steps) > 0:
        si180 = huge_steps[0]
        s180 = max(si180 - 100, 0)
        e180 = min(si180 + 1500, len(df_30deg))
        w180 = slice(s180, e180)
        segs['180deg'] = _make_seg(df_30deg, w180, coef_angle, int_angle)
    else:
        print("  Warning: Could not find 180-deg step in 30度刻み data")

    # ---- ランダムデータ ----
    if df_rand is not None:
        ta_r = df_rand['Target_Pot'].values * coef_angle + int_angle
        ta_r_diff = np.diff(ta_r)
        idx_max = np.argmax(np.abs(ta_r_diff))
        sr = max(idx_max - 100, 0)
        er = min(idx_max + 1500, len(df_rand))
        segs['random'] = _make_seg(df_rand, slice(sr, er), coef_angle, int_angle)

    # ---- 山 (ランプ) データ ----
    if df_ramp is not None:
        segs['ramp'] = _make_seg(df_ramp, slice(0, 3000), coef_angle, int_angle)

    return segs


def _make_seg(df, window, coef_angle, int_angle):
    t = df['Time'].iloc[window].values.copy()
    t -= t[0]
    target_pot = df['Target_Pot'].iloc[window].values.copy()
    pot_smooth = df['Pot_Smooth'].iloc[window].values.copy()
    motor = df['Motor_Smooth'].iloc[window].values.copy()

    actual_angle = pot_smooth * coef_angle + int_angle
    target_angle = target_pot * coef_angle + int_angle

    return {
        't': t,
        'target_pot': target_pot,
        'pot': pot_smooth,
        'motor': motor,
        'actual_angle': actual_angle,
        'target_angle': target_angle,
    }


# ==============================================================
# メイン
# ==============================================================
def main():
    parser = argparse.ArgumentParser(description="Servo Motor Parameter Identification v2")
    parser.add_argument('motor_folder', type=str,
                        help="Motor directory name (e.g. sg90再調査)")
    args = parser.parse_args()

    base_dir = Path('/home/hoshina/Desktop/サーボモータパラメータ同定')
    motor_dir = base_dir / args.motor_folder
    out_dir = base_dir / "results"
    out_dir.mkdir(exist_ok=True)

    print(f"=== Identifying: {args.motor_folder} ===")

    # --- ノイズオフセット (信号なし) ---
    noise_dir = motor_dir / '信号なし'
    noise_offset = 0.0
    if noise_dir.exists():
        csvs = get_sorted_csvs(str(noise_dir))
        if csvs:
            print("  Loading noise data (信号なし)...")
            df_noise = pd.read_csv(csvs[0], comment='#',
                                   names=['Time', 'Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz'],
                                   usecols=[3], nrows=2000000)
            noise_offset = df_noise['Fz'].mean()
            print(f"  Motor noise offset = {noise_offset:.6f} V")

    # --- 極性判定 ---
    csvs_30 = get_sorted_csvs(str(motor_dir / '30度刻み'))
    motor_sign = detect_motor_sign(csvs_30[0], noise_offset) if csvs_30 else 1.0
    print(f"  Motor sign = {motor_sign:+.0f}")

    # --- 30度刻みデータ読み込み ---
    print("\n--- Loading 30度刻み data ---")
    df_30deg = load_data(csvs_30[0], noise_offset, motor_sign)

    # --- キャリブレーション ---
    print("\n--- Calibration ---")
    calib_coef, calib_intercept = calibrate_pw_to_pot(df_30deg)
    df_30deg['Target_Pot'] = df_30deg['Pulse_Width_ms'] * calib_coef + calib_intercept

    # --- 角度変換 ---
    coef_angle, int_angle, pot_min, pot_max = compute_angle_transform(df_30deg)
    print(f"  Angle = {coef_angle:.4f} * Pot + {int_angle:.4f}")
    print(f"  Pot range: [{pot_min:.4f}, {pot_max:.4f}]")

    # --- ランダム/山 データ読み込み ---
    csvs_rand = get_sorted_csvs(str(motor_dir / 'ランダム'))
    csvs_ramp = get_sorted_csvs(str(motor_dir / '山'))

    df_rand = None
    if csvs_rand:
        print("\n--- Loading ランダム data ---")
        df_rand = load_data(csvs_rand[0], noise_offset, motor_sign)
        df_rand['Target_Pot'] = df_rand['Pulse_Width_ms'] * calib_coef + calib_intercept

    df_ramp = None
    if csvs_ramp:
        print("\n--- Loading 山 data ---")
        df_ramp = load_data(csvs_ramp[0], noise_offset, motor_sign)
        df_ramp['Target_Pot'] = df_ramp['Pulse_Width_ms'] * calib_coef + calib_intercept

    # --- 遅延推定 ---
    delay_s = estimate_delay(df_30deg, coef_angle, int_angle)
    print(f"\n  Estimated delay: {delay_s * 1000:.1f} ms")

    # --- セグメント切り出し ---
    print("\n--- Extracting segments ---")
    segs = extract_segments(df_30deg, df_rand, df_ramp, coef_angle, int_angle)
    print(f"  Available segments: {list(segs.keys())}")

    # --- 線形伝達関数同定 (30度ステップから) ---
    print("\n--- Linear TF Identification (from 30-deg step) ---")
    if '30deg' in segs:
        seg30 = segs['30deg']
        u_30 = seg30['target_angle'].copy()
        y_30 = seg30['actual_angle'].copy()
        u_30 -= u_30[0]
        y_30 -= y_30[0]
        sys_30, d_30, param_30 = identify_transfer_function(
            seg30['t'], u_30, y_30, initial_delay=delay_s)
        print(f"  K={param_30[0]:.3f}, wn={param_30[1]:.1f}, "
              f"zeta={param_30[2]:.3f}, delay={d_30 * 1000:.1f}ms")
    else:
        print("  No 30-deg segment available. Skipping linear TF.")
        param_30 = [1.0, 20.0, 0.7, 0.007]
        d_30 = 0.007

    # --- 非線形パラメータ最適化 ---
    print("\n--- Nonlinear Model Optimization ---")
    opt_segs = []
    for key in ['30deg', '180deg', 'ramp']:
        if key in segs:
            opt_segs.append(segs[key])

    if len(opt_segs) > 0:
        opt_params = optimize_nonlinear(opt_segs, coef_angle, int_angle, delay_s)
        opt_kv, opt_tm, opt_kp, opt_ki, opt_kd, opt_vmax = opt_params
        opt_vmax = abs(opt_vmax)
    else:
        print("  Warning: No segments for nonlinear optimization. Using defaults.")
        opt_kv, opt_tm, opt_kp, opt_ki, opt_kd, opt_vmax = -105, 0.028, -9.6, 0.84, 0.006, 4.5

    print(f"  Kv={opt_kv:.2f}, Tm={opt_tm:.4f}, Kp={opt_kp:.2f}, "
          f"Ki={opt_ki:.2f}, Kd={opt_kd:.4f}, Vmax={opt_vmax:.2f}")

    # --- 結果保存 ---
    params = {
        'motor': args.motor_folder,
        'linear': {
            'K': float(param_30[0]), 'wn': float(param_30[1]),
            'zeta': float(param_30[2]), 'delay': float(d_30)
        },
        'nonlinear': {
            'Kv': float(opt_kv), 'Tm': float(opt_tm),
            'Kp': float(opt_kp), 'Ki': float(opt_ki), 'Kd': float(opt_kd),
            'Vmax': float(opt_vmax), 'Deadband': 0.0,
            'delay': float(delay_s),
        },
        'calibration': {
            'calib_coef': float(calib_coef),
            'calib_intercept': float(calib_intercept),
            'coef_angle': float(coef_angle),
            'int_angle': float(int_angle),
            'pot_min': float(pot_min),
            'pot_max': float(pot_max),
        },
        'motor_sign': float(motor_sign),
        'noise_offset': float(noise_offset),
    }

    json_path = out_dir / f"{args.motor_folder}_params.json"
    with open(json_path, 'w') as f:
        json.dump(params, f, indent=4, ensure_ascii=False)
    print(f"\n  Saved parameters to {json_path}")

    # セグメントデータを npz で保存
    save_dict = {}
    for key, seg in segs.items():
        for var in ['t', 'target_pot', 'pot', 'motor', 'actual_angle', 'target_angle']:
            save_dict[f"{key}_{var}"] = seg[var]

    npz_path = out_dir / f"{args.motor_folder}_data.npz"
    np.savez_compressed(str(npz_path), **save_dict)
    print(f"  Saved segment data to {npz_path}")
    print("\n=== Done ===")


if __name__ == "__main__":
    main()
