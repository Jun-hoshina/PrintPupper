"""
交差検証プロットスクリプト (v2)
参考: cross_validation_tf.png のフォーマットに準拠。
2行 × 4列: [30deg, 180deg, Random, Ramp] × [角度予測, モーター電圧]

使い方:
  python plot_cross_validation.py <モーターフォルダ名> [--unit deg|norm|voltage]
"""
import os
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import lsim


# ==============================================================
# シミュレーション関数 (identify_motor.py と同一)
# ==============================================================
def run_linear_sim(sys_params, time, input_signal, dt_ds=0.001):
    K, wn, zeta, delay = (sys_params['K'], sys_params['wn'],
                          sys_params['zeta'], sys_params['delay'])
    sys = ([K * wn**2], [1, 2 * zeta * wn, wn**2])
    delay_steps = int(delay / dt_ds)
    if delay_steps > 0 and delay_steps < len(input_signal):
        di = np.pad(input_signal[:-delay_steps], (delay_steps, 0),
                    'constant', constant_values=input_signal[0])
    else:
        di = input_signal
    T_uniform = np.arange(len(time)) * dt_ds
    _, y_sim, _ = lsim(sys, U=di, T=T_uniform)
    return y_sim


def simulate_cl_rk4(t, target_pot, kv, tm, p_gain, ki, kd, deadband,
                    v_max, init_pot, coef_angle, int_angle, delay_s=0.007):
    dt = t[1] - t[0]
    N = len(t)
    delay_steps = int(delay_s / dt)
    v_buffer = np.zeros(delay_steps + 1)

    init_angle = init_pot * coef_angle + int_angle
    x1 = init_angle
    x2 = 0.0
    integral_e = 0.0
    prev_e_active = 0.0

    y_angle = np.zeros(N)
    v_out = np.zeros(N)

    for i in range(N):
        y_angle[i] = x1
        current_pot = (x1 - int_angle) / coef_angle
        e = target_pot[i] - current_pot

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

        v_delayed = v_buffer[0]
        v_buffer[:-1] = v_buffer[1:]
        v_buffer[-1] = v_actual

        def f(x1_, x2_):
            return x2_, -(1.0 / tm) * x2_ + (kv / tm) * v_delayed

        k1a, k1b = f(x1, x2)
        k2a, k2b = f(x1 + 0.5 * dt * k1a, x2 + 0.5 * dt * k1b)
        k3a, k3b = f(x1 + 0.5 * dt * k2a, x2 + 0.5 * dt * k2b)
        k4a, k4b = f(x1 + dt * k3a, x2 + dt * k3b)
        x1 += dt / 6 * (k1a + 2 * k2a + 2 * k3a + k4a)
        x2 += dt / 6 * (k1b + 2 * k2b + 2 * k3b + k4b)

        if x1 > 250:
            x1 = 250
        if x1 < -70:
            x1 = -70

    return y_angle, v_out


# ==============================================================
# メイン
# ==============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('motor_folder', type=str)
    parser.add_argument('--unit', type=str, choices=['voltage', 'norm', 'deg'],
                        default='deg',
                        help='Unit for y-axis (voltage=raw V, norm=0~1, deg=0~180)')
    args = parser.parse_args()

    base_dir = Path('/home/hoshina/Desktop/サーボモータパラメータ同定')
    res_dir = base_dir / 'results'

    json_path = res_dir / f"{args.motor_folder}_params.json"
    npz_path = res_dir / f"{args.motor_folder}_data.npz"
    out_path = res_dir / f"cross_validation_tf_{args.motor_folder}.png"

    if not json_path.exists() or not npz_path.exists():
        print("Data missing. Run identify_motor.py first.")
        return

    with open(json_path, 'r') as f:
        params = json.load(f)

    data = dict(np.load(str(npz_path)))
    lin_p = params['linear']
    nl_p = params['nonlinear']
    cal = params['calibration']
    coef_angle = cal['coef_angle']
    int_angle = cal['int_angle']
    pot_min, pot_max = cal['pot_min'], cal['pot_max']
    delay_s = nl_p.get('delay', 0.007)

    def transform(val_angle):
        """角度値をユーザ指定の単位に変換"""
        if args.unit == 'voltage':
            return (val_angle - int_angle) / coef_angle
        elif args.unit == 'norm':
            return val_angle / 180.0
        else:  # deg
            return val_angle

    unit_label = {'voltage': 'Pot (V)', 'norm': 'Normalized', 'deg': 'Angle (deg)'}[args.unit]
    dt_ds = 0.001

    # --- 4列のケース ---
    cases = ['30deg', '180deg', 'random', 'ramp']
    titles = ['30-deg Step\n(from 30度刻み)',
              '180-deg Step\n(from 30度刻み)',
              'Random Step\n(from ランダム)',
              'Ramp Input\n(from 山)']

    # 図のセットアップ: 2行 × 4列 (上段: 角度, 下段: モーター電圧)
    fig, axes = plt.subplots(2, 4, figsize=(20, 8))

    for i, case in enumerate(cases):
        ax_angle = axes[0, i]
        ax_motor = axes[1, i]

        # データの存在チェック
        key_t = f"{case}_t"
        if key_t not in data:
            ax_angle.text(0.5, 0.5, f'No data\n({case})',
                         ha='center', va='center', transform=ax_angle.transAxes)
            ax_motor.text(0.5, 0.5, f'No data\n({case})',
                         ha='center', va='center', transform=ax_motor.transAxes)
            continue

        t = data[f"{case}_t"]
        target_pot = data[f"{case}_target_pot"]
        pot = data[f"{case}_pot"]
        motor = data[f"{case}_motor"]
        actual_angle = data[f"{case}_actual_angle"]
        target_angle = data[f"{case}_target_angle"]

        # --- 線形モデルシミュレーション ---
        # 参考コードと同様: ゼロシフトして伝達関数を適用
        u_norm = target_angle - target_angle[0]
        y_lin = run_linear_sim(lin_p, t, u_norm, dt_ds)
        # 元のオフセットに戻す
        y_lin_abs = y_lin + actual_angle[0]

        # --- 非線形モデルシミュレーション (全区間RK4) ---
        y_nl, v_nl = simulate_cl_rk4(
            t, target_pot,
            nl_p['Kv'], nl_p['Tm'], nl_p['Kp'], nl_p['Ki'], nl_p['Kd'],
            nl_p['Deadband'], nl_p['Vmax'],
            target_pot[0], coef_angle, int_angle, delay_s
        )

        # --- MSE ---
        # ゼロシフトで比較
        y_actual_shifted = actual_angle - actual_angle[0]
        y_lin_shifted = y_lin
        y_nl_shifted = y_nl - y_nl[0]
        mse_lin = np.mean((y_lin_shifted - y_actual_shifted) ** 2)
        mse_nl = np.mean((y_nl_shifted - y_actual_shifted) ** 2)

        # --- 角度プロット (上段) ---
        # ゼロシフトで表示 (参考画像と同じ)
        ax_angle.plot(t, transform(target_angle - target_angle[0] + actual_angle[0]),
                      'k--', label='Target Input', alpha=0.7)
        ax_angle.plot(t, transform(actual_angle), 'b',
                      label='Actual Angle', linewidth=1.5)
        ax_angle.plot(t, transform(y_lin_abs),
                      'r--', label=f'Linear TF (MSE={mse_lin:.1f})', alpha=0.8)
        ax_angle.plot(t, transform(y_nl),
                      'g-', label=f'Nonlinear (MSE={mse_nl:.1f})', linewidth=1.5)
        ax_angle.set_title(titles[i])
        ax_angle.legend(fontsize=6, loc='best')
        ax_angle.set_ylabel(unit_label)

        # --- モーター電圧プロット (下段) ---
        ax_motor.plot(t, motor, 'b', label='Actual Motor V', alpha=0.5)
        ax_motor.plot(t, v_nl, 'g', label='Sim Motor V', alpha=0.8)
        ax_motor.axhline(nl_p['Vmax'], color='r', linestyle=':', alpha=0.4)
        ax_motor.axhline(-nl_p['Vmax'], color='r', linestyle=':', alpha=0.4)
        ax_motor.set_xlabel('Time (s)')
        ax_motor.set_ylabel('Voltage (V)')
        ax_motor.legend(fontsize=6, loc='best')

    plt.suptitle(f"Cross Validation: {args.motor_folder}", fontsize=14, y=0.99)
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150)
    print(f"Plot saved to {out_path}")


if __name__ == "__main__":
    main()
