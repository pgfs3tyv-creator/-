"""ノート 04 用の自作データ data/convection_hidden.npz を作る。
Lorenz (1963) の 3 モードから 2D Rayleigh–Bénard 対流の温度場 T と鉛直速度場 w を合成し、測定ノイズを加える。
（生成の式はノート 03・04 の make_synthetic_convection と同じ。パラメターは自分で選んだ値）
"""
import numpy as np
from pathlib import Path
from scipy.integrate import solve_ivp

# ---- 自分で決めたパラメター（答え合わせ用に控えておく） ----
PARAMS = dict(Pr=7.0, r=35.0, a=1 / np.sqrt(2), H=0.02, kappa=1.4e-7, dT=4.0)
NOISE, SEED = 0.03, 2026


def make_synthetic_convection(Pr, r, a, H, kappa, dT, T_cold=20.0, tau_end=45.0, dtau=0.02,
                              nx=48, nz=25, noise=0.02, x_shift=0.3, seed=0):
    rng = np.random.default_rng(seed)
    b = 4.0 / (1.0 + a**2)
    f = lambda tau, s: [Pr * (s[1] - s[0]), r * s[0] - s[1] - s[0] * s[2], s[0] * s[1] - b * s[2]]
    tau = np.arange(0.0, tau_end, dtau)
    sol = solve_ivp(f, (0, tau_end), [1.0, 1.0, r - 1.0], t_eval=tau, rtol=1e-9, atol=1e-9).y
    keep = tau >= 5.0
    Xl, Yl, Zl = sol[:, keep]
    t = (tau[keep] - tau[keep][0]) * H**2 / (np.pi**2 * (1 + a**2) * kappa)
    L = 2 * H / a
    x = np.linspace(0, L, nx, endpoint=False); z = np.linspace(0, H, nz)
    kx = np.pi * a / H
    Ra_c = np.pi**4 * (1 + a**2)**3 / a**2
    Ra = r * Ra_c
    cx = np.cos(kx * (x[None, :] - x_shift * L)); sz = np.sin(np.pi * z[:, None] / H)
    s2z = np.sin(2 * np.pi * z[:, None] / H)
    theta = dT * Ra_c / (np.pi * Ra) * (np.sqrt(2) * Yl[:, None, None] * (cx * sz)[None]
                                         - Zl[:, None, None] * s2z[None])
    w = kappa * (1 + a**2) / a * np.sqrt(2) * kx * Xl[:, None, None] * (cx * sz)[None]
    T_cond = T_cold + dT * (1 - z / H)
    T = T_cond[None, :, None] + theta
    T += noise * dT * rng.normal(size=T.shape)
    w += noise * np.abs(w).max() * rng.normal(size=w.shape)
    return dict(t=t, x=x, z=z, T=T.astype(np.float32), w=w.astype(np.float32),
                H=H, L=L, T_hot=T_cold + dT, T_cold=T_cold)


if __name__ == "__main__":
    D = make_synthetic_convection(**PARAMS, noise=NOISE, seed=SEED)
    Path("data").mkdir(exist_ok=True)
    np.savez("data/convection_hidden.npz", **D)
    print({k: (v.shape if hasattr(v, "shape") and v.shape else float(v)) for k, v in D.items()})
