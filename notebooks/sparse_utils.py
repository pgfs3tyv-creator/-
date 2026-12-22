"""演習ノート（exercises_0*.ipynb）で共通に使う関数。

各演習ノートの本体（01〜06）で定義されている関数を、演習で使い回せるように 1 か所にまとめたもの。
中身は元のノートの実装と同じで、演習で必要になった引数（キャビティの加熱方向など）だけを足している。
"""
from itertools import combinations_with_replacement

import numpy as np
from scipy.fft import dctn, idctn

from make_convection_data import make_synthetic_convection  # noqa: F401  ノート 04 と同じ生成方法


# ---------------------------------------------------------------- ノート 01
def soft_threshold(v, lam):
    return np.sign(v) * np.maximum(np.abs(v) - lam, 0.0)


def lasso_objective(A, y, x, lam):
    return 0.5 * np.sum((y - A @ x) ** 2) + lam * np.sum(np.abs(x))


def ista(A, y, lam, n_iter=500):
    L = np.linalg.norm(A, 2) ** 2
    x = np.zeros(A.shape[1]); hist = []
    for _ in range(n_iter):
        x = soft_threshold(x + A.T @ (y - A @ x) / L, lam / L)
        hist.append(lasso_objective(A, y, x, lam))
    return x, np.array(hist)


def fista(A, y, lam, n_iter=500):
    L = np.linalg.norm(A, 2) ** 2
    x = np.zeros(A.shape[1]); z = x.copy(); beta = 1.0; hist = []
    for _ in range(n_iter):
        x_new = soft_threshold(z + A.T @ (y - A @ z) / L, lam / L)
        beta_new = (1 + np.sqrt(1 + 4 * beta ** 2)) / 2
        z = x_new + (beta - 1) / beta_new * (x_new - x)
        x, beta = x_new, beta_new
        hist.append(lasso_objective(A, y, x, lam))
    return x, np.array(hist)


# ---------------------------------------------------------------- ノート 02・03・05
def stlsq(Theta, dX, threshold, n_iter=10, normalize=False):
    scale = np.linalg.norm(Theta, axis=0) if normalize else np.ones(Theta.shape[1])
    Th = Theta / scale
    Xi = np.linalg.lstsq(Th, dX, rcond=None)[0]
    for _ in range(n_iter):
        small = np.abs(Xi) < threshold
        Xi[small] = 0.0
        for k in range(dX.shape[1]):
            big = ~small[:, k]
            if big.any():
                Xi[big, k] = np.linalg.lstsq(Th[:, big], dX[:, k], rcond=None)[0]
    return Xi / scale[:, None]


def poly_library(Q, degree=2, names=None):
    """r 変数・degree 次までの多項式ライブラリ（定数項を含む）"""
    Q = np.atleast_2d(Q)
    r = Q.shape[1]
    names = names or [f"a{k+1}" for k in range(r)]
    cols, labels = [np.ones(Q.shape[0])], ["1"]
    for d in range(1, degree + 1):
        for idx in combinations_with_replacement(range(r), d):
            cols.append(np.prod(Q[:, idx], axis=1))
            labels.append("".join(names[i] if idx.count(i) == 1 else f"{names[i]}^{idx.count(i)}"
                                  for i in sorted(set(idx))))
    return np.column_stack(cols), labels


LORENZ_PATTERN = {(1, 0), (2, 0), (1, 1), (2, 1), (6, 1), (3, 2), (5, 2)}   # 2 次ライブラリでの 7 項


# ---------------------------------------------------------------- ノート 05・06（キャビティ）
def run_thermal_cavity(Re, Ri, Pr, n=48, t_end=12.0, save_every=0.05, U_lid=1.0,
                       heating="side", u_scale=None, perturb=0.0, seed=0):
    """ノート 05・06 の計算と同じ方法（スタガード格子・中心差分・オイラー法・DCT による圧力）。

    heating="side"  : 左壁 T=1、右壁 T=0、上下は断熱（ノート 05・06 と同じ）
    heating="bottom": 下壁 T=1、上壁 T=0、左右は断熱（Rayleigh–Bénard 型。演習 05-4 用）
    u_scale         : 時間刻みを決める速度の尺度（省略時は U_lid。蓋を止めるときは浮力速度などを与える）
    perturb         : 初期温度に加える乱れの大きさ（対称性を崩すため）
    """
    nu, kappa, gbeta = 1.0 / Re, 1.0 / (Re * Pr), Ri
    dx = dy = 1.0 / n
    us_ = U_lid if u_scale is None else u_scale
    dt = 0.2 * min(dx / us_, dx * dx / max(nu, kappa))
    u = np.zeros((n + 2, n + 1)); v = np.zeros((n + 1, n + 2)); T = np.zeros((n + 2, n + 2))
    T[1:-1, 1:-1] = 0.5
    if perturb:
        T[1:-1, 1:-1] += perturb * np.random.default_rng(seed).normal(size=(n, n))
    k = np.arange(n)
    lam = (2 * np.cos(np.pi * k / n) - 2) / dx**2
    LAM = lam[:, None] + lam[None, :]; LAM[0, 0] = 1.0

    def bc(u, v, T):
        u[0, :] = -u[1, :]; u[-1, :] = 2 * U_lid - u[-2, :]; u[:, 0] = 0.0; u[:, -1] = 0.0
        v[:, 0] = -v[:, 1]; v[:, -1] = -v[:, -2]; v[0, :] = 0.0; v[-1, :] = 0.0
        if heating == "side":
            T[:, 0] = 2 * 1.0 - T[:, 1]; T[:, -1] = 2 * 0.0 - T[:, -2]
            T[0, :] = T[1, :]; T[-1, :] = T[-2, :]
        else:
            T[0, :] = 2 * 1.0 - T[1, :]; T[-1, :] = 2 * 0.0 - T[-2, :]
            T[:, 0] = T[:, 1]; T[:, -1] = T[:, -2]

    bc(u, v, T)
    nsave = int(round(save_every / dt)); dt = save_every / nsave
    nsteps = int(round(t_end / dt))
    xc = (np.arange(n) + 0.5) * dx
    out_t, out_u, out_v, out_T = [], [], [], []
    for it in range(nsteps + 1):
        if it % nsave == 0:
            out_t.append(it * dt)
            out_u.append(0.5 * (u[1:-1, :-1] + u[1:-1, 1:]))
            out_v.append(0.5 * (v[:-1, 1:-1] + v[1:, 1:-1]))
            out_T.append(T[1:-1, 1:-1].copy())
        if it == nsteps:
            break
        uc = u[1:-1, 1:-1]
        ue = 0.5 * (u[1:-1, 1:-1] + u[1:-1, 2:]); uw = 0.5 * (u[1:-1, :-2] + u[1:-1, 1:-1])
        un = 0.5 * (u[1:-1, 1:-1] + u[2:, 1:-1]); us = 0.5 * (u[:-2, 1:-1] + u[1:-1, 1:-1])
        vn = 0.5 * (v[1:, 1:-2] + v[1:, 2:-1]); vs = 0.5 * (v[:-1, 1:-2] + v[:-1, 2:-1])
        conv = (ue**2 - uw**2) / dx + (un * vn - us * vs) / dy
        lap = (u[1:-1, 2:] - 2 * uc + u[1:-1, :-2]) / dx**2 + (u[2:, 1:-1] - 2 * uc + u[:-2, 1:-1]) / dy**2
        us2 = u.copy(); us2[1:-1, 1:-1] = uc + dt * (-conv + nu * lap)
        vc = v[1:-1, 1:-1]
        vn2 = 0.5 * (v[1:-1, 1:-1] + v[2:, 1:-1]); vs2 = 0.5 * (v[:-2, 1:-1] + v[1:-1, 1:-1])
        ue2 = 0.5 * (u[1:-2, 1:] + u[2:-1, 1:]); uw2 = 0.5 * (u[1:-2, :-1] + u[2:-1, :-1])
        ve2 = 0.5 * (v[1:-1, 1:-1] + v[1:-1, 2:]); vw2 = 0.5 * (v[1:-1, :-2] + v[1:-1, 1:-1])
        conv = (vn2**2 - vs2**2) / dy + (ue2 * ve2 - uw2 * vw2) / dx
        lap = (v[1:-1, 2:] - 2 * vc + v[1:-1, :-2]) / dx**2 + (v[2:, 1:-1] - 2 * vc + v[:-2, 1:-1]) / dy**2
        buoy = gbeta * 0.5 * (T[1:-2, 1:-1] + T[2:-1, 1:-1])
        vs3 = v.copy(); vs3[1:-1, 1:-1] = vc + dt * (-conv + nu * lap + buoy)
        bc(us2, vs3, T)
        div = ((us2[1:-1, 1:] - us2[1:-1, :-1]) / dx + (vs3[1:, 1:-1] - vs3[:-1, 1:-1]) / dy) / dt
        ph = dctn(div, type=2, norm="ortho") / LAM; ph[0, 0] = 0.0
        p = idctn(ph, type=2, norm="ortho")
        us2[1:-1, 1:-1] -= dt * (p[:, 1:] - p[:, :-1]) / dx
        vs3[1:-1, 1:-1] -= dt * (p[1:, :] - p[:-1, :]) / dy
        Tc = T[1:-1, 1:-1]
        u, v = us2, vs3
        Fe = u[1:-1, 1:] * 0.5 * (T[1:-1, 1:-1] + T[1:-1, 2:]); Fw = u[1:-1, :-1] * 0.5 * (T[1:-1, :-2] + T[1:-1, 1:-1])
        Fn = v[1:, 1:-1] * 0.5 * (T[1:-1, 1:-1] + T[2:, 1:-1]); Fs = v[:-1, 1:-1] * 0.5 * (T[:-2, 1:-1] + T[1:-1, 1:-1])
        lapT = (T[1:-1, 2:] - 2 * Tc + T[1:-1, :-2]) / dx**2 + (T[2:, 1:-1] - 2 * Tc + T[:-2, 1:-1]) / dy**2
        Tn = T.copy(); Tn[1:-1, 1:-1] = Tc + dt * (-(Fe - Fw) / dx - (Fn - Fs) / dy + kappa * lapT)
        T = Tn
        bc(u, v, T)
        if not np.isfinite(u).all():
            raise RuntimeError("計算が発散しました")
    return dict(t=np.array(out_t), x=xc, y=xc.copy(), u=np.array(out_u, np.float32),
                v=np.array(out_v, np.float32), T=np.array(out_T, np.float32),
                L=1.0, U_lid=U_lid, T_hot=1.0, T_cold=0.0)


# ---------------------------------------------------------------- ノート 03・04（自然対流）
def project_convection(D, window=9, polyorder=5):
    """ノート 03・04 と同じ射影で X', Y', Z' と、その時間微分（Savitzky–Golay）を返す"""
    from scipy.signal import savgol_filter
    t, x, z, T, w = D["t"], D["x"], D["z"], D["T"], D["w"]
    H = float(D.get("H", z.max() - z.min()))
    L = float(D.get("L", x.max() - x.min() + (x[1] - x[0])))
    T_hot = float(D.get("T_hot", T[:, 0, :].mean())); T_cold = float(D.get("T_cold", T[:, -1, :].mean()))
    dt = np.median(np.diff(t))
    T_cond = T_hot - (T_hot - T_cold) * (z - z.min()) / H
    theta = T - T_cond[None, :, None]
    kx = 2 * np.pi / L
    sz = np.sin(np.pi * (z - z.min()) / H); s2z = np.sin(2 * np.pi * (z - z.min()) / H)
    cx, sx = np.cos(kx * x), np.sin(kx * x)
    P = np.column_stack([np.einsum("tzx,z,x->t", theta, sz, cx), np.einsum("tzx,z,x->t", theta, sz, sx)])
    _, _, Vt = np.linalg.svd(P - P.mean(0), full_matrices=False); d = Vt[0]
    Yp = P @ d
    Xp = np.column_stack([np.einsum("tzx,z,x->t", w, sz, cx), np.einsum("tzx,z,x->t", w, sz, sx)]) @ d
    if np.corrcoef(Xp, Yp)[0, 1] < 0:
        Xp = -Xp
    Zp = -np.einsum("tzx,z->t", theta, s2z) / len(x)
    der = lambda q: savgol_filter(q, window_length=window, polyorder=polyorder, deriv=1, delta=dt)
    return dict(X=Xp, Y=Yp, Z=Zp, dX=der(Xp), dY=der(Yp), dZ=der(Zp), t=t, dt=dt, H=H, L=L,
                theta=theta, w_rms=float(np.sqrt(np.mean(w ** 2))))


def fit_lorenz(Xp, Yp, Zp, dX, dY, dZ):
    """ノート 04 の 3 節と同じ：7 項（と dZ/dt の定数項）に形を固定して最小二乗"""
    lsq = lambda A, b: np.linalg.lstsq(np.column_stack(A), b, rcond=None)[0]
    p6, p7, c0 = lsq([Xp * Yp, Zp, np.ones_like(Zp)], dZ)
    z0 = -c0 / p7
    Zc = Zp - z0
    p1, p2 = lsq([Xp, Yp], dX)
    p3, p4, p5 = lsq([Xp, Yp, Xp * Zc], dY)
    p6, p7 = lsq([Xp * Yp, Zc], dZ)
    return dict(p1=p1, p2=p2, p3=p3, p4=p4, p5=p5, p6=p6, p7=p7, z0=z0)


def to_physics(p, H, L, w_rms):
    """ノート 04 の 3 節と同じ：係数から σ, r, b, c と物理量を逆算"""
    c = -p["p4"]; sigma = -p["p1"] / c; b = -p["p7"] / c; r = p["p2"] * p["p3"] / (c**2 * sigma)
    a = np.sqrt(4 / b - 1) if b < 4 else np.nan
    Ra = r * np.pi**4 * (1 + a**2)**3 / a**2
    kappa = c * H**2 / (np.pi**2 * (1 + a**2)); nu = sigma * kappa
    Re = w_rms * H / nu; Gr = Ra / sigma
    return dict(c=c, sigma=sigma, r=r, b=b, a=a, a_geom=2 * H / L, Pr=sigma, Ra=Ra, Gr=Gr,
                kappa=kappa, nu=nu, Re=Re, Ri=Gr / Re**2)


def estimate_convection(D, n_boot=200, n_blocks=8, seed=0, window=9, polyorder=5):
    """ノート 04 の 2〜4 節をまとめて実行し、推定値とブートストラップの標準偏差を返す"""
    P = project_convection(D, window, polyorder)
    args = [P[k] for k in ("X", "Y", "Z", "dX", "dY", "dZ")]
    est = to_physics(fit_lorenz(*args), P["H"], P["L"], P["w_rms"])
    rng = np.random.default_rng(seed)
    idx = np.array_split(np.arange(len(P["t"])), n_blocks)
    boot = {k: [] for k in est}
    for _ in range(n_boot):
        sel = np.concatenate([idx[j] for j in rng.integers(0, n_blocks, n_blocks)])
        eb = to_physics(fit_lorenz(*[q[sel] for q in args]), P["H"], P["L"], P["w_rms"])
        for k in est:
            boot[k].append(eb[k])
    std = {k: float(np.nanstd(v)) for k, v in boot.items()}
    return est, std


def true_convection_values(Pr, r, a, H, kappa, dT=None):
    """自作データの真の値（ノート 04 の 0 節の関係から）"""
    b = 4 / (1 + a**2)
    Ra = r * np.pi**4 * (1 + a**2)**3 / a**2
    return dict(Pr=Pr, r=r, b=b, a=a, Ra=Ra, Gr=Ra / Pr, kappa=kappa, nu=Pr * kappa,
                c=np.pi**2 * (1 + a**2) * kappa / H**2)
