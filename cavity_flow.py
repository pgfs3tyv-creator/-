import numpy as np
import matplotlib.pyplot as plt


def build_grid(nx=41, ny=41):
    """正方形キャビティの等間隔格子を作成する。"""
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(x, y)
    return X, Y


def solve_cavity(nx=41, ny=41, re=100.0, dt=0.001,
                 nt=4000, poisson_iterations=60,
                 print_every=500):
    """
    Chorin の射影法で 2D リッド駆動キャビティ流れを計算する。

    Parameters
    ----------
    nx, ny : int
        x, y 方向の格子点数。
    re : float
        レイノルズ数 Re = U H / nu。
    dt : float
        時間刻み。
    nt : int
        最大反復回数。
    poisson_iterations : int
        圧力 Poisson 方程式の反復回数。
    """
    X, Y = build_grid(nx, ny)
    dx = 1.0 / (nx - 1)
    dy = 1.0 / (ny - 1)

    u = np.zeros((ny, nx))
    v = np.zeros((ny, nx))
    p = np.zeros((ny, nx))

    nu = 1.0 / re

    # 上壁の lid を駆動する。中心差分用に速度値も格子中央に保持する。
    u[-1, :] = 1.0

    for n in range(nt):
        un = u.copy()
        vn = v.copy()

        u_star = u.copy()
        v_star = v.copy()

        # 中間速度 u* / v* を計算する（拡散項は中心差分、移流項は中央差分）。
        u_star[1:-1, 1:-1] = (
            un[1:-1, 1:-1]
            - dt * un[1:-1, 1:-1]
            * (un[1:-1, 2:] - un[1:-1, :-2]) / (2.0 * dx)
            - dt * vn[1:-1, 1:-1]
            * (un[2:, 1:-1] - un[:-2, 1:-1]) / (2.0 * dy)
            + dt * nu * (
                (un[1:-1, 2:] - 2.0 * un[1:-1, 1:-1] + un[1:-1, :-2]) / dx**2
                + (un[2:, 1:-1] - 2.0 * un[1:-1, 1:-1] + un[:-2, 1:-1]) / dy**2
            )
        )

        v_star[1:-1, 1:-1] = (
            vn[1:-1, 1:-1]
            - dt * un[1:-1, 1:-1]
            * (vn[1:-1, 2:] - vn[1:-1, :-2]) / (2.0 * dx)
            - dt * vn[1:-1, 1:-1]
            * (vn[2:, 1:-1] - vn[:-2, 1:-1]) / (2.0 * dy)
            + dt * nu * (
                (vn[1:-1, 2:] - vn[1:-1, 1:-1] * 2.0 + vn[1:-1, :-2]) / dx**2
                + (vn[2:, 1:-1] - vn[1:-1, 1:-1] * 2.0 + vn[:-2, 1:-1]) / dy**2
            )
        )

        # 壁速度を中間速度に反映。
        u_star[0, :] = 0.0
        u_star[-1, :] = 1.0
        u_star[:, 0] = 0.0
        u_star[:, -1] = 0.0
        v_star[0, :] = 0.0
        v_star[-1, :] = 0.0
        v_star[:, 0] = 0.0
        v_star[:, -1] = 0.0

        # 圧力 Poisson 方程式を SOR に近い反復法で解く。
        pn = p.copy()
        for _ in range(poisson_iterations):
            pn = p.copy()
            p[1:-1, 1:-1] = (
                (dy**2 * (pn[1:-1, 2:] + pn[1:-1, :-2])
                 + dx**2 * (pn[2:, 1:-1] + pn[:-2, 1:-1])
                 - dx**2 * dy**2 / dt
                 * ((u_star[1:-1, 2:] - u_star[1:-1, :-2]) / (2.0 * dx)
                    + (v_star[2:, 1:-1] - v_star[:-2, 1:-1]) / (2.0 * dy)))
                / (2.0 * (dx**2 + dy**2))
            )
            p[:, -1] = p[:, -2]
            p[:, 0] = p[:, 1]
            p[0, :] = p[1, :]
            p[-1, :] = 0.0

        # 圧力勾配で速度を補正。
        u[1:-1, 1:-1] = u_star[1:-1, 1:-1] - dt / (2.0 * dx) * (
            p[1:-1, 2:] - p[1:-1, :-2]
        )
        v[1:-1, 1:-1] = v_star[1:-1, 1:-1] - dt / (2.0 * dy) * (
            p[2:, 1:-1] - p[:-2, 1:-1]
        )

        # no-slip 境界条件を再適用。
        u[0, :] = 0.0
        u[-1, :] = 1.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        v[0, :] = 0.0
        v[-1, :] = 0.0
        v[:, 0] = 0.0
        v[:, -1] = 0.0

        if (n + 1) % print_every == 0:
            divergence = np.max(np.abs(
                (u[1:-1, 2:] - u[1:-1, :-2]) / (2.0 * dx)
                + (v[2:, 1:-1] - v[:-2, 1:-1]) / (2.0 * dy)
            ))
            print(f"step={n + 1:5d}, max_divergence={divergence:.3e}")

    return X, Y, u, v, p


def plot_result(X, Y, u, v, p):
    """速度ベクトル、流線、圧力場を表示する。"""
    speed = np.sqrt(u**2 + v**2)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].contourf(X, Y, speed, levels=30, cmap="jet")
    axes[0].quiver(X, Y, u, v, pivot="mid", scale=25)
    axes[0].set_title("Speed and velocity vectors")

    axes[1].streamplot(X, Y, u, v, density=1.4, color="k", linewidth=0.7)
    axes[1].set_title("Streamlines")

    cp = axes[2].contourf(X, Y, p, levels=30, cmap="coolwarm")
    fig.colorbar(cp, ax=axes[2], label="Pressure")
    axes[2].set_title("Pressure")

    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    X, Y, u, v, p = solve_cavity(
        nx=41,
        ny=41,
        re=100.0,
        dt=0.001,
        nt=4000,
        poisson_iterations=60,
        print_every=500,
    )
    plot_result(X, Y, u, v, p)
