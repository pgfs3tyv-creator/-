このフォルダに手持ちのデータを置く。ファイルが無いときは、各ノートが動作確認用のデータで動く。

[自然対流（Rayleigh–Bénard 対流）] ノート 03・04
  convection.npz        … ノート 03 用
  convection_hidden.npz … ノート 04 用（Pr, Ra などを伏せたデータ）
  キー: t (Nt,) [s], x (Nx,) [m], z (Nz,) [m, 下面=0], T (Nt,Nz,Nx), w (Nt,Nz,Nx) 鉛直速度
  任意: H, L, T_hot, T_cold

[lid-driven thermal cavity] ノート 05・06
  cavity.npz        … ノート 05 用
  cavity_hidden.npz … ノート 06 用（Re, Ri, Gr, Pr を伏せたデータ）
  キー: t (Nt,), x (Nx,), y (Ny,) [y は下面=0, 重力は -y 向き],
        u, v, T (Nt,Ny,Nx) … すべてセル中心の値（スタガード格子の速度は隣の面の平均でセル中心に移す）
  任意: L（一辺）, U_lid または U_wall（蓋の速度。速度はこの値で割って保存する）, T_hot, T_cold（左右の壁の温度）
  ノート 06 では時間微分を使うので、保存間隔は流れの変化に比べて十分短くする。
