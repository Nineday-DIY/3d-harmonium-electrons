# 复算入口

需要 Python 3、`numpy`、`scipy`、`mpmath`。从本成果目录用 PowerShell 7 运行；输出写入本地 `build`。文件 `classes.json` 是44类的权重输入；`bounds.py` 和 `finite_band.py` 提供强侧匹配与尾界。全部路径在本成果目录内。

```powershell
New-Item -ItemType Directory -Force build | Out-Null
python -B code/weak_interval.py --edges 512 512 --alpha 512 528 544 640 768 1024 --screen-tail --output build/fixed.json
python -B code/strong.py --n 64 --s 0.25 --divisions 256 --output build/strong.json
python -B code/four_endpoints.py data/final-blocks.npz --output build/four.json
python -B code/local_fit.py data/final-blocks.npz --knots 31.4 34.5 --output build/fit.json
python -B code/first_lobe.py data/final-blocks.npz --output build/roots.json
```

强侧使用 45 位区间精度；`n=64` 即 $\lambda=512$。其 `X_band_lower=1.20453013957`，`band_margin` 下端 0.01837186008，`D_at_X_1_10_lower=4.61222e-26`。负端 `alpha=528` 的 `N2_upper=-0.0087731763`，`alpha=768` 的共同波数上界 `-8.3894887e-5`。强侧以 45 位区间算术计算 $A=105\,\mathrm{mass}\,\mathrm{band}/\mathrm{denominator}$，并向外取整输出 `absolute_D_per_Q2_lower=2.2116994818083175e-25`。共同波段满足 $Q=8k\ell_0\ge0.56$，`D_common_q_lower` 用 $A(0.56)^2$ 向外取整为 $6.935889574950883\times10^{-26}$。`D_at_X_1_10_lower` 则是以 `m_hi` 换算 $A(1.10)^2/m_{\rm hi}$ 得到的不同单点界。

四端包围按原 `conditional_box` 分别包围分子、配分函数及尺寸，并以 24 块删块标准误和四个单侧检验的 Bonferroni 联合 t 分位数合成，置信水平为有限样本近似。99% 输出以 $10^{-9}$ 计依次为 -2.87668472、-3.97883123、+0.152806885、+0.0232993685。

末档拟合的 `fine` 第一项为裸 33.7152486、屏 33.8632443，第三行第一项为差 0.14799565。删块半宽及首根见输出。原始 44 类逐块矩与导数完整保留；直方图按 $w_c=\mathrm{multiplicity}_c\times\mathrm{harmonic\ mass}_c$ 先逐类加权合并，保留块、势、耦合和距离分箱，和原 `first_lobe.py` 使用的合并公式相同。

`trim.py` 是制作该裁剪副本的工具，读入原末档 `final-ends48.npz`，写出指定新文件；原末档未随包分发。上述复算检验相同样本和有限珠网的拟合、删块误差与重放，不是新的采样、连续时间误差界或原两势绝对反号的证书。生成输出的随机种子为 252815，复算不使用随机数。

`bounds.py`、`finite_band.py`、`report.py` 和 `trace.py` 是上述入口导入的辅助模块，不作为独立命令运行。

末档数据的逆温 b=0.48，耦合坐标为 31.4、34.5；加权直方图轴依次为 24 块、裸与屏两势、两个耦合、1201 个距离箱。箱宽 0.02，距离以振子长度为单位，箱代表点为 (箱号 + 0.5) × 0.02。

