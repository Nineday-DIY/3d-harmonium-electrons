# 三电子并合指数的复算

在包含本文件的成果目录运行以下命令。几何积分使用 mpmath 1.3.0，两套有限元使用 NumPy 2.5.5、SciPy 1.18.1 和双精度。本版复算使用 Python 3.13.7。生成表格仅需 Python 标准库。

## 几何区间与窗口重算

```powershell
python -B code/geometry.py
python -B code/comparison.py
```

区间求积输出中的 `closed lower` 下界为 $1.6775225279701756846\ldots$。`rational cubic trial enclosure` 为 $[1.6803940153576633\ldots,1.6811460571603893\ldots]$。`frozen enclosure` 为 $[1.6935455444807968\ldots,1.6942936767826602\ldots]$。这些是单程作用，乘二后才与概率斜率比较。代码在每个换元后的闭格上对被积函数作包含运算，原点与井底均包含在格区间内。程序另外输出浮点求积供比较。

`comparison.py` 从 `data/perimetric/` 读本征能 `E` 与零距系数的对数 `log_observable`。从 `data/jacobi/` 读 `energy`、内区细化的 `refined_tail.log_coefficient` 和两个最小球所得的线性截距。小球的尺度参数与 $Q/h^2$ 成正比，截距在零尺度读取。留出敏感性列为两种网格、匹配面及权重组合在 $t=96$ 的对数差绝对值。窗口列填在起始 $t$ 所在行，空格表示缺少完整三个点。输出的全部数值与[存档表](data/comparison.tsv)同定义。

## 三边有限元的代表点

若 $R_i$ 是与粒子 $i$ 对顶的边，形状坐标为 $b_i=(R_0+R_1+R_2)/2-R_i$。有限元在三个 $b_i$ 上用同一分段节点，置换作用为坐标交换。双重态用 $[q,s]B(b)$ 的两自旋列，施加全 $S_3$ 节点投影。四重态使用带 $\det G$ 测度的标量。试函数与检验函数取相反指数权，聚焦权在 $Q\sim h^2$ 用库仑 Bessel 正则解修正。归一化后直接读并合迹。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B code/perimetric.py --sector doublet --t 8 --bessel --fraction 1 --level focused --order 3 --quad 7 --cutoff 1.91 --ordering nested
```

代表输出为 `E = 3.390007636615968`、`log_observable = -23.47139339745987`。此网格含 104994 个自由度，稀疏分解占主要计算时间。完整序列的原始参数见下表，各行共同用 `--bessel --fraction 1 --level focused --quad 7`。每行按提供的 $t$ 值运行，指定 `--out` 可另存 JSON，默认输出到终端。

| 扇区 | $t$ | `--order` | `--cutoff` | `--ordering` | 附加选项 |
|---|---|---:|---:|---|---|
| `doublet` | 64 48 32 24 | 3 | 1.91 | `mmd` | |
| `doublet` | 16 12 8 10 | 3 | 1.91 | `nested` | |
| `doublet` | 96 | 3 | 1.91 | `nested` | `--small-ball` |
| `quartet` | 64 48 32 24 | 4 | 2.32 | `mmd` | |
| `quartet` | 16 12 8 10 | 4 | 2.32 | `mmd` | |
| `quartet` | 96 | 4 | 2.32 | `mmd` | `--small-ball` |

$t=10$ 只供能量对照。网格、截断、相位权与自由度见各原始 JSON。其中 `scaled_algebraic_residual` 衡量缩放后离散本征方程的残量。

## Jacobi 模长与夹角有限元的代表点

独立离散以 $Q,S,z=|\cos\angle(q,s)|$ 为变量，在全局解上投影置换成分后，把有限半径边界传入避开其他碰撞的局部 Dirichlet 问题。内层对 $Q$ 作几何加密，利用正则库仑解控制动态范围。`refined_tail.log_coefficient` 为零距读数，`refined_tail.log_ball_estimates` 为递减小球的独立读出。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B code/jacobi_angle.py --n 24 --well-grid --t 8 --sector quartet --refine-tail 0.43 --interface 0.73 --spectator 0.53 1.78
python -B code/jacobi_angle.py --free-readout
```

四重态代表点输出 `energy = 3.397528556724319`、`refined_tail.log_coefficient = -19.694992528020972`。自由读出应给 $\log C_s=-2.35135049151$、$\log A_p=-2.75681559961$。完整主序列用 $t=8,12,16,24,32,48,64$，`--well-grid --spectator 0.53 1.78`，井区使用 `--n 24 --interface 0.73`。双重态取 `--refine-tail 0.51`，四重态取 `0.43`。基准留出点 $t=96$ 沿用这两组参数。改网格的留出点使用 `--n 26 --interface 0.80 --weight 0.78`，细化参数在双重态为 `0.55`、四重态为 `0.42`。其余参数为 `--outer 3 --quadrature 3`。输出为逐行 JSON。

全局和内区方程的残量衡量各自的代数求解误差。空间误差用外边界、求积、匹配面、加密与两个形状离散的读数差诊断。对数迹和三点窗口的敏感性见[成果页](README.md)。
