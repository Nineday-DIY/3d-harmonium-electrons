# 四电子谱表复算

Haoran Gu · v1

在本成果目录运行命令。运行环境为 Python 3.13.7、NumPy 2.5.5、SciPy 1.18.1、mpmath 1.3.0。建议将 BLAS 和 OpenMP 线程各设为 1。下例使用 PowerShell 7，运行输出放在 `replay/`。

~~~powershell
python -m pip install -r code/requirements.txt
New-Item -ItemType Directory -Force replay | Out-Null
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
~~~

## 检验有限端点

~~~powershell
python -B code/constructive.py
python -B code/certify.py --hard 0 .3 .34 .346 .35 .3510000000000001 --soft .2 --log-b 16 --output replay/certify.json
python -B code/lowest_shell.py --output replay/schur.json
python -B code/scattering.py --log-b 6 16 --output replay/scattering.json
~~~

- `constructive.py` 用标准库有理数复核[研究笔记](README.md)第 4–5 节的代数不等式。预期输出内盒下界 `2.248900e-08`、扣掉局域化代价的形状隙 `2.056900e-08`、转动升高 `0.83333314`（单位 $d^{-2}$）、两种软势共同的 $-\Delta$ 余量 `4.99999994e-25`。势尾和域比较使用正文中的解析推导。
- `certify.py` 输出各 $S$ 的真实内部能量端点和由它们推出的 `delta`。输入 `--hard` 为中心排除距离 $d$，`--soft` 为 $d_\lambda$，`--log-b` 为自然对数，软势取大 $\lambda$ 支。硬球与软势区间径向比较的步长约为 $0.005$ 和 $0.01$，末端 $r=14$，使用 112 位区间算术。另存的二体有限差分值是求解器对照。预期最右硬球点的 $E_1$ 上端为 $7.5703$，前一端点的 $E_2$ 下端为 $7.5707$。两个软势点的 `delta` 分别为 `[0.2307, 1.1572]`、`[0.4196, 1.0935]`。
- `lowest_shell.py` 对 $d=0.85,0.9,0.95,1$ 的各最低壳作 Schur 比较。$d=1$ 的四个下界按 `1S+, 1D+, 3P+, 5S-` 排列为 `6.5646, 6.5551, 6.5488, 7.5191`。其输出另含投影壳维数。
- `scattering.py` 输出零能散射长度 `a_r`（以 $R$ 为单位）、名义 $d_\lambda=1$ 对应的 `a_ell0`（以 $\ell_0$ 为单位），以及把 `a_ell0` 两端当硬球直径时的束缚二体有限差分能量。`log_b=6` 的 `a_r` 区间为 Yukawa `[5.2207, 5.2310]`、erfc `[1.5460, 1.5563]`。`log_b=16` 的 `a_ell0` 区间为 Yukawa `[0.7582, 0.7590]`、erfc `[0.7635, 0.7662]`。`radau_check` 是独立的浮点积分读数。

完整能量包围表和另外三档散射长度结果可用下列参数重算。

~~~powershell
python -B code/certify.py --hard 0 .3 .34 .346 .35 .3510000000000001 .352 .36 .5 1 2 4 8 --soft .2 .5 1 2 4 8 --log-b 4 8 16 --output replay/spectra.json
python -B code/scattering.py --log-b 4 8 16 --output replay/scattering-series.json
~~~

## 重算同试态验证网

~~~powershell
python -B code/solve.py --model yukawa --log-b 16 --d .9 1.15 1.4 --power 15 --output replay/yukawa-16.json
python -B code/rotor.py --power 16 --output replay/rotor.json
~~~

`solve.py` 求 ${}^1S^+,{}^1D^+,{}^3P^+,{}^5S^-$ 四个截断 Ritz 态。每个种子扰乱一个有 $2^{\text{power}}$ 点的 Sobol 网，前半种子拟合系数，后半种子分别验证；重叠矩阵归一化后舍去小于或等于 $10^{-8}$ 的本征值。上例的拟合种子为 `6821 10811`，验证种子为 `93179 52189`。名义 $d_\lambda=0.90,1.15,1.40$ 的两网差值分别应约为 `(+0.44212,+0.05960)`、`(+0.13562,-0.04260)`、`(-0.05304,-0.11525)`。每个 `delta` 元素在同一验证网上先取较低的竞争试态，再与五重态读数作差。

其余变分样点的命令参数可逐条从 [data/four](data/four/) 中的 JSON 读出。用 `model`、`power`、`level`、`proposal`、`form`、`seeds` 对应同名选项，软势另给 `--log-b` 和名义 `--d`。裸库仑 `--model coulomb` 下的 `--d` 传存档的 `lambda`，自由模型取 `--model hard --d 0`。同参数可合并多个 `--d`。矩阵并未随包预存，重跑将重新采样和求积。最后几位浮点读数可随库及线性代数后端变化；基组误差和跨网求积变化分别影响变分读数。

`rotor.py` 用同一标量形状的配对比较检验几何转动动能，输出 `scaled` 为 $d^2$ 乘试态差值。相同 $d$ 的两个提议分布和两个种子分别取值。$d=32$ 的结果约为 $0.98$。

## 从包内 JSON 重建表

~~~powershell
python -B code/summarize.py --output replay/spectrum.tsv
~~~

该命令读取 [data/bounds/spectra.json](data/bounds/spectra.json) 和 [data/four](data/four/) 的归档验证网结果。检查输出的 486 行，其中 `spectral_enclosure` 196 行、`validation_grid_range` 232 行、`paired_validation_grid_range` 58 行。三类区间的含义见[正文第 7 节](README.md#7-分自旋谱表与有限尺度诊断)。所有能量均已扣除质心并以 $\hbar\omega$ 为单位。

