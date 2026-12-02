# 四电子轴压平面化的经典几何八点基准

Haoran Gu · 基准数据 v1 · 2026-12-02  
学术联系邮箱：guhr2023@lzu.edu.cn

四个等质量粒子在轴对称谐阱中相互排斥。表给出两种幂律排斥、各四个轴压点的经典极小能量与几何量。压平阈值 $k_f=2/[1+2^{-(p+2)/2}]$：$p=1$ 时为 1.4775922500725172，$p=2$ 时为 1.6。在本表的轴压范围 $k\ge 1$ 内，达到阈值后极小构型为水平正方形。表内接近零的 $Q,Z$ 是数值残差。

## 模型与计算

以横向振子长度 $\ell_\perp=\sqrt{\hbar/(m^*\omega_\perp)}$ 和能量 $\hbar\omega_\perp$ 为单位，令 $k=(\omega_z/\omega_\perp)^2$，粒子对势为 $\lambda_p/r^p$。扣除质心并以 $\lambda_p^{1/(p+2)}\ell_\perp$ 缩放长度，令 $h=\lambda_p^{-2/(p+2)}$，缩放能量为振子单位内部能量乘 $h$。本表为该缩放势能的经典极小值，$p=1,2$，$\lambda_p>0$。

取 $Y$ 为三根质量正交 Jacobi 向量构成的 $3\times3$ 矩阵，令 $v_i=(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)$ 各除以 2，则粒子相对质心位置为 $Yv_i$。直接最小化

$$
V(Y)=\frac12\operatorname{tr}(Y^T\operatorname{diag}(1,1,k)Y)+\sum_{i<j}|Y(v_i-v_j)|^{-p}.
$$

$G=Y^TY$，$Q=27\det G/(\operatorname{tr}G)^3$，$Z=\sum_jY_{zj}^2$。解析比较用 $\bar k=\min(k,k_f)$、$d=(4p/(2-\bar k))^{2/(p+2)}$、$s=(4p/\bar k)^{2/(p+2)}$，$Z_{cl}=s-d/2$（$k<k_f$），否则为零。$a=2Z_{cl}/d$，$Q_{cl}=27a/(2+a)^3$，$V_{cl}=(d+kZ_{cl})/2+4s^{-p/2}+2d^{-p/2}$。

每个 $p$ 取 $k=1,(1+k_f)/2,k_f-0.01,k_f+0.01$。每点从 32 个独立标准正态矩阵出发，用 L-BFGS-B 进行九变量最小化，选取能量最低解并用梯度最小二乘修正。随机种子 74092；程序还检查方向导数及解析表达式。八点所有起始值终能量与所选值相差小于 $10^{-8}$，存表中梯度范数小于 $3\times10^{-14}$。能量与解析值差小于 $10^{-9}$，$Q,Z$ 差小于 $10^{-8}$；这些容差衡量数值解与解析几何的偏差。量子涨落和自旋能序需要另行求解量子哈密顿量。

证据截至 2026-11-20。裸库仑体系的经典压平阈值及其分支可对照 Radzvilavičius、Rancova 和 Anisimovas 的第 III.B 节与附录 A。本表给出八个指定点的九维最小化与解析值对照。[Phys. Rev. E 86, 016404 (2012)](https://doi.org/10.1103/PhysRevE.86.016404)

## 文件与复算

- [data/classical.csv](data/classical.csv)：八点参考表，浮点数以程序输出精度保存。
- [code/classical.py](code/classical.py)：独立生成和检验脚本；[code/LICENSE](code/LICENSE) 为代码的 MIT 许可。

表列依次为：`power` 指数 $p$；`probe` 为球点、中点、阈下和阈上；`k`, `k_flat` 为刚度及阈值；`energy`, `Q`, `Z` 为数值结果；`gradient_norm` 为势能梯度欧氏范数；`minimum_edge_squared`, `maximum_edge_squared` 为六条粒子边的最小和最大平方长度；`agreeing_starts`, `starts` 为能量在 $10^{-8}$ 内一致的起始数及总起始数；`analytic_energy`, `analytic_Q`, `analytic_Z` 为解析值。上述量均为无量纲量。

需 Python、NumPy 和 SciPy；原计算使用 NumPy 2.5.5、SciPy 1.18.1。在本成果目录执行：

```sh
python -B code/classical.py --output recomputed.csv
```

输出路径必须显式指定。输出是八行 CSV，脚本内断言检查方向导数、解析值与梯度。运行时间和末位舍入取决于数值库和平台。

建议引用：Haoran Gu, “四电子轴压平面化的经典几何八点基准”, v1 (2026). 文字及数据采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，代码采用 MIT 许可。

本公开版本有 OpenAI Codex（GPT）参与。
