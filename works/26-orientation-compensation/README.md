# 四电子的取向补偿与量子零点位移（v1）

Haoran Gu · v1 · 版本日期 2026-12-02 · 证据截止 2026-11-21

本公开版本有 OpenAI Codex（GPT）参与。

四个库仑排斥电子在椭圆谐阱内的经典换向点受到硬振动零点能的修正。固定 $v=\eta^2/h>0$，当 $h\to0$ 且 $u=\eta^2(k-k_0)/h^2$ 有界时，对于夹住 $B=0$ 两侧的紧缩放窗，最低 $S=2$、$z$ 奇反射分支的四阶取向矩至少有一个零点。每个有界 $u$ 的零点序列满足

$$
k_Q-k_{\rm cl}=Ch+o(h),\qquad C=-{c_4\over a'_0}\approx+0.84291360.
$$

## 模型与经典共存

取无磁场、无自旋轨道项，阱刚度为 $(1+\eta,1-\eta,k)$，$k\in[1.16,1.24]$ 且趋近下述 $k_0$。横向参考频率定义为 $\omega_0^2=(\omega_x^2+\omega_y^2)/2$，$\ell_0^2=\hbar/(m^*\omega_0)$，$\lambda=\ell_0/a_B^*$，$h=\lambda^{-2/3}$。去质心后用 $\lambda^{1/3}\ell_0$ 为长度单位，$Y$ 为三根质量正交 Jacobi 向量组成的矩阵，$p_i=(\pm1,\pm1,\pm1)/2$ 取偶数个负号。内部算符和缩放能量单位为

$$
P_h=-\frac{h^2}{2}\Delta_Y+\frac12\operatorname{tr}(Y^T K Y)+\sum_{i<j}|Y(p_i-p_j)|^{-1},\quad K=\operatorname{diag}(1+\eta,1-\eta,k),\qquad E_{\rm unit}=\hbar\omega_0/h.
$$

取材料角 $\theta=0$ 为横向材料轴与实验室轴对齐。未变形顶点相对材料轴偏转 $\pi/4$。充分小的 $|\eta|$ 下，六边弛豫的角势为

$$
U(\theta)=\sum_{\pm}\{F(d\pm b\sin2\theta)+2F(s\pm b\cos2\theta)\},\quad F(w)=3\,2^{-2/3}w^{1/3},\quad d=(2-k)/8,\ s=k/8,\ b=\eta/4.
$$

逐边最优长度重建正定 Gram 矩阵。轴对称井的法向正曲率与紧性使足够小场下的全局极小留在这些井的邻域。成对展开并省去角无关项，

$$
U_{\rm ang}=\eta^2 a(k)\cos4\theta+\eta^4[b_4(k)\cos4\theta+b_8(k)\cos8\theta]+O(\eta^6),
$$
$$
a={2F''(s)-F''(d)\over32},\quad b_4={2F^{(4)}(s)-F^{(4)}(d)\over6144},\quad b_8={F^{(4)}(d)+2F^{(4)}(s)\over24576}.
$$

$a$ 在区间内严格递增，零点 $k_0=2\,2^{3/5}/(1+2^{3/5})\approx1.20499788147$。在该点 $a'_0\approx2.14189960045$、$b_4\approx0.81483821101$、$b_8\approx-0.51773771574$，绕轴惯量 $I_*\approx2.93625973886$。角势作为 $\cos4\theta$ 的函数在小场下严格凹，极小位于两个端点。等深时中间势垒为 $2|b_8|\eta^4+O(\eta^6)$。经典共存线单独为

$$
k_{\rm cl}=k_0-{b_4\over a'_0}\eta^2+O(\eta^4),\qquad {b_4\over a'_0}\approx0.38042782717.
$$

低刚度侧选择 $\theta=0\pmod{\pi/2}$，高刚度侧选择 $\theta=\pi/4\pmod{\pi/2}$。

## 硬模零点能和转子

沿弛豫曲线以质量度量取八维正交法向，记硬频率半和为 $Z$。两端是驻点，软硬混合在 $\eta^2$ 阶不改变硬簇迹。由两端的二阶响应定义

$$
c_4=\lim_{\eta\to0}{Z(0;k_0,\eta)-Z(\pi/4;k_0,\eta)\over2\eta^2}\approx-1.8054362993673.
$$

反射和四重对称性给出 $Z=\bar Z+\eta^2c_4\cos4\theta+O(\eta^4)$。法向硬隙使低能纤维可约化。扣除角无关项并以 $h^2$ 为单位，其有限低能窗趋于周期转子

$$
\mathcal K=-{\partial_\theta^2\over2I_*}+B\cos4\theta+b_8v^2\cos8\theta,\qquad B=a'_0u+c_4v+b_4v^2.
$$

硬模纤维隙为 $O(h)$ 量级，且有正下界 $ch$（$c>0$），角势变化为 $O(h^2)$。以正纤维基态投影并控制正交补，剩余的相对谱误差为 $o(h^2)$。$S=2$、$z$ 奇分支在 $\pi/2$ 上周期。其正周期基态的 $\langle\cos4\theta\rangle$ 关于 $B$ 严格递减，因 $B=0$ 时的 $\pi/4$ 平移对称而为零。定义去质心矩

$$
Q_m={\operatorname{Re}\langle\sum_j(x_j+iy_j)^m\rangle\over\langle\sum_j(x_j^2+y_j^2)^{m/2}\rangle},\qquad Q_4\to-\langle\cos4\theta\rangle,\quad Q_8\to\langle\cos8\theta\rangle.
$$

紧缩放窗内谱投影与矩一致收敛，极限转子的零点唯一。对夹住 $B=0$ 两侧的窗，连续性夹逼给出该分支的零点。任意有界 $u$ 的零点序列均收敛到此转子零点，因此满足

$$
k_Q=k_0-{b_4\eta^2+c_4h\over a'_0}+o(h).
$$

有限 $h$ 下零点的唯一性尚未证明。量子项将零点向较大 $k$ 移动。固定非零 $v$ 时中心的八重势仍存在，$Q_4=0$ 不意味着角分布均匀。

## 数值图与复现

![经典势垒、转子与九维 Ritz 读数](figures/orientation.png)

(a) 经典等深角势。(b) 四阶矩。(c) 同反射扇区首条实四阶矩谱线的能隙。(d) $h=1/4096,\ v=1/2$ 的折叠角密度。曲线为经典式或 20 维傅里叶转子计算，符号直接读取已有的九维相关高斯 Ritz 离散结果，包含三档 $h$ 和法向位移基。图中的 $B$ 即上式四重项系数。有限九维基组误差及连续算符谱的双边误差未认证。图中数值不构成重新求解九维连续谱。

在作品目录用 Python 3（NumPy、SciPy、mpmath、Matplotlib）运行以下命令。

```text
python -B code/recalculate.py
python -B code/model/coefficients.py
python -B code/plot.py
```

首条命令以 70 位区间算术和 $2^{-45}$ 差分计算 $c_4$，以 55 位算术计算经典系数及其比值。图输入为 [h=1/256](data/displacements_256.json)、[h=1/1024](data/displacements_1024.json) 和 [h=1/4096](data/displacements_4096.json) 的既有自算数据。`code/model/certify.py` 另计算 $2^{-36}$ 包络。区间分母由高精度经典系数取值，展示位数足以支持上式系数。文稿、上述自算数据和[图](figures/orientation.png)采用 CC BY 4.0。[复算入口](code/recalculate.py)、[绘图程序](code/plot.py)、[系数程序](code/model/coefficients.py)、[区间程序](code/model/certify.py)和[转子程序](code/model/rotor.py)采用 [MIT 许可](code/LICENSE)。

建议引用为 Haoran Gu，《四电子的取向补偿与量子零点位移》，v1，2026-12-02。




