# 同矩延迟浴下的闭壳首零非唯一性

Haoran Gu · 研究笔记 v1 · 2026-12-02

在三维零温谐阱中，五原子正频浴的各成员逐物理动量共享前三个静态加权频率矩。取电子耦合 $\lambda=10^{-11}$ 和单位浴幅。在固定探针和响应对齐探针上，八电子等时读数等于该探针的指定锚样读数时，所有相容材料的二十电子首零均相对中心参考左移。两个协议各自容许不同的位移量。指定的两支匹配材料在至少一个协议上的首零间距满足 $a_B^*|\Delta k_{20}|>1.6341\times10^{-131}$。这个数值界来自两协议之间的有号根差变化。各协议内部两支材料的排序，以及实现该界的具体协议，尚未判定。

## 1. 电子与浴

阱为三维各向同性无壁谐振阱，电子取零温双自旋闭壳 $N=8,20$。设 $\ell_0=\sqrt{\hbar/(m^*\omega_0)}=\lambda a_B^*$，其中 $a_B^*$ 为材料有效玻尔半径。以 $\ell_0,\hbar\omega_0$ 为长度和能量单位，裸电子哈密顿量为
$$
H_{\rm e}=\sum_i(-\nabla_i^2+|\boldsymbol q_i|^2)/2
        +\lambda\sum_{i<j}|\boldsymbol q_i-\boldsymbol q_j|^{-1}.
$$
$\boldsymbol q_i$ 是实验室电子坐标。浴由正频谐振子组成，线性顶角使用实验室总密度 $\rho_{\boldsymbol p}=\sum_i e^{i\boldsymbol p\cdot\boldsymbol q_i}$，幅度 $g=1$。物理浴波数 $K$ 对应 $u=Ka_B^*$ 和 $p=\lambda u$。令
$$
dM(u)=\frac{du}{\pi(4+u^4)},\qquad \nu(u)=\sqrt{1+u^4/4},\qquad
dI_{\rm bath}=\lambda^2dM(u),\qquad \eta=\lambda^2 c_b\nu(u).
$$
$u$ 取非负全轴，动量方向均匀。频率 $\eta$ 的顶角平方测度为 $\eta\,dI_{\rm bath}\,d\mu_u(c_b)$，乘方向概率测度。对应的虚时核为 $\eta e^{-\eta|\tau|}$ 乘静态权。总密度的二时乘积保留所有同电子项和质心传播。

定义 $\chi(u)$ 在 $u\le 2$ 为零、在 $u\ge3$ 为一，在其间取 $3t^2-2t^3$、$t=u-2$。记
$$
 a=e^{-u^2}/2,\qquad b=\chi(u)(1+u^2)^{-7/4}/1600,\qquad
 \sigma=[1+(u-3)_+^2]^{-1/2}.
$$
$P_\sigma$ 在 $1-\sigma/2$ 和 $1+\sigma$ 上的权依次为 $4(2+\sigma)/[3(4+\sigma)]$ 和 $(4-\sigma)/[3(4+\sigma)]$。令 $v=5\sigma^2/(4+\sigma)$、$\widehat P_\sigma=(1-v)\delta_1+vP_1$，并写 $\Delta=P_\sigma-\widehat P_\sigma$。材料族为
$$
\begin{aligned}
 \mu_{u,\theta}&=(1-a-b)\delta_1+aP_1+
                 b[(1-s)\widehat P_\sigma+sP_\sigma],\\
 s&=\tfrac12+W_A(u)[x+w(2u-9)]+W_B(u)y,\qquad
 \theta=(x,y,w),\quad |x|+|w|\le\tfrac14,\quad |y|\le\tfrac14.
\end{aligned}
$$
$W_A,W_B$ 的支撑分别为 $[4,5]$ 和 $[7,8]$。每窗中部为一，每端宽 $1/4$ 的区间用 $3t^2-2t^3$ 从外侧的零升到内侧的一，此处 $t$ 为距该端点的距离乘四。权重满足 $1/4\le s\le3/4$。$P_\sigma$ 和 $\widehat P_\sigma$ 的零、一、二阶矩同为 $(1,1-\sigma^2/(4+\sigma),1)$，因而 $\int c_b^j\,d\mu_{u,\theta}$ 在每个 $u$ 上对所有材料相等，$j=0,1,2$。换壳冻结整个材料。改变阱频时固定 $a_B^*$、$u$ 谱和 $g$，只按上述单位换算它们在振子尺度上的数值。

## 2. 首根及匹配协议

令 $z=(k\ell_0)^2/2$，电子物理坐标为 $\boldsymbol r_i=\ell_0\boldsymbol q_i$。在电子与浴的联合基态中，取电荷密度 $\sum_i e^{i\boldsymbol k\cdot\boldsymbol r_i}$ 与自旋密度 $\sum_i\boldsymbol s_i e^{i\boldsymbol k\cdot\boldsymbol r_i}$ 的球均等时结构因子，每电子归一，分别记为 $C_N,S_N$。$\boldsymbol s_i$ 以 $\hbar$ 为单位，$S_N$ 对三个分量求和。两结构因子均含自项。读数为
$$
 D_N(z,\theta)=S_N-\tfrac34+\frac{3(C_N-1)}{4(N-1)},\qquad
 G_N(z,\theta)=D_N(z,\theta)-D_N(z,0).
$$
首根是 $D_N$ 的第一个严格正零点。$\theta=0$ 为中心参考，锚样取 $\theta_a=(0,0,1/8)$。在同一座阱和同一探针上，相容材料满足 $G_8(z,\theta)=G_8(z,\theta_a)$。记相容集为 $\mathcal C(\lambda,z)$，二十电子中心参考、锚样和一般材料的首根分别为 $r_0,r_a,r_\theta$，均用 $z$ 表示。位移和条件直径为
$$
 T_\theta=\frac{\sqrt{2r_\theta}-\sqrt{2r_0}}{\lambda}
          =a_B^*(k_{20,\theta}-k_{20,0}),\qquad
 W(\lambda,z)=\sup_{\theta,\theta'\in\mathcal C(\lambda,z)}
              |T_\theta-T_{\theta'}|.
$$

首根认证使用 $\int p^2 dI_{\rm bath}=\lambda^4/4$ 和 $\eta\ge\lambda^2/2$ 控制联合基态隔离及全场空间矩误差。原点附近用对距二次矩证 $D_N/z<0$，随后用自由闭壳占据与基态距离界延续负号。余下的前缀把 $D_N/\lambda$ 分为自由高斯项、裸库仑一次 Poisson 和、异边交换绝对界、电子二次余项和全场误差，逐格验证上界为负。根窗两端异号且窗内 $D_{N,z}/\lambda>0$。下表为定点时全材料族首根的有向包围。

| $\lambda$ | 八电子首根 $z$ | 二十电子首根 $z$ |
| --- | --- | --- |
| $10^{-12}$ | $[41.3452423,41.3452438]$ | $[46.6412512,46.6412993]$ |
| $10^{-11}$ | $[38.7830062,38.7830176]$ | $[43.9748409,43.9752331]$ |

两个十倍区间与七个相接的有理区间覆盖 $[10^{-12},10^{-8}]$。每段都有负前缀和唯一上穿窗。固定材料、改用 $a_B^*$ 为长度单位后，阱势系数正比于 $\lambda^{-4}$，正耦合紧段上二次型域共用，隔离基态投影连续。读数含有界的球贝塞尔核 $j_0$，随探针强连续。严格上穿延续局部首根，相邻区间在公共端点识别为同一首根。

### 两个电子响应系数

为描述探针对齐，取相对中心参考的单线材料积分和双线材料积分
$$
\begin{aligned}
 U(\theta)&=\int b(s-\tfrac12)u^4\nu(u)^3\,\Delta[c_b^3]\,dM(u),\\
 I(\theta)&=\Delta_\theta\iint u^2 v^4
  \mathbb E_{\mu_u\otimes\mu_v}\!\left[\frac{X^2}{X+Y}\right]\,dM(u)dM(v),
 \qquad X=c_u\nu(u),\quad Y=c_v\nu(v).
\end{aligned}
$$
$\Delta_\theta$ 先在两动量的共同有限截断内减去参考值，再撤去截断。$U$ 对材料线性，$I$ 至多二次。单浴线的低动量响应中，质心偶极对内部读数的连通项抵消。逐波数同矩消去频率展开的前两项。两顶角首个保留项来自 $p^4\eta^2$ 系数与顶角平方中的频率权，给出 $\lambda^{12}H_N U$。两条浴线同时传播且电子返回基态时，虚时积分产生 $X+Y$ 分母，给出 $\lambda^{12}B_N I$。

$H_N$ 取真实裸库仑态的二顶角读数响应中 $[p^4\eta^2]$ 的系数。该响应可由裸电子加观察源 $\xi D_N$ 后，对二顶角能量系数
$$
 -\left\langle \rho_{\boldsymbol p}\phi_\xi,
    (H_{\rm e}+\xi D_N-E_\xi+\eta)^{-1}\rho_{\boldsymbol p}\phi_\xi \right\rangle
$$
求 $\xi$ 导数和方向平均，其中 $\phi_\xi,E_\xi$ 为加源裸电子基态与能量，径向顶角平方已提出。$B_N=-(N/9)\partial_\xi\langle\sum_i|\boldsymbol q_i-\boldsymbol R_{\rm CM}|^2\rangle_\xi|_0$ 来自双线长时的密度平台。写 $H=H_8(z)$、$B=B_8(z)$，以及在真实二十电子参考首根上计算的 $(h,c)=(H_{20},B_{20})/\lambda$。对应的两行是
$$
 F=\frac{G_8(z,\theta)}{\lambda^{12}}=HU+BI+e_8,\qquad
 Q=\frac{G_{20}(r_0,\theta)}{\lambda^{13}}=hU+cI+e_{20}.
$$
$e_N$ 包括有限动量和频率修正，以及未提取的全场项。场证书对四、六、八阶和十阶以上分别给出材料导数包围。八阶的一次材料导数只标记一条浴线。标记线若是连接两个电子连通分量的唯一边，先对其相对虚时积分得到 $2$，随后逐 $u$ 的零质量差消去该项。其余图用避开标记的生成树和有隙电子累积量估算。两行的区间已计入 Poisson 截尾、真实裸库仑响应的高阶余项，以及全场的收敛尾项。

| 协议 | 探针 | 匹配规则 |
| --- | --- | --- |
| 固定 | $z_*=1.224838880745770570978135544$，精确十进制 | 每座阱在 $z_*$ 取锚样八电子读数 |
| 对齐 | $z_\parallel$ 为 $[1,4/3]$ 内 $hB-cH=0$ 的唯一解 | 每座阱在自身的 $z_\parallel$ 取锚样八电子读数 |

对齐区间两端的楔积异号，$\partial_z(hB-cH)<0$，且 $H>0$。在 $\lambda=10^{-12}$ 和 $10^{-11}$，$z_\parallel$ 依次位于 $[1.22472798,1.22494957]$ 与 $[1.21336008,1.21582216]$。固定 $z_*$ 对应 $k\propto1/\lambda$。对两协议分别在覆盖 $(x+w,x-w)$ 方形的 $64\times64$ 网格计算，$P=(F-F_a)/H$ 在 $y=-1/4$ 为正、在 $y=1/4$ 为负，且 $P_y<0$。因此每个允许的 $(x,w)$ 有唯一匹配的 $y$。其中 $F_a=F(z,\theta_a)$。

同读数材料间以 $\Delta F=0$ 消去 $\Delta U$，得到 $\Delta Q=(c-hB/H)\Delta I+\Delta e_{20}-(h/H)\Delta e_8$，故对齐时双线主项也消去。把高行差搬到一方首根后，用均值定理得到物理根差为 $-J_\theta\,\Delta Q_{\rm root}$，其中
$$
 J_\theta=\frac{\lambda^{11}}
    {\sqrt{2\bar r}\,[\overline{D_{20,z,\theta}}/\lambda]}>0 .
$$
$\Delta Q_{\rm root}$ 是在另一方首根处取的高读数差除以 $\lambda^{13}$。$\bar r$ 与平均导数在两根之间取值。单材对中心参考亦适用，得到 $T_\theta=-J_\theta Q(\theta)$。全族的高行包围取直接点值、以锚为基点的差值包围与等读数消元的交集。直径上界保留公共锚和响应系数的相关性。

| $\lambda$ | 协议 | 全族 $T_\theta$ | $W$ 上界 |
| --- | --- | --- | --- |
| $10^{-12}$ | 固定 | $[-1.928,-1.571]\times10^{-139}$ | $2.31916\times10^{-140}$ |
| $10^{-12}$ | 对齐 | $[-1.928,-1.571]\times10^{-139}$ | $2.31869\times10^{-140}$ |
| $10^{-11}$ | 固定 | $[-2.756,-0.4798]\times10^{-128}$ | $2.13103\times10^{-128}$ |
| $10^{-11}$ | 对齐 | $[-2.754,-0.4782]\times10^{-128}$ | $2.12679\times10^{-128}$ |

## 3. 两个协议各自的条件直径为正

以下均在 $\lambda=10^{-11}$ 且 $g=1$。固定锚样的二十电子真实首根 $r_a$，在材料微分中把它当作常数，令 $A(\theta)=D_{20}(r_a,\theta)/\lambda^{13}$。用 $F_y\ne0$ 隐式解出 $y=y(x,w)$，在锚点的精确切向为 $v_i=e_i-e_yF_i/F_y$，$i=x,w$。令 $L,M$ 分别为 $F,A$ 的 Hessian 在这两个切向上的夹心。沿等读数面微分两次，由 $F_y y_{ij}=-L_{ij}$ 得到 $A$ 的受约束曲率
$$
 \mathcal N=M-(A_y/F_y)L.
$$

取三个切向材料列 $I'',R,K$，均按 $xx,xw,ww$ 排列。它们来自双标记频率差核 $\Delta_u\Delta_v[X^2/(X+Y)]$。提出共同因子 $u^2v^2$、两条径向测度和各自的材料窗导数后，三个核分别乘 $u^2+v^2$、$2u^2v^2$、$u^4+v^4$。这里 $K$ 是材料曲率列，浴波数在本段用 $u,v$ 表示。用子式 $I''_{xx}R_{xw}-I''_{xw}R_{xx}>0$ 定义两个线性泛函
$$
\begin{aligned}
 \mathcal P(I'')=\mathcal P(R)=0,\quad &\mathcal P(e_{ww})=1,\\
 \mathcal Q(I'')=1,\quad \mathcal Q(R)&=\mathcal Q(e_{ww})=0.
\end{aligned}
$$
$e_{ww}$ 是 $ww$ 分量的单位向量。设 $\Xi=\mathcal Q(L)\mathcal P(M)-\mathcal Q(M)\mathcal P(L)$。把 $M$ 换成 $\mathcal N$ 时，乘子 $A_y/F_y$ 的两项精确抵消。两行均保留同一个 $\mathcal P(K)$。写 $\mathcal P(L)=\lambda^2\mathcal P(K)s_8+\epsilon_8$、$\mathcal P(M)=\lambda^2\mathcal P(K)s_{20}+\epsilon_{20}$，其中 $s_N$ 是电子密度平台的下一空间项，高行已除以 $\lambda$。由此可用完整的 $\mathcal Q$ 行计算 $\Xi$ 的主式 $\lambda^2\mathcal P(K)[\mathcal Q(L)s_{20}-\mathcal Q(M)s_8]$，再加两项 $\mathcal Q(L)\epsilon_{20}-\mathcal Q(M)\epsilon_8$ 的绝对预算。

| 协议 | $I'',R$ 归一化子式 | $\Xi$ | $\mathcal P(\mathcal N)$ |
| --- | --- | --- | --- |
| 固定 | $[5.27125,5.30040]\times10^{-35}$ | $[3.27697,5.03250]\times10^{-45}$ | $[-3.22689,-1.99211]\times10^{-43}$ |
| 对齐 | $[5.27124,5.30040]\times10^{-35}$ | $[1.94096,4.78179]\times10^{-45}$ | $[-2.50303,-0.90951]\times10^{-43}$ |

两种计算均给出 $\mathcal N\ne0$。因此 $A$ 在锚样附近的等读数曲面上有变化。锚样的 $A=0$，曲面上取到 $A\ne0$ 的材料，其二十电子首根与锚样不同。于是两个协议分别满足 $W>0$。

## 4. 定量根距及其量词

取 $x=\pm1/4,w=0$ 两支，分别在各探针重配 $y_\pm$。定义 $d(z)=T_+(z)-T_-(z)$。在 $\lambda=10^{-11}$，先取对齐点的材料 $\theta_\parallel$，冻结后在 $z_*$ 读八电子。以 $\rho=B/H$ 表示低行系数比，从对齐的等值式消去 $U(\theta_\parallel)-U_a$，得到移到固定探针的残差
$$
 P_*(\theta_\parallel)=(\rho_*-c/h)\,[I(\theta_\parallel)-I_a]
       +\Delta e_{8,*}/H_*-\Delta e_{8,\parallel}/H_\parallel.
$$
余项以沿材料线段的逐方向导数界乘到锚样的坐标差。再用 $\Delta y=-P_*(\theta_\parallel)/\overline{P_{*,y}}$ 恢复相同的固定探针读数。沿这段 $y$ 变化，高根对材料的导数为 $-J_\theta D_{20,y}(r_\theta)/\lambda^{13}$，其中 $J_\theta$ 在本支根处取值。有限重配计算给出以下区间。

| 材料支 | $y_*-y_\parallel$ | $T_\pm(z_*)-T_\pm(z_\parallel)$ |
| --- | --- | --- |
| $x=-1/4$ | $[5.41764,7.01402]\times10^{-6}$ | $[-2.03019,-1.53494]\times10^{-131}$ |
| $x=+1/4$ | $[-7.90159,-6.11770]\times10^{-6}$ | $[1.73328,2.28710]\times10^{-131}$ |

两支相减的原精度区间为 $[3.26822,4.31729]\times10^{-131}$，并有
$$
 \max(W(10^{-11},z_*),W(10^{-11},z_\parallel))
 \ \ge\ \frac{d(z_*)-d(z_\parallel)}{2}
 \ >\ 1.6341\times10^{-131}.
$$
这来自 $\lvert d(z_*)-d(z_\parallel)\rvert\le |d(z_*)|+|d(z_\parallel)|$，且各 $\lvert d(z)\rvert\le W(10^{-11},z)$。取旧阱两个协议中较大的直径上界，按未舍入区间端点相除，新阱至少一个协议的直径超过该上界的 $7.04\times10^8$ 倍。

另一种计算沿两匹配支用 $dy/dz=-P_z/P_y$，在各自的高壳根处微分 $T_\pm$。在联结两个探针的整段，所得 $d'(z)\in[2.98700,5.07794]\times10^{-129}$，积分独立给出 $d(z_*)-d(z_\parallel)\in[2.69330,5.82886]\times10^{-131}$。两种传播共用电子和材料系数，有限重配法绕过探针微分。

在 $\lambda=10^{-11}$ 的固定、对齐协议中，直接计算的 $d$ 区间各自跨零，表中的全族 $T_\theta$ 都严格为负。全族左移描述每种相容材料相对中心介质的位移。两支排序、定量下界归属，以及两个协议的宽度排序仍开放。首根连续性覆盖 $10^{-12}\le\lambda\le10^{-8}$，上述非唯一性与定量下界的认证点为 $\lambda=10^{-11}$。在 $\lambda=10^{-10}$，固定与对齐协议的全族位移包围均跨零，全族是否仍然左移尚未判定。证据截至 2026-11-30。

## 复算与引用

从本页所在目录运行，使用 Python 3 标准库。

```sh
python -B code/verify.py
```

程序从证书内的有向端点用精确有理数重算子式、受约束曲率、相关消元后的 $\Xi$、两支重配、根差变化和跨阱界比。首根和对齐部分检查各区间的端面、前缀裕量及斜率。预计固定和对齐的 $\Xi$ 下端约为 $3.27698\times10^{-45}$ 和 $1.94097\times10^{-45}$，重配所得根差变化的下端约为 $3.26822\times10^{-131}$。输入保留原有向区间，以字符串记十进制或有理数。电子 Poisson 和、全场余项和高根材料导数包围为上游输入，复算从这些区间开始。

| 文件 | 内容 | 许可 |
| --- | --- | --- |
| [研究笔记](README.md) | 模型、匹配和根差判据 | CC BY 4.0 |
| [数值证书](data/certificate.json) | 根窗、端面、重配和曲率的输入区间 | CC BY 4.0 |
| [复算程序](code/verify.py) | 有理数区间运算 | MIT |
| [代码许可](code/LICENSE) | MIT 许可文本 | MIT |

Haoran Gu，《同矩延迟浴下的闭壳首零非唯一性》，研究笔记 v1，2026-12-02。

本公开版本有 OpenAI Codex（GPT）参与。
