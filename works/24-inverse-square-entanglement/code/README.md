# 区间证书与复现

`inverse_square/chain/certify_inverse_square.py` 用于融合墙权求积、有限自旋链的有理惯性计数和单态概率包络。它加载 `screened/chain/certify_chain.py`，后者加载 `six/weak/certify.py`。Python 3.13.7、NumPy 2.5.5、SciPy 1.18.1、mpmath 1.3.0。未使用随机数。输出到新路径以保留原始证书。以下命令从本目录运行下列命令。

```powershell
python -B inverse_square/chain/certify_inverse_square.py --case 6 35675/8192 --case 6 8919/2048 --output endpoints.json
```

输出 JSON 的 `C_bounds`、`gap_over_K_bounds`、`probability_bounds` 分别是墙权、链首隙及各对单态权的区间。端点的 `probability_bounds` 中键 `2,5` 应分别位于 1/2 两侧。数值是无量纲的。链隙的物理单位是正文定义的 $K_\ell$。全部已归档算例及参数见 `../data/certificate.json`。两有理端点的证书见[端点数据](../data/endpoints-recomputed.json)。脚本默认全部算例，`--target` 默认 `2e-9`。端点计算可能耗时。

## 求积和误差方法

碰撞对合为重数 2，其余点重数为 1。消去平移和跨度，在 $0=y_1<\cdots<y_{N-1}=1$ 上积分核为 $\prod_{j<k}(y_k-y_j)^{2\nu m_jm_k}/Q^{(N-2)/2+\nu P}$，其中 $Q=N^{-1}\sum_{j<k}m_jm_k(y_k-y_j)^2$，$P=N(N-1)/2-1$。高斯 Selberg 积分提供单室归一化。中间位置经累计乘积映到单位立方体。分数幂端点以几何面板分割，用端点因子的正幂控制截尾。复 Bernstein 椭圆内对差积用加权算术几何平均界，对方差取正实部下界。Gauss 节点由 Legendre 多项式异号隔离，相关运算向外舍入。归一与解析余项使用 mpmath 区间算术。

各墙权区间先传到自旋矩阵。以有理中心链的惯性计数夹住本征根，再用矩阵误差、基态残量与正谱隙控制投影读数。详细区间及求积参数保存在 JSON 中。证书给定有限链的数值区间，连续模型的极限传递见正文 S3–S7。
