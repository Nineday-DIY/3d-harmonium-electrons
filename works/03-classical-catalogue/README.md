# 五、六电子经典驻点的能量区间

Haoran Gu · 参考数据与复现程序 · v1 · 2026 年  
联系邮箱：guhr2023@lzu.edu.cn

三维各向同性共同谐阱中的等质量、等电荷粒子具有无量纲势能 $U_N=\tfrac12\sum_i |y_i|^2+\sum_{i<j}1/|y_i-y_j|$。这里 $y_i=x_i/\lambda^{1/3}$，能量单位为 $\hbar\omega_0\lambda^{2/3}$。换算表按能量排列五体的 9 类和六体的 18 类驻点。各表首行分别为三角双锥和正八面体。最低与次低驻点的能量差分别落在 [0.008261488516, 0.008261488519] 和 [0.093146126624, 0.093146126626]。

## 数据与归属

Moczurad 与 Zgliczyński 给出等质量中心构型的完备分类和经认证的坐标区间。他们的归一化取总质量为 1。Haoran Gu 按 $U_N=(3/2)N^{5/3}I_m$ 换算能量，其中 $I_m$ 是该归一化下的转动惯量。程序用有理数读取作者区间，以整数比较向外包围平方根和立方根，并逐项检验排序。[三维分类论文](https://doi.org/10.1007/s10569-020-09993-1) · [平面分类论文](https://doi.org/10.1007/s10569-019-9920-6)

| 文件 | 读法 | 许可 |
|---|---|---|
| [能量表](data/energy_enclosures.csv) | `n` 为粒子数，`energy_rank` 从 1 起算，`dimension` 取 1、2、3，`position` 为作者空间报告的构型编号，`U_lower` 和 `U_upper` 为向外舍入至小数点后 12 位的端点。 | Haoran Gu，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [check_catalogue.py](code/check_catalogue.py) | 从四份原始报告读取坐标和区间，核对空间与平面分类，输出换算表。 | Haoran Gu，[MIT License](code/LICENSE) |

## 复算

从作者网站取得 2020-10-30 版的四份文本，以原文件名放在同一目录 `reports/` 中。[五体空间](https://ww2.ii.uj.edu.pl/~zgliczyn/papers/cc-3d/cc-5b-3D.txt) · [六体空间](https://ww2.ii.uj.edu.pl/~zgliczyn/papers/cc-3d/cc-6b-3D.txt) · [五体平面](https://ww2.ii.uj.edu.pl/~zgliczyn/papers/cc-3d/rep5-2D.txt) · [六体平面](https://ww2.ii.uj.edu.pl/~zgliczyn/papers/cc-3d/rep6-2D.txt)

在本页所在目录用 CPython 3.13 运行。脚本只使用标准库。

```sh
python code/check_catalogue.py --reports reports --output recomputed.csv
```

程序逐粒子数报告全部驻点能量区间的分离，五体最低两项的 `position` 为 25、26，六体为 44、59。输出共 27 行数据。这里比较的是驻点势能；量子能级需要另行求解。

**引用**　Haoran Gu. 五、六电子经典驻点的能量区间，参考数据与复现程序，v1，2026。

本公开版本有 OpenAI Codex（GPT）参与。
