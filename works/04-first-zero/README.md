# First-zero shifts of a spin–charge correlation in weakly coupled closed shells

Haoran Gu · Author preprint · v1 · 2026  
Academic correspondence: guhr2023@lzu.edu.cn

For a fixed filled oscillator shell in a three-dimensional isotropic trap, compare the first positive zeros of the same signed spin–charge correlation at matched coupling. As the coupling tends to zero with the screening wave number comparable to the bare-root wave number, the displacement determines one Fourier component of the prescribed interaction.

At $\lambda=10^{-12}$, radial enclosures establish at least one hollow–bare first-zero coincidence in each of the eight- and twenty-electron shells within the stated parameter intervals. The number of coincidences in either interval is open. The independent eight-electron calculation contracts 784 ordered pair combinations and certifies $D_E<0<D_H$ at one common wave number, $z=q^2/2=41.345243$, for $\kappa=65/16$. Experimental resolution would require an independent calibration of the interaction and probe.

| Material | Contents | Terms |
|---|---|---|
| [Paper](manuscript/main.pdf) · [TeX](manuscript/main.tex) · [bibliography](manuscript/references.bib) | English preprint and screening-scale figure | Haoran Gu, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Proof supplement](proof/proof.pdf) · [TeX](proof/proof.tex) | Chinese supplement giving the potential class, first-root exclusion, shell corrections and finite-parameter bounds | Haoran Gu, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Numerical certificates](data/) · [reproduction instructions](reproduction.md) | Radial root and threshold intervals, whole-interval estimates, independent Mehler calculation and signal bands | Haoran Gu, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Reproduction code](code/) | Inputs, computational entry points and figure generation | Haoran Gu, [MIT License](code/LICENSE) for the programs |

From `manuscript/`, run `latexmk -norc -xelatex -interaction=nonstopmode -halt-on-error main.tex`. From `proof/`, replace `main.tex` with `proof.tex`. The numerical instructions give the Python dependencies, physical parameters and expected outputs.

**Citation**　Haoran Gu. *First-zero shifts of a spin–charge correlation in weakly coupled closed shells*. Author preprint, v1, 2026.

This release was prepared with assistance from OpenAI Codex (GPT).
