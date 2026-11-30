# Reproducing the first-zero calculations

Python 3.13.7 with numpy 2.5.5, sympy 1.14.0, mpmath 1.3.0 and matplotlib 3.10.8 was used. Install the packages separately from their official Python package distributions: [NumPy](https://pypi.org/project/numpy/), [SymPy](https://pypi.org/project/sympy/), [mpmath](https://pypi.org/project/mpmath/), and [Matplotlib](https://pypi.org/project/matplotlib/). These third-party packages are not distributed here. No random sampling is used.

Oscillator length and energy are the units: q=kℓ₀, z=q²/2, λ=ℓ₀/a*B, and κ is in inverse oscillator lengths. N=2 binomial(J+3,3); D=S−3/4+3(C−1)/[4(N−1)], with self terms and all spin components. For x=κr, rv_E=(1+x/2)e⁻ˣ, rv_H=(1+2x/3+x²/6)e⁻ˣ. Potentials remain fixed during each scan. Rational interval endpoints in JSON and CSV are exact fractions. The supplied bare180.csv and bare200.csv supply the Coulomb root intervals used respectively for radial cutoffs 128 and 144.

Run from this directory. The following POSIX shell commands copy the distribution to a fresh `build` working directory and write all generated files there; `python` denotes the interpreter with the packages above. The two bare-root commands generate exactly the rows used by the finite calculations; the archived input CSVs also contain other coupling rows. The slab step reads the thresholds generated immediately before it. The plot reads the archived data in the working copy.

```sh
mkdir -p build/run
cp -R code data build/run/
cd build/run
python -B code/closed_zero/fock.py code/closed_zero/fock.json --grid 8192
for cutoff in 180 200; do
  python -B code/closed_zero/roots.py "code/closed_zero/bare${cutoff}.csv" --cutoff "$cutoff" --shells 1 2 --exponents 12
done
for shell in 1 2; do
  for cutoff in 128 144; do
    python -B code/screening_scale/finite_roots.py --shell "$shell" --cutoff "$cutoff"
  done
  python -B code/screening_scale/finite_roots.py --shell "$shell" --cutoff 144 --threshold
  python -B code/screening_scale/finite_slab.py --shell "$shell"
done
python -B code/screening_scale/mehler.py code/screening_scale/mehler_finite.json --mode finite
python -B code/screening_scale/mehler.py code/screening_scale/mehler_pilot.json --mode pilot
python -B code/screening_scale/signal_bands.py
python -B code/plot_scale.py
```

PowerShell 7 equivalent, from this directory, with the desired interpreter in `$py`:

```powershell
$py = 'python'
New-Item -ItemType Directory -Force build/run | Out-Null
Copy-Item code,data build/run -Recurse
Set-Location build/run
& $py -B code/closed_zero/fock.py code/closed_zero/fock.json --grid 8192
foreach ($cutoff in 180,200) {
  & $py -B code/closed_zero/roots.py "code/closed_zero/bare$cutoff.csv" --cutoff $cutoff --shells 1 2 --exponents 12
}
foreach ($shell in 1,2) {
  foreach ($cutoff in 128,144) { & $py -B code/screening_scale/finite_roots.py --shell $shell --cutoff $cutoff }
  & $py -B code/screening_scale/finite_roots.py --shell $shell --cutoff 144 --threshold
  & $py -B code/screening_scale/finite_slab.py --shell $shell
}
& $py -B code/screening_scale/mehler.py code/screening_scale/mehler_finite.json --mode finite
& $py -B code/screening_scale/mehler.py code/screening_scale/mehler_pilot.json --mode pilot
& $py -B code/screening_scale/signal_bands.py
& $py -B code/plot_scale.py
```
The radial commands generate root, endpoint, and entire-parameter-interval certificates. λ=10⁻¹²; the fixed κ values are 65/16 and 291/32 for N=8 and 69/16 for N=20. The threshold calculation uses two signed endpoints and the slab calculation includes the interpolation remainder, rules out earlier roots from the origin, and bounds the positive slope. Radial cutoffs are 128 and 144; omitted oscillator strengths, distinct-pair terms and the quadratic ground-state remainder enter the intervals. Positive moments use rational arithmetic and an initial width at most 10⁻⁴⁴⁰. The preceding Fock and bare commands regenerate the input rows needed by these calculations.

The independent Mehler finite run contracts 784 ordered pair combinations at z=41.345243, κ=65/16, λ=10⁻¹². It uses 55-digit mpmath interval arithmetic and 64-node polynomial quadrature with explicit tail and complex-disk remainder bounds; the ground-state remainder has half-width 6×10⁻²¹. Expected E and H intervals are respectively [−1.266862,−1.265661]×10⁻¹⁷ and [5.01168,5.13169]×10⁻¹⁹. The pilot mode uses six points and the same enclosure approach. The signal run uses κ=1, radial cutoff 160 and four couplings 10⁻¹², 10⁻¹⁰, 10⁻⁸, 10⁻⁶; the band has width Δq=4.376×10⁻⁶. For 10⁻⁸ its lower margin is 2.0719704523902728×10⁻¹⁶, while both intervals contain zero at 10⁻⁶. Its errors include the oscillator tail, distinct-pair contribution and finite-coupling state bounds. The Gaussian convolution bound in the paper additionally uses σkℓ₀≤2.49×10⁻⁷ and a tail weight below 3.422×10⁻¹⁷.

`data` contains the archived outputs for both cutoffs, threshold and slab certificates, independent Mehler finite and pilot results, and signal bands. The plot reads the archived 144-cutoff and threshold data and writes `code/crossover.pdf`; it plots the weak-limit curves and finite root enclosures. For N=8 cutoff 128 the archived output gives H=(41.34350702539086, 41.343507278710604) and E=(41.38940213993192, 41.38940232247114) at κ=65/16, and H=(41.483942560851574, 41.48394265025854), E=(41.720146130770445, 41.72014620155096) at κ=291/32. 

The state remainder uses the normalized state (φ−λu)/√(1+λ²‖u‖²), free reduced resolvent χ=A⁻¹QVφ, and bounds U=σ/(2−λ V̄), ‖u−χ‖≤λMU. Here σ bounds ‖QVφ‖ and A≥2 in the even singlet sector. The signal certificate intersects a direct error half-width λ²(2L_D MU+B U²) with the breathing-mode estimate λ²[2L_D MU+B(2|c|w+w²)], then divides by [1,1+λ²U²]. The latter uses B=15/7, w=½√(σ²−4c_lo²)+λMU, and c and g as evaluated in `signal_bands.py`. The threshold slab adds λ B p [27e⁻³/(6κ₋)]d²/8, with pair count p and interval width d; derivative bounds are also included. The output fields record the constituent bounds.

The signal JSON includes the Gaussian convolution result. It is recomputed by `signal_bands.py`: with m equal to the 10⁻⁸ band margin, Δq=4.376×10⁻⁶ and σq=2.49×10⁻⁷, the two-sided outside weight is bounded by T=2 exp[−Δq²/(8σq²)], using the rational upper exponential bound in the code. The returned lower margin is (1−T)m−(15/7)T, above 1.3387×10⁻¹⁶. This is a scalar-wave-number Gaussian centered on the band.

At λ=10⁻¹² and N=8, the bare-root endpoints for both cutoffs are 22197058213/536870912 and 11098529231/268435456.

