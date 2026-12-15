# My Maxwell Homework 🎄

> “Go wild in the Maxwell solver. Implement something cool.”

I gave my students one last assignment before Christmas. It seemed only fair to submit my own homework.

<p align="center">
  <img src="assets/preview.png" width="420" alt="Three glowing waveguides on a Christmas tree with a golden snowflake and three gifts labelled DPS, DNZ and DNG">
</p>

## Light up the tree

With Python 3.10+ in a fresh virtual environment, run these commands from the repository folder.

```sh
python -m pip install -r requirements.txt
python MaxwellHomework.py --still 20.59
```

Open `MaxwellHomework.png`. The time is in carrier periods. Try `--still 3` to catch the first pulses.

To render the 12-second animation, install FFmpeg with `libx264` on your PATH and run `python MaxwellHomework.py`. This writes `MaxwellHomework.mp4` at 1080 × 1350 and 30 fps. Each run replaces the corresponding output file.

Keep `assets/fonts/` beside the script when copying the project. Pillow loads Playfair Display, Caveat Bold and DejaVu Sans directly from this folder. No system font installation or network connection is needed for rendering.

## What lights up?

A 2D finite-difference time-domain (FDTD) solver updates Ex, Ey and Hz on a Yee grid. Three Gaussian pulses excite curved dielectric waveguides. Each guide has a positive-index core surrounded by a different material.

| Tier | Material | Relative ε and μ at the carrier | Index |
| --- | --- | --- | --- |
| Top | Double positive (DPS) | ε = 2.25, μ = 1 | 1.5 |
| Middle | Double near zero (DNZ) | ε ≈ μ ≈ 0 | ≈ 0 |
| Bottom | Double negative (DNG) | ε ≈ μ ≈ −1 | ≈ −1 |

The last two rows give approximate real parts. Auxiliary differential equations (ADEs) model the electric and magnetic Drude responses. The snowflake branches have a direction-dependent electric response. The baubles and gift boxes also interact with the field. The bows are strictly decorative.

Brightness follows the total magnetic field envelope, with a touch of phase and glow. The colours are for illustration. Thin branches span only a few grid cells, so treat this as a teaching demo.

## The problem

How does a pulse travel along a curved dielectric guide when we change the surrounding medium? The tree puts three examples in one domain. The guides differ in length, curvature and excitation time, and can couple through the surrounding field. To isolate the effect of the material, keep one guide fixed and vary its cladding between runs.

The 2D $`\mathrm{TE}_z`$ fields start at zero. We use units with $`c=\epsilon_0=\mu_0=\lambda_0=1`$, so $`\omega_0=2\pi`$. The domain has $`280\times325`$ cells, spacing $`h=0.04`$ and time step $`\Delta t=0.65h/\sqrt{2}`$. The upper 25 rows extend the domain above the visible frame to keep the top snowflake clear of the absorbing layer. The guide cores and baubles have $`\epsilon_r=4`$ and $`\mu_r=1`$.

![Yee grid with electric fields on edges, magnetic field at the centre and staggered time levels](assets/yee.svg)

## Maxwell equations, Drude currents and the Yee update

### Fields and sources

With no variation along $`z`$, write $`H=H_z`$, $`K=K_z`$ and $`\mathbf E=(E_x,E_y)`$. Inside the domain the solver advances

```math
\begin{aligned}
\partial_t H &= \partial_y E_x-\partial_x E_y-K+f,\\
\epsilon_\infty\partial_t E_x &= \partial_y H-J_x,\\
\epsilon_\infty\partial_t E_y &= -\partial_x H-J_y.
\end{aligned}
```

The source $`f`$ sums three localised pulses. For each pulse, $`\mathbf r`$ is displacement from the driven end of the guide and $`\mathbf d`$ is the inward tangent there. The delays $`\tau`$ are 3, 5 and 7 periods from bottom to top.

```math
f_\tau=\exp\left(-\frac{|\mathbf r|^2}{0.2^2}-\frac{(t-\tau)^2}{2(1.6)^2}\right)
\exp\left[i\omega_0(1.7\mathbf d\cdot\mathbf r-t)\right].
```

### Material response

The auxiliary electric and magnetic currents obey

```math
\partial_t\mathbf J+\gamma\mathbf J=(S\mathbf I+\mathbf T)\mathbf E,
\qquad \partial_t K+\gamma K=SH.
```

Set $`\gamma=0.003\omega_0`$ and $`Q=\omega_0^2+\gamma^2`$. The scalar strength $`S`$ is zero in ordinary dielectrics, $`Q`$ in DNZ and $`2Q`$ in DNG. With the convention $`e^{-i\omega t}`$, the isotropic response is

```math
\epsilon_r=\epsilon_\infty-\frac{S}{\omega(\omega+i\gamma)},
\qquad \mu_r=1-\frac{S}{\omega(\omega+i\gamma)}.
```

Only the snowflakes have a nonzero tensor. Each branch uses $`S=0`$, $`\epsilon_\infty=1`$ and $`\mathbf T=2Q\mathbf p\mathbf p^{\mathsf{T}}`$ with $`\mathbf p`$ normal to that branch. At the carrier the real parts of the principal permittivities are +1 along the branch and −1 across it.

### One call to step()

Let $`D_x,D_y`$ be centred differences between neighbouring samples on the staggered grid. For example, at the cell centre $`D_yE_x=(E_x^{\mathrm{top}}-E_x^{\mathrm{bottom}})/h`$. Set $`a=(1-\gamma\Delta t/2)/(1+\gamma\Delta t/2)`$ and $`b=\Delta t/(1+\gamma\Delta t/2)`$. Away from the absorbing layer the updates are

```math
\begin{aligned}
K^n &= aK^{n-1}+bSH^{n-1/2},\\
H^{n+1/2} &= H^{n-1/2}+\Delta t(D_y E_x^n-D_x E_y^n-K^n+f^n),\\
\mathbf J^{n+1/2} &= a\mathbf J^{n-1/2}+b\,\mathcal A(\mathbf E^n),\\
E_x^{n+1} &= E_x^n+\frac{\Delta t}{\epsilon_x}(D_y H^{n+1/2}-J_x^{n+1/2}),\\
E_y^{n+1} &= E_y^n-\frac{\Delta t}{\epsilon_y}(D_x H^{n+1/2}+J_y^{n+1/2}).
\end{aligned}
```

The code averages $`\epsilon_\infty`$ and $`S`$ onto each electric edge. The operator $`\mathcal A`$ adds the edgewise scalar term to the tensor response. For the latter, average the two electric components to the cell centre, apply $`\mathbf T`$, then average each component back to its edges.

In the outer 1.1 wavelengths a cubic damping profile attenuates fields and currents. Tangential electric fields stay zero at the outer boundary. Some reflections can remain.

## Your turn

Change `delays` from `(3.0, 5.0, 7.0)` to `(7.0, 5.0, 3.0)` near the top of the script. Before rendering the early frame again, predict which garland will have the strongest field at that time.

*Submitted by the lecturer.*

## License

Code and documentation © 2026 hardware-numerics, released under the [MIT license](LICENSE). 
The bundled fonts retain their own licences. 
See [Playfair Display](assets/fonts/playfair-display-OFL.txt), [Caveat](assets/fonts/caveat-OFL.txt) and [DejaVu Sans](assets/fonts/DejaVu-LICENSE.txt).
