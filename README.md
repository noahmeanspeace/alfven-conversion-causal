# Causal Connection and Radial Power Partition at the Kinetic–Inertial Alfvén Crossover

Code, computational certificates, and reproducibility artifacts accompanying the manuscript:

> **Causal Connection and Radial Power Partition at the Kinetic–Inertial Alfvén Crossover**  
> Xuhao Yang (College of Physics, Sichuan University, Chengdu, China)  
> ORCID: [0009-0004-8783-9788](https://orcid.org/0009-0004-8783-9788)  
> Target journal: *Physics of Plasmas*

## Abstract

Mode conversion from fast magnetosonic waves to shear Alfvén waves in a sheared magnetic field passes through a singular crossover when electron inertia balances the ion sound gyroradius, $d_e = \rho_s$. We analyze this crossover in a one-dimensional, cold-ion magnetic-shear slab with prescribed equilibrium current under both isothermal two-fluid and retarded Maxwellian parallel electron closures. In the isothermal fluid closure, the local inverse dispersion $d_{e0}^2 p_{SI}$ at the resonant center has no continuous joint limit as the nominal dispersive gap $g = (d_{e0}^2 - \rho_{s0}^2)/d_{e0}^2$ vanishes: along the causal complex-frequency path $\omega = \omega_*(1 + i\eta)$ ($\eta > 0$), taking $\eta \downarrow 0$ first gives $0$ whereas taking $g \to 0$ first gives $-1$, with the ray $\eta = c g$ ($g \downarrow 0$, $c > 0$) yielding $-2ic/(1 + 2ic)$; along the fixed real-frequency spatial path $x \to 0$, taking $x \to 0$ first gives $0$ whereas imposing $g = 0$ first gives $-4.2$ for the benchmark equilibrium. At fixed nonzero gap, projecting the full four-field Maxwell system onto the rotating field-aligned basis yields a driven Airy equation $V_{zz} - zV = F_*$ with constant fast-wave forcing and an $O(\ell)$ compact-interval propagator bound in the inner width $\ell = (d_0^2 |g|/\alpha)^{1/3}$, together with the physical port reflection factor $S_{phys} = i\operatorname{sgn}(g)$ and ordered attenuation limits $1$ and $0$ under complex affine detuning. Under the retarded Maxwellian closure, the fluid singularity disappears: rational series enclosures certify the central parallel dielectric coefficient to $16$ decimal digits, strict interior dissipation for $g < 1$ implies uniqueness of the cold-lead scattering problem and continuity of all power fractions across $g = 0$, and coherent two-port incidence obeys $S^\dagger S + W_e = I$ with reciprocity $S_{12} = S_{21}$. In the specified cold-lead slab at $g = 0$, unit left-incident fast-wave flux partitions into reflected fast power $0.52821720$, outgoing right shear power $4.40689 \times 10^{-6}$, and integrated parallel electron work $0.47177839$. Over $70$ gap samples in $[-0.8, 1]$, two independent spatial solvers agree to $4.81 \times 10^{-11}$ in incident-power units, with maximum energy-balance residual $6.01 \times 10^{-12}$.

## Repository Contents

- `results/`
- `scripts/`
- `src/`
- `tests/`

## License

Released under the MIT License (see `LICENSE`).
