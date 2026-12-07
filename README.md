# Experimental Verification of Special Relativity via Image Recognition (`VelocityRaptor`)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv&logoColor=white)](https://opencv.org/)
[![NumPy & SciPy](https://img.shields.io/badge/NumPy%20%7C%20SciPy-Scientific%20Computing-orange)](https://numpy.org/)
[![Physics](https://img.shields.io/badge/Physics-Special%20Relativity-purple)](#theoretical-framework)

> **Coursework:** *SIF3021 Cosmology and General Relativity* — Department of Physics, Universiti Malaya  
> **Author:** Saran Kumar

---

## Overview

In everyday life, relativistic effects remain imperceptible because macroscopic velocities are negligible relative to the vacuum speed of light ($c \approx 3.00 \times 10^8\text{ m/s}$). **Velocity Raptor** (TestTubeGames) simulates a world where the speed of light is lowered to **$c = 3.00\text{ m/s}$**, making relativistic kinematics directly observable at walking speeds.

This repository presents an end-to-end **computer vision and statistical physics pipeline** built in Python (`OpenCV`, `NumPy`, `SciPy`, `Pandas`, `Matplotlib`) to extract frame-by-frame spatial, temporal, and spectral telemetry from high-resolution gameplay recordings ($2278 \times 1432$) and benchmark the game engine's physics against analytical Lorentz transformations across five phenomena:

1. **Length Contraction**
2. **Relativistic Aberration (Terrell–Penrose Visual Distortion)**
3. **Relativistic Doppler Shift**
4. **Time Dilation**
5. **Relativity of Simultaneity**

---
## TL;DR & Key Findings

- **Length Contraction (`R² = 0.9994`):** Measuring grid tile widths across $120$ sequential frames ($0 \le v \le 2.9989\text{ m/s}$) in *Measured* mode yields $(L/L_0)^2 = (0.97387 \pm 0.00182) - (0.97734 \pm 0.00222)\beta^2$, matching the theoretical $(L/L_0)^2 = 1 - \beta^2$ law within **`2.27%`** on the slope and **`2.61%`** on the intercept.
- **Time Dilation (`R² = 0.9989`):** Comparing proper time intervals $\Delta t$ against world-frame clock readings $\Delta t'$ across $\beta \in \{0.2567, 0.5000, 0.6967, 0.8433\}$ yields $(\Delta t / \Delta t')^2 = (0.9984 \pm 0.0105) - (1.0073 \pm 0.0234)\beta^2$—agreeing with $\Delta t' = \gamma \Delta t$ to **`0.73%`** on the gradient and **`0.16%`** on the intercept for clocks collinear with motion.
- **Relativistic Aberration (`< 10%` Error Across FOV):** In *Seen* mode, photon trajectories bunch forward into a relativistic "headlight" cone, stretching squares ahead ($\cos\theta > 0$) and compressing squares behind ($\cos\theta < 0$) in close agreement with $w(\theta) = \frac{w_0\sqrt{1-\beta^2}}{1 - \beta\cos\theta}$ across $\beta \in \{0, 0.3567, 0.5867, 0.7800\}$.
- **Relativity of Simultaneity (`10%` Geometric Recovery):** Measuring the frame delay $\Delta t'$ between two linked doors opening and closing across $\beta \in \{0.333, 0.500, 0.713, 0.830\}$ produced a linear fit $\Delta t' = (1.299 \pm 0.062)\frac{\beta}{\sqrt{1-\beta^2}} - 0.0239$ ($R^2 = 0.905$), recovering an experimental door separation of $\Delta x = (3.897 \pm 0.186)\text{ m}$ vs. the direct pixel measurement of $\Delta x_{\text{theory}} = (3.53 \pm 0.03)\text{ m}$.
- **Intentional Doppler Spectrum Clamping:** While a source block at $\lambda_s = 600\text{ nm}$ theoretically blueshifts to **`60 nm` (Extreme UV)** at $\beta = 0.98$, the game engine compresses high-speed shifts to **`473 nm` (visible blue)** so players can still see objects at near-light speeds.
- **Relativistic Kinematics & Custom 2D Shader Simulation:** Reconstructing $v(t)$ from frame telemetry confirmed Newtonian constant acceleration ($v = at$) at low $\beta$ asymptotically approaching $c = 3.00\text{ m/s}$. We also built a custom 2D aberration + Doppler shader overlay demonstrating the invisible UV/IR "V-shaped" visibility cone at $\beta = 0.997$ that the base game omits.

---
## Methodology

1. **Gameplay Capture & Frame Extraction:**
   - Recorded uncompressed gameplay sessions on macOS at $2278 \times 1432$ resolution (`15 FPS` for Length Contraction, Aberration, and Time Dilation; `30 FPS` for Relativity of Simultaneity) with $c = 3.00\text{ m/s}$ and $1\text{ grid square} = 2.00\text{ m}$.
   - Extracted individual frames via `cv2.VideoCapture` into grayscale and RGB matrices.
2. **Spatial & Angular Edge Detection:**
   - **Length Contraction:** Sampled 1D horizontal pixel slices at $y = 200\text{ px}$ ($x \in [500, 2000]$), applied adaptive midpoint thresholding, and computed median tile widths $L$ per frame via `np.diff`.
   - **Relativistic Aberration:** Used `scipy.signal.find_peaks` along $y = 400\text{ px}$ in *Seen* mode to locate tile boundaries and computed incoming photon angles $\cos\theta = \Delta x / \sqrt{\Delta x^2 + \Delta y^2}$ relative to the observer's coordinates.
3. **Spectral Wavelength Extraction (Doppler Shift):**
   - Cropped frame rows isolating a stationary target color block ($\lambda_s = 600\text{ nm}$ at $v = 0$) along a head-on trajectory across $0 \le v \le 2.95\text{ m/s}$ to read observed wavelengths $\lambda_o$ directly.
   - Prototyped an automated RGB-to-wavelength extraction script using HLS hue conversion (`colorsys.rgb_to_hls`) and `find_peaks` boundary filtering for multi-block color strips.
4. **Lorentz Transformation Benchmarking:**
   - Evaluated experimental slopes, y-intercepts, standard uncertainties ($\Delta m, \Delta c$), and coefficients of determination ($R^2$) against analytical special relativity equations:

$$L = \sqrt{1 - \beta^2}\,L_0, \qquad D(\theta) = \frac{\sqrt{1 - \beta^2}}{1 - \beta\cos\theta}, \qquad \lambda_o = \lambda_s\sqrt{\frac{1 \mp \beta}{1 \pm \beta}}, \qquad \Delta t' = \frac{\Delta t}{\sqrt{1 - \beta^2}}, \qquad \Delta t'_{\text{sim}} = \left(\frac{\Delta x}{c}\right)\frac{\beta}{\sqrt{1 - \beta^2}}$$

> **Note on Game Modes:** VelocityRaptor implements three distinct physics renderers: **`Normal`** (classical Newtonian mechanics), **`Measured`** (uniform Lorentz contraction and time dilation centered on the player), and **`Seen`** (finite light-travel-time rendering producing relativistic aberration cones, though without full-screen Doppler color shifting).

---

## Result Summary

### 1. Linear Regression & Fit Validation Summary

| Experiment | Linearized Model ($y = mx + c$) | Theoretical Slope ($m$) | Experimental Slope ($m$) | Theoretical Intercept ($c$) | Experimental Intercept ($c$) | $R^2$ | Regression Plot |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Length Contraction** | $(L/L_0)^2 = 1 - \beta^2$ | `-1.00000` | `-0.97734 ± 0.00222` (`2.27%` err) | `1.00000` | `0.97387 ± 0.00182` (`2.61%` err) | `0.9994` |![Length Contraction Plot](Data/Length_3.png)|
| **Time Dilation** | $(\Delta t/\Delta t')^2 = 1 - \beta^2$ | `-1.0000` | `-1.0073 ± 0.0234` (`0.73%` err) | `1.0000` | `0.9984 ± 0.0105` (`0.16%` err) | `0.9989` |![Time Dilation Plot](Data/TD.png)
| **Relativity of Simultaneity** | $\Delta t' = \left(\frac{\Delta x}{c}\right)\frac{\beta}{\sqrt{1-\beta^2}}$ | `1.177 s` ($\Delta x / c$) | `1.299 ± 0.062 s` (`10.0%` err) | `0.0000` | `-0.0239` | `0.9050` |![Simultaneity Plot](Data/Sim.png)

### 2. Relativistic Aberration Across Viewing Angles (`Seen` Mode)

| Velocity ($v$) | $\beta = v/c$ | Rear-Most Tile($\cos\theta \approx -0.97$) | Forward-Most Tile ($\cos\theta \approx +0.94$) | Observed Angular Distortion |
| :--- | :---: | :---: | :---: | :---: |
| **`0.00 m/s`** *(Control)* | `0.0000` | `147 px` (Theory: `148 px`) | `147 px` (Theory: `148 px`) | Uniform grid across all angles |
| **`1.07 m/s`** | `0.3567` | `103 px` (Theory: `102.9 px`, `0.06%` err) | `205 px` (Theory: `205.9 px`, `0.44%` err) | Mild forward stretching & rear compression |
| **`1.76 m/s`** | `0.5867` | `76 px` (Theory: `76.4 px`, `0.52%` err) | `266 px` (Theory: `266.5 px`, `0.19%` err) | Pronounced grid curvature toward player |
| **`2.34 m/s`** | `0.7800` | `59 px` (Theory: `52.7 px`, `11.95%` err) | `340 px` (Theory: `346.5 px`, `1.88%` err) | Strong relativistic headlight cone formation |


### 3. Time Dilation Data (`Measured` Mode, Level 42 at `15 FPS`)

| Velocity ($v$) | $\beta$ | $\beta^2$ | Frame Window ($F_i \to F_f$) | Proper Time ($\Delta t$) | Relativistic Time ($\Delta t'$) | $\Delta t / \Delta t'$ | $(\Delta t / \Delta t')^2$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.77 m/s`** | `0.2567` | `0.0659` | `17 → 197` (`180 frames`) | `12.0 s` | `12.4 s` | `0.97` | `0.94` |
| **`1.50 m/s`** | `0.5000` | `0.2500` | `9 → 189` (`180 frames`) | `12.0 s` | `13.9 s` | `0.86` | `0.74` |
| **`2.09 m/s`** | `0.6967` | `0.4854` | `5 → 95` (`90 frames`) | `6.0 s` | `8.4 s` | `0.71` | `0.50` |
| **`2.53 m/s`** | `0.8433` | `0.7112` | `3 → 63` (`60 frames`) | `4.0 s` | `7.4 s` | `0.54` | `0.29` |


### 4. Relativity of Simultaneity Data (Level 14 Twin Doors at `30 FPS`)

| Velocity ($v$) | $\beta$ | $\frac{\beta}{\sqrt{1-\beta^2}}$ | Frame Window ($F_i \to F_f$) | World-Frame Interval ($\Delta t$) | Observer Door Delay ($\Delta t'$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`1.00 m/s`** | `0.3333` | `0.353` | `127 → 141` (`14 frames`) | `0.0 s` *(Simultaneous)* | `0.467 s` |
| **`1.50 m/s`** | `0.5000` | `0.577` | `89 → 109` (`20 frames`) | `0.0 s` *(Simultaneous)* | `0.667 s` |
| **`2.14 m/s`** | `0.7133` | `1.017` | `47 → 87` (`40 frames`) | `0.0 s` *(Simultaneous)* | `1.333 s` |
| **`2.49 m/s`** | `0.8300` | `1.488` | `34 → 91` (`57 frames`) | `0.0 s` *(Simultaneous)* | `1.900 s` |

- **Recovered Door Separation:** $\Delta x = m \cdot c = (1.299 \pm 0.062)\text{ s} \times 3.00\text{ m/s} = (3.897 \pm 0.186)\text{ m}$
- **Direct Pixel Measurement:** $\Delta x_{\text{theory}} = \frac{2\text{ m}}{145\text{ px}} \times 256\text{ px} = (3.53 \pm 0.03)\text{ m}$ (`10.0%` difference)


### 5. Doppler Shift Sample Comparison ($\lambda_s = 600\text{ nm}$, Full 59-Point Dataset in `Report.pdf`)

| Velocity ($v$) | $\beta = v/c$ | Experimental $\lambda_o$ (`±1 nm`) | Theoretical $\lambda_o$ (`nm`) | Observation |
| :--- | :---: | :---: | :---: | :--- |
| **`0.00 m/s`** | `0.000` | `600 nm` | `600 nm` | Stationary rest wavelength baseline |
| **`0.77 m/s`** | `0.257` | `582 nm` | `461 nm` | Engine begins compressing blueshift rate |
| **`1.53 m/s`** | `0.510` | `565 nm` | `342 nm` | Theory enters UV; game remains in green-yellow |
| **`2.34 m/s`** | `0.780` | `538 nm` | `211 nm` | Clamped within visible spectrum |
| **`2.95 m/s`** | `0.983` | `473 nm` | `56 nm` | Terminates in visible blue instead of Extreme UV |


### 6. Custom Relativistic Visualizations

#### Relativistic Aberration + 2D Doppler Shift Overlay
|`v = 1.07 m/s`, `β = 0.357`|`v = 2.03 m/s`, `β = 0.677`|`v = 2.99 m/s`, `β = 0.997`|
| :---: | :---: | :---: |
|![1.07](Data/Aberration+Doppler_1.07.png)|![2.03](Data/Aberration+Doppler_2.03.png)|![2.99](Data/Aberration+Doppler_2.99.png)|

---
## Limitations & Future Work

- **Discrete Clock Resolution:** In-game clocks display integer seconds without decimal places, requiring sub-tile position interpolation for $\Delta t'$.
- **Hitbox Timing:** Character hitbox triggering introduces a `~10%` offset in twin-door simultaneity measurements.
- **Off-Axis Time Dilation:** Off-axis clocks in *Measured* mode deviate from the pure 1D $\Delta t' = \gamma \Delta t$ relation and require full 2D angular Lorentz transformations incorporating $\cos\theta$.
- **Next Steps:** Extend the automated RGB-to-wavelength extraction pipeline to track passing color blocks dynamically across arbitrary angles $\theta$ rather than head-on trajectories, and combine full-screen Doppler shading with *Seen* mode geometry.

```text
VelocityRaptor_Analysis/
├── VelocityRaptor_Analysis.ipynb       # Full OpenCV extraction, regression & visualization code
├── Data/
│   ├── Length_3.csv                    # 120-point velocity, tile width, and β² dataset
│   ├── Length_3.png                    # Length Contraction Regression
│   ├── TD.png                          # Time Dilation Regression
│   ├── Sim.png                         # Simultaneity Regression
│   ├── Aberration_*.csv                # Stationary control grid measurements (β = 0)
│   ├── Aberration_*.png                # Angular width distortion curve vs. cos(θ)
│   ├── Aberration+Doppler_*.png        # 2D relativistic aberration + Doppler field overlay
│   └── Doppler/Plot/                   # Doppler Shift Plots
│   
├── Report.pdf                          # Full 40-page technical report & error analysis
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## Quick Start

```bash
git clone https://github.com/RanDough/VelocityRaptor_Analysis
cd VelocityRaptor_Analysis
pip install -r requirements.txt
jupyter notebook VelocityRaptor_Analysis.ipynb   
```

## License

MIT License - see [LICENSE](LICENSE) file for details

## References

1. Velocity raptor. (2024). Testtubegames.Com. https://www.testtubegames.com/velocityraptor.html
2. Wikipedia Contributors. (2019, December 17). Relativity of simultaneity. Wikipedia; Wikimedia Foundation. https://en.wikipedia.org/wiki/Relativity_of_simultaneity
3. Ling, S. J., Sanny, J. and Moebs, W. (2016). University Physics V olume 3, chapter 5. OpenStax.
4. Wikipedia Contributors. (2025, February 1). Relativistic aberration. Wikipedia; Wikimedia Foundation. https://en.wikipedia.org/wiki/Relativistic_aberration
5. O'Connor, John J.; Robertson, Edmund F. (1996), "Special relativity", Maths History, University of St Andrews, retrieved 2026-05-31
6. Miller, Arthur I. (1981). Albert Einstein's Special Theory of Relativity: Emergence (1905) and Early Interpretation (1905–1911). Reading, Massachusetts: Addison–Wesley. ISBN 978-0-201-04679-3
