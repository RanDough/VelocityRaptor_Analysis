# Experimental Verification of Special Relativity via Computer Vision (`VelocityRaptor`)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv&logoColor=white)](https://opencv.org/)
[![NumPy & SciPy](https://img.shields.io/badge/NumPy%20%7C%20SciPy-Scientific%20Computing-orange)](https://numpy.org/)
[![Physics](https://img.shields.io/badge/Physics-Special%20Relativity-purple)](#theoretical-framework)

> **Coursework & Independent Quantitative Study:** *SIF3021 Cosmology and General Relativity* — Department of Physics, Universiti Malaya  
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

## Key Quantitative Findings

| Relativistic Phenomenon | Theoretical Model | Experimental Best-Fit / Measurement | Goodness of Fit / Agreement | Key Insight |
| :--- | :--- | :--- | :--- | :--- |
| **Length Contraction** | $\left(\frac{L}{L_0}\right)^2 = 1 - \beta^2$ | $\left(\frac{L}{L_0}\right)^2 = (0.97387 \pm 0.00182) - (0.97734 \pm 0.00222)\beta^2$ | **$R^2 = 0.9994$** ($\Delta m = 2.27\%$) | Exact adherence to Lorentz contraction in *Measured* mode across $0 \le \beta \le 0.9996$. |
| **Time Dilation** | $\left(\frac{\Delta t}{\Delta t'}\right)^2 = 1 - \beta^2$ | $\left(\frac{\Delta t}{\Delta t'}\right)^2 = (0.9984 \pm 0.0105) - (1.0073 \pm 0.0234)\beta^2$ | **$R^2 = 0.9989$** ($\Delta m = 0.73\%$) | Clocks collinear with motion follow $\Delta t' = \gamma \Delta t$ to within $<1\%$ error. |
| **Relativistic Aberration** | $w(\theta) = \frac{w_0\sqrt{1-\beta^2}}{1 - \beta\cos\theta}$ | Tested at $\beta \in \{0, 0.357, 0.587, 0.780\}$ | **$<10\%$ error** across FOV | Reproduces forward photon bunching ("headlight" cone) and rear compression in *Seen* mode. |
| **Relativity of Simultaneity** | $\Delta t' = \left(\frac{\Delta x}{c}\right)\frac{\beta}{\sqrt{1-\beta^2}}$ | $\Delta t' = (1.299 \pm 0.062)\frac{\beta}{\sqrt{1-\beta^2}} - 0.0239$ | **$R^2 = 0.905$** ($\Delta x = 3.90\text{ m}$ vs. $3.53\text{ m}$) | Successfully recovered true spatial door separation ($\Delta x_{\text{theory}} = 3.53 \pm 0.03\text{ m}$) purely from desynchronization timing. |
| **Relativistic Doppler Shift** | $\lambda_o = \lambda_s \sqrt{\frac{1 - \beta}{1 + \beta}}$ | $\lambda_o$ shifts from $600\text{ nm} \rightarrow 473\text{ nm}$ at $\beta = 0.983$ (vs. $60\text{ nm}$ UV) | Intentional clamping | Engine compresses high-$\beta$ blueshifts to keep wavelengths inside the visible human spectrum ($400\text{–}650\text{ nm}$). |

---

## Theoretical Framework

With $\beta = \frac{v}{c}$ and Lorentz factor $\gamma = \frac{1}{\sqrt{1-\beta^2}}$ ($c = 3.00\text{ m/s}$, $1\text{ grid tile} = 2.00\text{ m}$):

* **Length Contraction:**
  $$L = \sqrt{1 - \beta^2}\,L_0 \implies \left(\frac{L}{L_0}\right)^2 = 1 - \beta^2$$
* **Relativistic Aberration & 2D Lorentz Spatial Coordinate Transform:**
  $$x' = \frac{x_0 - \beta r}{\sqrt{1 - \beta^2}}, \qquad D(\theta) = \frac{\sqrt{1 - \beta^2}}{1 - \beta \cos\theta}$$
* **Relativistic Doppler Shift:**
  $$\lambda_o = \lambda_s \sqrt{\frac{1 \mp \beta}{1 \pm \beta}}$$
* **Time Dilation:**
  $$\Delta t' = \frac{\Delta t}{\sqrt{1 - \beta^2}}$$
* **Relativity of Simultaneity ($\Delta t = 0$ in rest frame):**
  $$\Delta t' = \frac{\Delta t - \beta \frac{\Delta x}{c}}{\sqrt{1 - \beta^2}} = \left(\frac{\Delta x}{c}\right)\frac{\beta}{\sqrt{1 - \beta^2}}$$

---

## Methodology & Computer Vision Pipeline

### 1. Length Contraction & Relativistic Kinematics (`Length_3.mov`)
* Extracted $120$ sequential frames ($15\text{ FPS}$, $0 \le v \le 2.9989\text{ m/s}$) using `cv2.VideoCapture`.
* Sampled 1D horizontal pixel intensity slices at $y = 200\text{ px}$ ($x \in [500, 2000]$), applied adaptive midpoint thresholding, and computed median tile widths $L$ per frame via `np.diff`.
* Reconstructed velocity-time kinematics $v(t)$, confirming Newtonian constant acceleration ($v = at$) at low $\beta$ transitioning asymptotically toward $c = 3.00\text{ m/s}$.

### 2. Relativistic Aberration & 2D Doppler Field Simulation (`FOV_Change.mov`)
* Used `scipy.signal.find_peaks` across horizontal pixel slices ($y = 400\text{ px}$) in *Seen* mode to measure local grid distortion widths against incoming photon angles $\cos\theta = \Delta x / \sqrt{\Delta x^2 + \Delta y^2}$.
* **Custom Engine Extension:** Built a 2D relativistic shader simulation (`TwoSlopeNorm` + custom IR-to-UV colormap) overlaying true relativistic Doppler shifts $D(\theta)$ onto the game's aberration geometry—visualizing the UV/IR "V-shaped" visibility cone at $\beta = 0.997$ that the base game omits.

### 3. Relativistic Doppler Shift (`Shift.mov`)
* Cropped RGB pixel intensities from a reference color block ($\lambda_s = 600\text{ nm}$ at $v = 0$) across $0 \le v \le 2.95\text{ m/s}$.
* Converted normalized RGB triplets to HLS color space (`colorsys.rgb_to_hls`) to map hue angles to optical wavelengths ($\lambda \in [400, 650]\text{ nm}$) and applied peak-filtering to remove boundary artifacts.

### 4. Time Dilation & Relativity of Simultaneity (`TD_*.mov`, `Sim_*.mov`)
* **Time Dilation (Level 42, $15\text{ FPS}$):** Measured proper time intervals $\Delta t = \Delta F / 15$ against world-frame clock readings $\Delta t'$ across $\beta \in \{0.257, 0.500, 0.697, 0.843\}$.
* **Relativity of Simultaneity (Level 14, $30\text{ FPS}$):** Measured frame delays $\Delta t' = \Delta F / 30$ between linked twin doors opening/closing across $\beta \in \{0.333, 0.500, 0.713, 0.830\}$, deriving the physical door spacing $\Delta x = m \cdot c = 3.897 \pm 0.186\text{ m}$ ($10\%$ from the geometric pixel measurement of $3.53 \pm 0.03\text{ m}$).

---

## Repository Structure

```text
VelocityRaptor_Analysis/
├── notebooks/
│   └── VelocityRaptor_Analysis.ipynb   # Full OpenCV extraction, regression & visualization code
├── Data/
│   ├── Length_3.csv                    # 120-point velocity, tile width, and β² dataset
│   ├── Aberration_0.csv                # Stationary control grid measurements (β = 0)
│   ├── Aberration_2.03.png             # Angular width distortion curve vs. cos(θ)
│   └── Aberration+Doppler_2.03.png     # 2D relativistic aberration + Doppler field overlay
├── report/
│   └── SIF3021_Assignment1_24005242.pdf # Full 40-page technical report & error analysis
├── requirements.txt
└── README.md
