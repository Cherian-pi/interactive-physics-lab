# Interactive Physics Lab

A physics simulation app built with Python and Streamlit, covering topics from projectile motion to the cosmic microwave background.

**Live app: [interactivephysicslab.com](https://interactivephysicslab.com)**

---

## Overview

I started this project with a few simulations in mechanics and electromagnetism. It now has 63, sorted by topic.

In most of them you can drag things around and watch what happens. Throw a planet too fast and it leaves its star. Put a third filter between two crossed ones and the light comes back.

---

## Simulation Preview

[![Home page](assets/screenshots/home.jpg)](https://interactivephysicslab.com)

*The home page, where you can search or filter the simulations.*

[![Orbital Motion](assets/screenshots/simulation.jpg)](https://interactivephysicslab.com/?sim=orbital-motion)

*Orbital Motion. The two shaded areas are equal, which is Kepler's second law.*

---

## Physics Domains

### Mechanics
Projectile Motion, Forces on a Slope, Oscillations, Orbital Motion, Circular Motion, Fluid Flow, Double Pendulum, Coupled Pendulums, Collisions and Momentum, Rolling Race, Gyroscope, Buoyancy and Density

### Electrodynamics
Electric Field, Circuit Builder, Capacitors, Magnetic Fields, Lorentz Force, LCR Circuit, EM Wave Propagation, Electromagnetic Induction

### Nuclear Physics
Radioactive Decay, Binding Energy, Nuclear Fission, Nuclear Fusion, Radiation Shielding

### Atomic Physics
Atomic Transitions, Rutherford Scattering, Hydrogen Orbitals

### Modern Physics
Double Slit, Photoelectric Effect, Compton Scattering, Quantum Tunnelling, Particle in a Box, Electron Spin, Semiconductors, Special Relativity, Be the Observer

### Waves
Waves Superposition, Fourier Optics, Wave Interference, Standing Waves and Sound, Lenses and Images, Refraction and Prisms, Polarisation, Doppler Effect

### Thermodynamics
Ideal Gas, Heat Conduction, States of Matter, Entropy and Diffusion, Brownian Motion, Magnet and the Ising Model, Heat Engine, Blackbody Radiation

### Astrophysics and Cosmology
Expanding Universe, CMB Power Spectrum, Baryon Acoustic Oscillations, Dark Energy and Quintessence, Growth of Structure, Galaxy Rotation Curves, Gravitational Lensing, Gravitational Waves, Black Hole Light Bending

### Data Analysis
Physics Data Dashboard, for plotting and fitting your own CSV files

---

## Features

- Drag objects or use the sliders, and the numbers and graphs update as you go
- Challenges to try in every simulation except the data dashboard
- Three quiz questions and a printable one-page worksheet for every simulation
- Finished challenges and quiz scores are saved in your browser, with no account needed
- Some simulations also have a Detailed lab, with more plots and settings

---

## For Teaching

The simulations can be used in a lesson or for self-study. Each one has its own link, so you can send a class straight to the right page. The worksheets have the answers at the bottom, below a line where you can cut them off.

The questions are in `content/questions.txt`. If you change them, make the worksheets again with:

```bash
pip install "reportlab<5"
python utils/make_worksheets.py
```

---

## Data Used

- CMB Power Spectrum: Planck 2018, with model curves from CAMB
- Baryon Acoustic Oscillations: DESI DR2
- Galaxy Rotation Curves: NGC 3198, from Karukes, Salucci and Gentile (2015)

---

## Run Locally

```bash
git clone https://github.com/Cherian-pi/interactive-physics-lab.git
cd interactive-physics-lab
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

## Project Structure

```
interactive-physics-lab/
├── app.py                # main Streamlit app
├── requirements.txt      # Python packages
├── modules/              # the simulations, sorted by topic
├── utils/                # shared drawing, quiz and worksheet code
├── content/              # quiz and worksheet questions
└── assets/               # pictures and worksheet PDFs
```

---

## Author

**Cherian P Ittyipe**  
Physics and Astrophysics Graduate, working mainly on cosmology and computational physics

[Website](https://interactivephysicslab.com) • [GitHub](https://github.com/Cherian-pi) • [LinkedIn](https://www.linkedin.com/in/cherianpittyipe/) • [Email](mailto:cherianpittyipe@outlook.com)
