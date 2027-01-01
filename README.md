# Interactive Physics Lab

Physics makes more sense when you can play with it. This is a collection of 63 simulations you can drag, tilt, heat up and crash together, and see what happens.

**Try it here: [interactivephysicslab.com](https://interactivephysicslab.com)**

![The home page](assets/screenshots/home.jpg)

## What's inside

- **Mechanics**: projectiles, orbits, collisions, gyroscopes and more
- **Electrodynamics**: circuits, magnets, capacitors and light waves
- **Nuclear and atomic physics**: decay, fission, fusion and electron clouds
- **Modern physics**: double slit, electron spin, semiconductors and relativity
- **Waves and optics**: sound, lenses, prisms and polarisation
- **Thermodynamics**: gases, heat engines, entropy and magnets
- **Astrophysics and cosmology**: black holes, gravitational waves, dark matter and the CMB

Almost every simulation has a few challenges to try, a short quiz, and a one-page worksheet to print for class. Your progress is saved in your browser, so there's no account to make.

## Run it on your computer

```bash
git clone https://github.com/Cherian-pi/interactive-physics-lab.git
cd interactive-physics-lab
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

## Changing the questions

The quizzes and worksheets all come from `content/questions.txt`. After you edit it, run `python utils/make_worksheets.py` to make the worksheets again (you'll need `pip install "reportlab<5"`).

## Where the data comes from

- **CMB Power Spectrum**: Planck 2018, with model curves made using CAMB
- **Baryon Acoustic Oscillations**: DESI DR2
- **Galaxy Rotation Curves**: NGC 3198, from Karukes, Salucci and Gentile (2015)

Each simulation lists its equations, and the newer ones also say what has been simplified.

## About me

I'm Cherian P Ittyipe, a physics and astrophysics graduate. I mostly work on cosmology, and I built this because I like seeing how things work.

Found a mistake or have an idea? [Email me](mailto:cherianpittyipe@outlook.com) or find me on [GitHub](https://github.com/Cherian-pi) and [LinkedIn](https://www.linkedin.com/in/cherianpittyipe/).
