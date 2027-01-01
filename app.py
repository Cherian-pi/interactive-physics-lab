from importlib import import_module
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from utils.canvas import show_canvas
from utils.learning import show_learning, show_progress

st.set_page_config(
    page_title="Interactive Physics Lab",
    page_icon="assets/icon.png",
    layout="wide"
)


def run_simulation(name, module, script=None):
    if script:
        view = st.segmented_control("View", ["Interactive", "Detailed lab"], default="Interactive", key=f"view_{name}")
        if view != "Detailed lab":
            st.title(name)
            show_canvas(Path(__file__).parent / "modules" / script)
            show_learning(slug(name), name)
            return

    lab = import_module(f"modules.{module}")
    if hasattr(lab, "run"):
        lab.run()
    else:
        lab.render()
    if not script:
        show_learning(slug(name), name)


SIMULATIONS = {
    "Mechanics": {
        "Projectile Motion": ("Aim, launch and hit a target on four worlds.", "gravity range air resistance moon trajectory", "mechanics.projectile_motion", "mechanics/projectile_motion.js"),
        "Forces on a Slope": ("Tilt a ramp until the block slips.", "friction newton inclined plane normal reaction weight coefficient static kinetic ramp", "mechanics.slope_forces"),
        "Oscillations": ("Pull a spring or pendulum and let it go.", "shm damping resonance period spring pendulum", "mechanics.oscillations", "mechanics/oscillations.js"),
        "Orbital Motion": ("Throw a planet around its star.", "gravity kepler ellipse escape velocity satellite", "mechanics.orbital_motion", "mechanics/orbital_motion.js"),
        "Circular Motion": ("Take bends and loops without losing grip.", "centripetal force banked road roller coaster loop g-force friction", "mechanics.circular_motion"),
        "Fluid Flow": ("Steer a stream with sources, sinks and vortices.", "velocity bernoulli pressure vortex", "mechanics.fluid_flow", "mechanics/fluid_flow.js"),
        "Double Pendulum": ("Watch two almost identical swings part ways.", "chaos energy", "mechanics.double_pendulum"),
        "Coupled Pendulums": ("Watch a swing pass from one pendulum to the next.", "normal modes springs beats resonance energy transfer oscillation eigenvalue", "mechanics.coupled_pendulums"),
        "Collisions and Momentum": ("Throw two pucks together and see what survives.", "elastic inelastic kinetic energy impulse crash conservation", "mechanics.collisions"),
        "Rolling Race": ("Race a ball, a disc and a hoop down a slope.", "rotation moment of inertia friction angular torque slope ramp spin", "mechanics.rolling"),
        "Gyroscope": ("Spin a wheel and watch it refuse to fall.", "precession nutation angular momentum torque spinning top rotation", "mechanics.gyroscope"),
        "Buoyancy and Density": ("Drop blocks into liquids to see what floats.", "archimedes upthrust float sink pressure ship", "mechanics.buoyancy"),
    },
    "Electrodynamics": {
        "Electric Field": ("Drag charges and see the field respond.", "potential dipole coulomb equipotential voltage", "electrodynamics.electric_field", "electrodynamics/electric_field.js"),
        "Circuit Builder": ("Build your own circuits and light the bulbs.", "electricity series parallel battery bulb resistor switch ohm kirchhoff current voltage voltmeter", "electrodynamics.circuit_builder"),
        "Capacitors": ("Charge two plates and pull them apart.", "capacitance dielectric rc circuit charge discharge time constant voltage energy spark", "electrodynamics.capacitor"),
        "Magnetic Fields": ("Turn currents into magnets and map the field.", "wire coil solenoid biot savart ampere compass electromagnet loop force between wires", "electrodynamics.magnetic_fields"),
        "Lorentz Force": ("Bend a charged particle with E and B fields.", "magnetic field cyclotron velocity selector", "electrodynamics.lorentz_force", "electrodynamics/lorentz_force.js"),
        "LCR Circuit": ("Tune a circuit to its resonant frequency.", "rlc resonance resistor capacitor inductor ac current electricity", "electrodynamics.rlc_circuits", "electrodynamics/circuits.js"),
        "EM Wave Propagation": ("Turn a light wave around in 3D.", "polarisation electromagnetic glass reflection refraction", "electrodynamics.em_wave_propagation", "electrodynamics/em_wave_propagation.js"),
        "Electromagnetic Induction": ("Push a magnet through a coil to light a bulb.", "faraday lenz generator flux voltage electricity magnetism", "electrodynamics.induction"),
    },
    "Nuclear Physics": {
        "Radioactive Decay": ("Find the half-life of a mystery isotope.", "alpha beta gamma carbon dating radiation", "nuclear.radioactive_decay", "nuclear/radioactive_decay.js"),
        "Binding Energy": ("Explore the chart of nuclei and see which are stable.", "fusion fission mass defect stability iron", "nuclear.binding_energy", "nuclear/binding_energy.js"),
        "Nuclear Fission": ("Keep a reactor critical with control rods.", "chain reaction neutron uranium moderator", "nuclear.nuclear_fission", "nuclear/nuclear_fission.js"),
        "Nuclear Fusion": ("Heat a plasma until it burns by itself.", "tokamak iter sun deuterium tritium ignition lawson energy", "nuclear.nuclear_fusion"),
        "Radiation Shielding": ("Stop alpha, beta and gamma with the right material.", "geiger counter lead aluminium paper half thickness absorption safety", "nuclear.radiation_shielding"),
    },
    "Atomic Physics": {
        "Atomic Transitions": ("Move an electron and collect its light.", "hydrogen bohr spectrum photon energy levels balmer", "atomic_physics.atomic_physics", "atomic_physics/atomic_physics.js"),
        "Rutherford Scattering": ("Fire alpha particles to discover the nucleus.", "geiger marsden gold foil plum pudding thomson nucleus coulomb", "atomic_physics.rutherford_scattering"),
        "Hydrogen Orbitals": ("Turn electron clouds around in 3D.", "quantum wavefunction s p d f shapes nodes schrodinger probability", "atomic_physics.hydrogen_orbitals"),
    },
    "Modern Physics": {
        "Double Slit": ("Build an interference pattern photon by photon.", "quantum young fringes light", "modern_physics.double_slit", "modern_physics/double_slit.js"),
        "Photoelectric Effect": ("Use light to knock electrons out of a metal.", "photon einstein work function quantum planck threshold", "modern_physics.photoelectric"),
        "Compton Scattering": ("Bounce X-rays off electrons.", "photon electron collision wavelength shift gamma klein nishina momentum particle", "modern_physics.compton"),
        "Quantum Tunnelling": ("Send an electron through a wall.", "tunneling barrier wavefunction schrodinger", "modern_physics.quantum_tunneling", "modern_physics/quantum_tunnelling.js"),
        "Particle in a Box": ("Mix quantum states and measure the energy.", "quantum wavefunction energy levels superposition", "modern_physics.particle_in_a_box", "modern_physics/particle_in_a_box.js"),
        "Electron Spin": ("Split a beam of atoms and see quantum measurement at work.", "stern gerlach quantum measurement superposition silver atoms magnet qubit", "modern_physics.stern_gerlach"),
        "Semiconductors": ("Build a diode, an LED and a solar cell.", "p-n junction diode led solar cell photovoltaic band gap depletion silicon transistor electronics", "modern_physics.semiconductor"),
        "Special Relativity": ("Change the order of two events.", "einstein spacetime time dilation length contraction light cone", "modern_physics.special_relativity", "modern_physics/special_relativity.js"),
        "Be the Observer": ("Ride the train as lightning strikes.", "einstein relativity simultaneity", "modern_physics.be_the_observer", "modern_physics/be_the_observer.js"),
    },
    "Waves": {
        "Waves Superposition": ("Add waves together, or pluck a string.", "standing wave beats harmonics sound interference", "Waves.wave_superposition", "Waves/wave_superposition.js"),
        "Fourier Optics": ("Paint an opening and see its diffraction.", "slit grating transform light", "Waves.fourier_optics", "Waves/fourier_optics.js"),
        "Wave Interference": ("Drag wave sources around a ripple tank.", "water path difference phase", "waves_optics.wave_interference"),
        "Standing Waves and Sound": ("Make strings and pipes resonate, and hear them.", "harmonics resonance guitar flute organ music node antinode note frequency length tension", "waves_optics.standing_waves"),
        "Lenses and Images": ("Move a lens setup to focus an image on a screen.", "optics refraction focal length magnification camera light", "waves_optics.lens_optics"),
        "Refraction and Prisms": ("Bend light, trap it, and split it into a rainbow.", "snell critical angle total internal reflection dispersion glass diamond raindrop spectrum optics fibre", "waves_optics.refraction"),
        "Polarisation": ("Block light, then bring it back with one more filter.", "malus law polariser sunglasses crossed filters sugar optical activity birefringence tape stress", "waves_optics.polarisation"),
        "Doppler Effect": ("Fly a sound source past a listener.", "sonic boom mach pitch frequency siren shock wave", "waves_optics.doppler"),
    },
    "Thermodynamics": {
        "Ideal Gas": ("Squeeze and heat a box of particles.", "pressure temperature volume kinetic theory heat maxwell boltzmann", "thermodynamics.ideal_gas"),
        "Heat Conduction": ("Paint hot and cold and watch the heat spread.", "fourier diffusion equation conductor insulator copper wood temperature thermal", "thermodynamics.heat_conduction"),
        "States of Matter": ("Melt and boil a box of molecules.", "solid liquid gas melting boiling freezing latent heat phase change molecules evaporation", "thermodynamics.states_of_matter"),
        "Entropy and Diffusion": ("Mix two gases and see why they never unmix.", "second law disorder probability boltzmann arrow of time reversible mixing", "thermodynamics.diffusion"),
        "Brownian Motion": ("Use jittering grains to measure Boltzmann constant.", "einstein perrin random walk diffusion microscope molecules pollen atoms", "thermodynamics.brownian"),
        "Magnet and the Ising Model": ("Heat a magnet until it loses its magnetism.", "phase transition ferromagnet curie temperature critical point domains hysteresis monte carlo metropolis onsager statistical", "thermodynamics.ising"),
        "Heat Engine": ("Turn heat into work around a cycle.", "carnot otto stirling efficiency pv diagram entropy refrigerator", "thermodynamics.heat_engine"),
        "Blackbody Radiation": ("Give a star a temperature and see it change colour.", "planck wien stefan boltzmann star colour spectrum cmb temperature infrared quantum luminosity", "thermodynamics.blackbody"),
    },
    "Astrophysics and Cosmology": {
        "Expanding Universe": ("Build a universe and play its history.", "big bang hubble dark energy dark matter redshift", "astrophysics.expanding_universe"),
        "CMB Power Spectrum": ("Fit your universe to the light of the Big Bang.", "planck cosmic microwave background acoustic peaks curvature baryons dark matter cosmology multipole", "astrophysics.cmb_spectrum"),
        "Baryon Acoustic Oscillations": ("Turn an ancient sound wave into a cosmic ruler.", "bao desi sound horizon galaxies distance hubble correlation function cosmology", "astrophysics.bao"),
        "Dark Energy and Quintessence": ("Roll a field downhill and change the fate of the universe.", "scalar field w0 wa equation of state desi cosmological constant acceleration cosmology", "astrophysics.quintessence"),
        "Growth of Structure": ("Let gravity build the cosmic web.", "dark matter n-body simulation galaxies clusters voids filaments cold warm hot cosmology", "astrophysics.cosmic_web"),
        "Galaxy Rotation Curves": ("Weigh a galaxy and find its missing matter.", "dark matter halo ngc 3198 mond nfw vera rubin speed", "astrophysics.rotation_curves"),
        "Gravitational Lensing": ("Bend a galaxy into rings and arcs.", "einstein ring cluster arcs shear magnification general relativity dark matter", "astrophysics.lensing"),
        "Gravitational Waves": ("Merge black holes and find the hidden signal.", "ligo chirp inspiral neutron star gw150914 binary general relativity strain", "astrophysics.gravitational_waves"),
        "Black Hole Light Bending": ("Look at a black hole and its glowing disc.", "shadow event horizon photon sphere schwarzschild accretion disc m87 sagittarius general relativity", "astrophysics.black_hole"),
    },
    "Data Analysis": {
        "Physics Data Dashboard": ("Plot, fit and explore your own data.", "csv graph fitting fft statistics", "data_analysis.physics_dashboard"),
    },
}


def slug(name):
    return name.lower().replace(" ", "-")


LINKS = {slug(name): (category, name) for category, group in SIMULATIONS.items() for name in group}


def open_simulation(category, name):
    st.session_state.page = "Simulations"
    st.session_state.category = category
    st.session_state.simulation = name


def follow_link():
    link = st.query_params.get("sim", "")
    if link == st.session_state.get("link"):
        return
    if link in LINKS:
        open_simulation(*LINKS[link])
    else:
        st.session_state.page = "Home"


def show_cards():
    search = st.text_input("Search the simulations", placeholder="Try gravity, light or energy")
    chosen = st.pills("Filter by category", list(SIMULATIONS), selection_mode="multi")

    words = search.lower().split()
    cards = []
    for category, group in SIMULATIONS.items():
        for name, (text, keywords, *_) in group.items():
            details = f"{category} {name} {text} {keywords}".lower()
            if (not chosen or category in chosen) and all(word in details for word in words):
                cards.append((category, name, text))

    total = len(cards)
    if not search and not chosen and not st.session_state.get("show_all"):
        cards = [card for category, group in SIMULATIONS.items() for card in [c for c in cards if c[0] == category][:2]][:16]

    if not cards:
        st.info("Nothing matches that search. Try another word, or clear the filters.")

    for start in range(0, len(cards), 4):
        for column, (category, name, text) in zip(st.columns(4), cards[start:start + 4]):
            with column.container(border=True, height="stretch"):
                st.image(Path(__file__).parent / "assets" / "cards" / f"{slug(name)}.jpg", width="stretch")
                st.markdown(f"**{name}**")
                st.caption(category)
                st.write(text)
                st.button("Open", key=f"open_{slug(name)}", on_click=open_simulation, args=(category, name), width="stretch")

    if len(cards) < total:
        st.button(f"Show all {total} simulations", key="show_all_button", on_click=lambda: st.session_state.update(show_all=True), type="primary")


def show_home():
    st.title("Interactive Physics Lab")
    st.markdown(
        """
        Welcome to the **Interactive Physics Lab** - an interactive simulation platform
        built to help students understand physics visually, intuitively, and in real time.

        Instead of only reading equations, users can explore how physical systems behave
        by adjusting parameters, observing animations, and connecting theory with motion,
        fields, and measurable quantities.
        """
    )

    st.markdown("## Explore the simulations")

    show_progress()
    show_cards()

    st.markdown("---")

    st.markdown("## What this project offers")
    st.markdown(
        """
        - Real-time interactive simulations  
        - Physics-based visualisation of equations  
        - Adjustable parameters and live plots  
        - A clean learning environment for school and undergraduate students
        """
    )

    st.markdown("## How to use")
    st.markdown(
        """
        Open any card above, or use the sidebar to pick a category and a simulation.
        To share a simulation, open it and copy its link from the sidebar.

        Under each simulation there is a three-question quiz and a one-page worksheet to print.
        Your challenges and quiz scores are saved in this browser, so you can come back to them.
        """
    )

    st.markdown("---")
    st.info(
        "This lab is designed as a visual learning space where equations, graphs, and motion work together."
    )

    st.markdown("---")

    st.markdown(
        """
        ### About the developer

        **Cherian P Ittyipe**  
        Physics & Astrophysics Graduate  

        This project reflects my broader interest in computational physics, scientific
        visualisation, and building interactive tools for understanding physical systems.
        While my primary academic focus is cosmology, this lab reflects a
        broader approach to connecting theory, simulation, and physical understanding through
        interactive tools.


        [GitHub](https://github.com/Cherian-pi) •  
        [LinkedIn](https://www.linkedin.com/in/cherianpittyipe/) •  
        [Email](mailto:cherianpittyipe@outlook.com)
        """
    )

with st.sidebar:
    components.html("<script>window.parent.onpopstate = () => window.parent.location.reload();</script>", height=0)

st.sidebar.title("Interactive Physics Lab")

follow_link()
main_page = st.sidebar.radio("Navigate", ["Home", "Simulations"], key="page")

if main_page == "Home":
    st.session_state.link = ""
    if "sim" in st.query_params:
        st.query_params.clear()
    show_home()

elif main_page == "Simulations":
    category = st.sidebar.selectbox("Choose a physics category", list(SIMULATIONS), key="category")
    simulation = st.sidebar.radio("Choose a simulation", list(SIMULATIONS[category]), key="simulation")

    st.session_state.link = slug(simulation)
    if st.query_params.get("sim") != slug(simulation):
        st.query_params["sim"] = slug(simulation)

    with st.sidebar.expander("Share this simulation"):
        st.code(f"{st.context.url.split('?')[0].rstrip('/')}/?sim={slug(simulation)}", language=None, wrap_lines=True)

    run_simulation(simulation, *SIMULATIONS[category][simulation][2:])
