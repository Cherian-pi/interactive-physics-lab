from pathlib import Path

import streamlit as st

from modules.mechanics import projectile_motion, oscillations, orbital_motion, fluid_flow, double_pendulum
from modules.electrodynamics import electric_field, lorentz_force, rlc_circuits,em_wave_propagation
from modules.nuclear import radioactive_decay, binding_energy, nuclear_fission
from modules.waves_optics import wave_interference, lens_optics
from modules.thermodynamics import ideal_gas
from modules.astrophysics import expanding_universe
from modules.atomic_physics import atomic_physics
from modules.modern_physics import double_slit, particle_in_a_box, quantum_tunneling, special_relativity,be_the_observer
from modules.Waves import wave_superposition, fourier_optics
from modules.data_analysis import physics_dashboard
from utils.canvas import show_canvas

st.set_page_config(
    page_title="Interactive Physics Lab",
    page_icon="🧪",
    layout="wide"
)


def show_views(title, script, detailed_lab):
    view = st.segmented_control("View", ["Interactive", "Detailed lab"], default="Interactive", key=f"view_{title}")
    if view == "Detailed lab":
        detailed_lab()
    else:
        st.title(title)
        show_canvas(Path(__file__).parent / "modules" / script)


def show_home():
    st.title("Interactive Physics Lab")
    st.markdown(
        """
        Welcome to the **Interactive Physics Lab** — an interactive simulation platform
        built to help students understand physics visually, intuitively, and in real time.

        Instead of only reading equations, users can explore how physical systems behave
        by adjusting parameters, observing animations, and connecting theory with motion,
        fields, and measurable quantities.
        """
    )

    st.markdown("## Explore Physics by Category")

    col1, col2, col3 , col4= st.columns(4)

    with col1:
        st.markdown(
            """
            ### Mechanics
            - Projectile Motion  
            - Oscillations  
            - Orbital Motion  
            - Fluid Flow
            - Double Pendulum

            ### Thermodynamics
            - Ideal Gas
            """
        )

    with col2:
        st.markdown(
            """
            ### Electrodynamics
            - Electric Field  
            - Lorentz Force
            - LCR Circuit
            """
        )

    with col3:
        st.markdown(
            """
            ### Modern and Atomic Physics
            - Atomic Transitions  
            - Double Slit  
            - Nuclear Simulations
            - Quantum Tunnelling

            ### Astrophysics and Cosmology
            - Expanding Universe
            """
        )

    with col4:
        st.markdown(
            """
            ### Waves
            - Wave Superposition & Standing Waves
            - Fourier Optics
            - Wave Interference
            - Lenses and Images
            """
        )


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
        Use the sidebar to move from the **Home** page into the simulation sections.
        Select a physics category, then choose a simulation to interact with.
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

st.sidebar.title("Interactive Physics Lab")

main_page = st.sidebar.radio(
    "Navigate",
    [
        "Home",
        "Simulations"
    ]
)

if main_page == "Home":
    show_home()

elif main_page == "Simulations":
    category = st.sidebar.selectbox(
        "Choose a physics category",
        [
            "Mechanics",
            "Electrodynamics",
            "Nuclear Physics",
            "Atomic Physics",
            "Modern Physics",
            "Waves",
            "Thermodynamics",
            "Astrophysics and Cosmology",
            "Data Analysis"
        ]
    )

    if category == "Mechanics":
        simulation = st.sidebar.radio(
            "Choose a simulation",
            [
                "Projectile Motion",
                "Oscillations",
                "Orbital Motion",
                "Fluid Flow",
                "Double Pendulum"
            ]
        )

        if simulation == "Projectile Motion":
            show_views("Projectile Motion", "mechanics/projectile_motion.js", projectile_motion.run)
        elif simulation == "Oscillations":
            show_views("Oscillations", "mechanics/oscillations.js", oscillations.run)
        elif simulation == "Orbital Motion":
            show_views("Orbital Motion", "mechanics/orbital_motion.js", orbital_motion.run)
        elif simulation == "Fluid Flow":
            show_views("Fluid Flow", "mechanics/fluid_flow.js", fluid_flow.run)
        elif simulation == "Double Pendulum":
            double_pendulum.run()

    elif category == "Electrodynamics":
        simulation = st.sidebar.radio(
            "Choose a simulation",
            [
                "Electric Field",
                "Lorentz Force",
                "LCR Circuit",
                "EM Wave Propagation"

        
            ]
        )

        if simulation == "Electric Field":
            show_views("Electric Field", "electrodynamics/electric_field.js", electric_field.render)
        elif simulation == "Lorentz Force":
            show_views("Lorentz Force", "electrodynamics/lorentz_force.js", lorentz_force.run)
        elif simulation == "LCR Circuit":
            show_views("LCR Circuit", "electrodynamics/circuits.js", rlc_circuits.run)
        elif simulation == "EM Wave Propagation":
            show_views("EM Wave Propagation", "electrodynamics/em_wave_propagation.js", em_wave_propagation.run)

    elif category == "Nuclear Physics":
        simulation = st.sidebar.radio(
            "Choose a simulation",
            [
                "Radioactive Decay",
                "Binding Energy",
                "Nuclear Fission"
            ]
        )

        if simulation == "Radioactive Decay":
            show_views("Radioactive Decay", "nuclear/radioactive_decay.js", radioactive_decay.run)
        elif simulation == "Binding Energy":
            show_views("Binding Energy", "nuclear/binding_energy.js", binding_energy.run)
        elif simulation == "Nuclear Fission":
            show_views("Nuclear Fission", "nuclear/nuclear_fission.js", nuclear_fission.run)

    elif category == "Atomic Physics":
        simulation = st.sidebar.radio(
            "Choose a simulation",
            [
                "Atomic Transitions"
            ]
        )

        if simulation == "Atomic Transitions":
            show_views("Atomic Transitions", "atomic_physics/atomic_physics.js", atomic_physics.run)

    elif category == "Modern Physics":
        simulation = st.sidebar.radio(
            "Choose a simulation",
            [
                "Double Slit",
                "Quantum Tunnelling",
                "Particle in a Box",
                "Special Relativity",
                "Be the Observer"
            ]
        )

        if simulation == "Double Slit":
            show_views("Double Slit", "modern_physics/double_slit.js", double_slit.run)
        elif simulation == "Quantum Tunnelling":
            show_views("Quantum Tunnelling", "modern_physics/quantum_tunnelling.js", quantum_tunneling.run)
        elif simulation == "Particle in a Box":
            show_views("Particle in a Box", "modern_physics/particle_in_a_box.js", particle_in_a_box.run)
        elif simulation == "Special Relativity":
            show_views("Special Relativity", "modern_physics/special_relativity.js", special_relativity.run)
        elif simulation == "Be the Observer":
            show_views("Be the Observer", "modern_physics/be_the_observer.js", be_the_observer.run)

    
    elif category == "Waves":
        simulation = st.sidebar.radio(
            "Choose a simulation",
            [
                "Waves Superposition",
                "Fourier Optics",
                "Wave Interference",
                "Lenses and Images"
            ]
        )

        if simulation == "Waves Superposition":
            show_views("Waves Superposition", "Waves/wave_superposition.js", wave_superposition.run)
        elif simulation == "Fourier Optics":
            show_views("Fourier Optics", "Waves/fourier_optics.js", fourier_optics.run)
        elif simulation == "Wave Interference":
            wave_interference.run()
        elif simulation == "Lenses and Images":
            lens_optics.run()

    elif category == "Thermodynamics":
        simulation = st.sidebar.radio(
            "Choose a simulation",
            [
                "Ideal Gas"
            ]
        )

        if simulation == "Ideal Gas":
            ideal_gas.run()

    elif category == "Astrophysics and Cosmology":
        simulation = st.sidebar.radio(
            "Choose a simulation",
            [
                "Expanding Universe"
            ]
        )

        if simulation == "Expanding Universe":
            expanding_universe.run()


    elif category == "Data Analysis":
        simulation = st.sidebar.radio(
            "Choose a simulation",
            [
                "Physics Data Dashboard"
            ]
        )

        if simulation == "Physics Data Dashboard":
            physics_dashboard.run()
