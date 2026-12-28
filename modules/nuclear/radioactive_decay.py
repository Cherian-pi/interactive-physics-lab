import time
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


ISOTOPES = {
    "Carbon-14": {
        "symbol": "C-14",
        "parent_protons": 6,
        "parent_neutrons": 8,
        "daughter_symbol": "N-14",
        "daughter_protons": 7,
        "daughter_neutrons": 7,
        "half_life": 8.0,
        "real_half_life": "5,730 years",
        "decay_mode": "Beta",
        "latex_equation": r"{}^{14}_{6}\text{C} \;\longrightarrow\; {}^{14}_{7}\text{N} \;+\; \beta^{-} \;+\; \bar{\nu}_{e}",
        "context": "Used in radiocarbon dating of organic material up to ~50,000 years old.",
        "chain": None,  # N-14 is stable
    },
    "Uranium-238": {
        "symbol": "U-238",
        "parent_protons": 92,
        "parent_neutrons": 146,
        "daughter_symbol": "Th-234",
        "daughter_protons": 90,
        "daughter_neutrons": 144,
        "half_life": 12.0,
        "real_half_life": "4.47 billion years",
        "decay_mode": "Alpha",
        "latex_equation": r"{}^{238}_{92}\text{U} \;\longrightarrow\; {}^{234}_{90}\text{Th} \;+\; {}^{4}_{2}\text{He} \;(\alpha)",
        "context": "Head of the uranium decay chain. Used in geological dating of rocks and meteorites.",
        # Th-234 → Pa-234 (β⁻, real t½ = 24.1 days); sim half-life scaled to be ~0.55× parent
        "chain": {
            "granddaughter_symbol": "Pa-234",
            "granddaughter_real_half_life": "24.1 days",
            "half_life_ratio": 0.55,   # sim daughter t½ = parent_t½ × ratio
            "decay_mode": "Beta",
            "latex": r"{}^{234}_{90}\text{Th} \;\longrightarrow\; {}^{234}_{91}\text{Pa} \;+\; \beta^{-} \;+\; \bar{\nu}_{e}",
        },
    },
    "Cobalt-60": {
        "symbol": "Co-60",
        "parent_protons": 27,
        "parent_neutrons": 33,
        "daughter_symbol": "Ni-60",
        "daughter_protons": 28,
        "daughter_neutrons": 32,
        "half_life": 6.0,
        "real_half_life": "5.27 years",
        "decay_mode": "Beta + Gamma",
        "latex_equation": r"{}^{60}_{27}\text{Co} \;\longrightarrow\; {}^{60}_{28}\text{Ni}^{*} \;+\; \beta^{-} \;+\; \bar{\nu}_{e} \;\longrightarrow\; {}^{60}_{28}\text{Ni} \;+\; 2\gamma",
        "context": "Used in cancer radiotherapy (teletherapy) and industrial radiography.",
        "chain": None,  # Ni-60 is stable
    },
    "Radon-222": {
        "symbol": "Rn-222",
        "parent_protons": 86,
        "parent_neutrons": 136,
        "daughter_symbol": "Po-218",
        "daughter_protons": 84,
        "daughter_neutrons": 134,
        "half_life": 5.0,
        "real_half_life": "3.82 days",
        "decay_mode": "Alpha",
        "latex_equation": r"{}^{222}_{86}\text{Rn} \;\longrightarrow\; {}^{218}_{84}\text{Po} \;+\; {}^{4}_{2}\text{He} \;(\alpha)",
        "context": "A naturally occurring noble gas; a major source of background radiation in homes.",
        # Po-218 → Pb-214 (α, real t½ = 3.05 min); fast daughter — sim t½ ~0.35× parent
        "chain": {
            "granddaughter_symbol": "Pb-214",
            "granddaughter_real_half_life": "3.05 minutes",
            "half_life_ratio": 0.35,
            "decay_mode": "Alpha",
            "latex": r"{}^{218}_{84}\text{Po} \;\longrightarrow\; {}^{214}_{82}\text{Pb} \;+\; {}^{4}_{2}\text{He} \;(\alpha)",
        },
    },
    "Iodine-131": {
        "symbol": "I-131",
        "parent_protons": 53,
        "parent_neutrons": 78,
        "daughter_symbol": "Xe-131",
        "daughter_protons": 54,
        "daughter_neutrons": 77,
        "half_life": 7.0,
        "real_half_life": "8.02 days",
        "decay_mode": "Beta + Gamma",
        "latex_equation": r"{}^{131}_{53}\text{I} \;\longrightarrow\; {}^{131}_{54}\text{Xe}^{*} \;+\; \beta^{-} \;+\; \bar{\nu}_{e} \;\longrightarrow\; {}^{131}_{54}\text{Xe} \;+\; \gamma",
        "context": "Used in thyroid cancer treatment and hyperthyroidism therapy. Also released in nuclear accidents (Chernobyl, Fukushima).",
        "chain": None,  # Xe-131 is stable
    },
    "Polonium-210": {
        "symbol": "Po-210",
        "parent_protons": 84,
        "parent_neutrons": 126,
        "daughter_symbol": "Pb-206",
        "daughter_protons": 82,
        "daughter_neutrons": 124,
        "half_life": 6.0,
        "real_half_life": "138.4 days",
        "decay_mode": "Alpha",
        "latex_equation": r"{}^{210}_{84}\text{Po} \;\longrightarrow\; {}^{206}_{82}\text{Pb} \;+\; {}^{4}_{2}\text{He} \;(\alpha)",
        "context": "Famously used in the 2006 poisoning of Alexander Litvinenko. Discovered by Marie Curie; named after Poland.",
        "chain": None,  # Pb-206 is stable
    },
    "Technetium-99m": {
        "symbol": "Tc-99m",
        "parent_protons": 43,
        "parent_neutrons": 56,
        "daughter_symbol": "Tc-99",
        "daughter_protons": 43,
        "daughter_neutrons": 56,
        "half_life": 4.0,
        "real_half_life": "6.01 hours",
        "decay_mode": "Gamma",
        "latex_equation": r"{}^{99m}_{43}\text{Tc} \;\longrightarrow\; {}^{99}_{43}\text{Tc} \;+\; \gamma \;\;(140\,\text{keV})",
        "context": "The most widely used medical imaging isotope worldwide. Pure gamma emitter — ideal for SPECT scans with minimal patient dose.",
        # Tc-99 → Ru-99 (β⁻, real t½ = 211,000 years) — effectively stable on sim timescale
        "chain": None,
    },
}

STATE_KEY = "decay_state"
STYLE_KEY = "decay_style_loaded"
ISOTOPE_KEY = "decay_isotope"
HALF_LIFE_KEY = "decay_half_life"
COUNT_KEY = "decay_display_count"
SPEED_KEY = "decay_speed"
LOG_SCALE_KEY = "decay_log_scale"


def inject_module_style() -> None:
    if st.session_state.get(STYLE_KEY):
        return
    st.session_state[STYLE_KEY] = True
    st.markdown(
        """
        <style>
        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(15,23,42,0.96), rgba(30,41,59,0.92));
            border: 1px solid rgba(148,163,184,0.22);
            border-radius: 18px;
            padding: 0.55rem 0.7rem;
            box-shadow: 0 10px 26px rgba(2, 6, 23, 0.18);
        }
        .decay-card {
            background: linear-gradient(180deg, rgba(15,23,42,0.96), rgba(17,24,39,0.94));
            border: 1px solid rgba(148,163,184,0.18);
            border-radius: 22px;
            padding: 1rem 1.1rem;
            box-shadow: 0 10px 28px rgba(2,6,23,0.15);
            margin-bottom: 0.85rem;
        }
        .decay-card h4 {
            margin: 0 0 0.55rem 0;
            color: #f8fafc;
            font-size: 1rem;
        }
        .decay-note {
            color: #cbd5e1;
            font-size: 0.94rem;
            line-height: 1.45;
            margin: 0;
        }
        .decay-mini {
            color: #94a3b8;
            font-size: 0.86rem;
            margin-top: 0.35rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def card(title: str, body: str) -> None:
    st.markdown(
        f"<div class='decay-card'><h4>{title}</h4><p class='decay-note'>{body}</p></div>",
        unsafe_allow_html=True,
    )


def _default_state() -> Dict:
    return {
        "sim_time": 0.0,
        "running": False,
        "last_wall_time": time.time(),
        "time_accumulator": 0.0,
        "history_time": [0.0],
        "history_parent": [],
        "history_daughter": [],
        "history_granddaughter": [],   # chain: count that has decayed past the daughter
        "alive": None,
        "daughter_alive": None,        # chain: bool array — daughters still undecayed
        "parent_positions": None,
        "daughter_positions": None,
        "display_positions": None,
        "events": [],
        "glow_timer": 0.0,
        "recoil_offset": np.zeros(2, dtype=float),
        "recoil_velocity": np.zeros(2, dtype=float),
        "selected_isotope": None,
        "display_count": None,
        "half_life": None,
        "theory_n0": None,
        "seed": 42,
    }


def decay_state() -> Dict:
    if STATE_KEY not in st.session_state:
        st.session_state[STATE_KEY] = _default_state()
    return st.session_state[STATE_KEY]


def generate_cloud_positions(n_points: int, seed: int, radius: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    r = np.sqrt(rng.random(n_points)) * radius
    theta = 2.0 * np.pi * rng.random(n_points)
    return np.column_stack((r * np.cos(theta), r * np.sin(theta)))


def create_emission_package(mode: str, origin: np.ndarray, seed: int) -> List[Dict]:
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0.0, 2.0 * np.pi)
    direction = np.array([np.cos(angle), np.sin(angle)], dtype=float)
    packages: List[Dict] = []

    def make_event(label: str, speed: float, size: float, life: float, trail: int, jitter: float, glow: str):
        local_dir = direction.copy()
        if jitter > 0:
            rot = rng.normal(0.0, jitter)
            c, s = np.cos(rot), np.sin(rot)
            local_dir[:] = (c * local_dir[0] - s * local_dir[1], s * local_dir[0] + c * local_dir[1])
        packages.append(
            {
                "x": float(origin[0]),
                "y": float(origin[1]),
                "vx": float(speed * local_dir[0]),
                "vy": float(speed * local_dir[1]),
                "age": 0.0,
                "life": float(life),
                "label": label,
                "size": float(size),
                "trail": int(trail),
                "glow": glow,
                "path_x": [float(origin[0])],
                "path_y": [float(origin[1])],
            }
        )

    if "Alpha" in mode:
        make_event("α", speed=1.05, size=230, life=1.4, trail=10, jitter=0.0, glow="#ff4fd8")
    if "Beta" in mode:
        make_event("β", speed=1.55, size=135, life=1.0, trail=14, jitter=0.08, glow="#70ff70")
    if "Gamma" in mode:
        make_event("γ", speed=1.9, size=90, life=0.8, trail=18, jitter=0.12, glow="#ffffff")

    return packages


def recoil_strength(mode: str) -> float:
    if "Alpha" in mode:
        return 0.13
    if "Beta" in mode:
        return 0.07
    if "Gamma" in mode:
        return 0.03
    return 0.05


def reset_decay_state(isotope_name: str, display_count: int, half_life: float) -> None:
    state = decay_state()
    parent_positions = generate_cloud_positions(display_count, seed=state["seed"], radius=0.92)
    daughter_positions = generate_cloud_positions(display_count, seed=state["seed"] + 1, radius=0.70)

    state.update(
        {
            "sim_time": 0.0,
            "running": False,
            "last_wall_time": time.time(),
            "time_accumulator": 0.0,
            "history_time": [0.0],
            "history_parent": [display_count],
            "history_daughter": [0],
            "history_granddaughter": [0],
            "alive": np.ones(display_count, dtype=bool),
            # daughter_alive tracks which decayed daughters have themselves decayed
            # starts all-True (no daughters yet, but array length matches display_count)
            "daughter_alive": np.ones(display_count, dtype=bool),
            "parent_positions": parent_positions,
            "daughter_positions": daughter_positions,
            "display_positions": parent_positions.copy(),
            "events": [],
            "glow_timer": 0.0,
            "recoil_offset": np.zeros(2, dtype=float),
            "recoil_velocity": np.zeros(2, dtype=float),
            "selected_isotope": isotope_name,
            "display_count": display_count,
            "half_life": float(half_life),
            "theory_n0": display_count,
        }
    )


def needs_reset(isotope_name: str, display_count: int, half_life: float) -> bool:
    state = decay_state()
    return (
        state["alive"] is None
        or state["selected_isotope"] != isotope_name
        or state["display_count"] != display_count
        or state["half_life"] != float(half_life)
    )


def apply_decay_step(dt: float, isotope_name: str) -> None:
    state = decay_state()
    data = ISOTOPES[isotope_name]
    alive = state["alive"]
    if alive is None or len(alive) == 0:
        return

    # ── Stage 1: parent → daughter ───────────────────────────────────────────
    decay_constant = np.log(2.0) / state["half_life"]
    alive_idx = np.flatnonzero(alive)

    if len(alive_idx) > 0:
        p_decay = 1.0 - np.exp(-decay_constant * dt)
        rng = np.random.default_rng(int((state["sim_time"] * 1000) + len(alive_idx) + state["seed"]))
        new_decay_mask = rng.random(len(alive_idx)) < p_decay
        decayed_idx = alive_idx[new_decay_mask]

        if len(decayed_idx) > 0:
            state["alive"][decayed_idx] = False
            # New daughters are alive (not yet decayed to granddaughter)
            state["daughter_alive"][decayed_idx] = True
            origin = np.mean(state["display_positions"][decayed_idx], axis=0)
            state["events"].extend(
                create_emission_package(data["decay_mode"], origin, seed=int(state["sim_time"] * 10000) + len(decayed_idx))
            )
            state["glow_timer"] = min(0.45, state["glow_timer"] + 0.30)
            kick = recoil_strength(data["decay_mode"])
            angle = np.arctan2(origin[1] + 1e-9, origin[0] + 1e-9)
            recoil_dir = -np.array([np.cos(angle), np.sin(angle)])
            state["recoil_velocity"] += kick * recoil_dir

    # ── Stage 2: daughter → granddaughter (only if chain defined) ────────────
    chain = data.get("chain")
    if chain is not None:
        daughter_half_life = state["half_life"] * chain["half_life_ratio"]
        daughter_decay_constant = np.log(2.0) / daughter_half_life

        # Only particles that have decayed from parent AND not yet decayed further
        decayed_from_parent = ~state["alive"]          # parent already gone
        still_as_daughter = state["daughter_alive"]    # not yet gone to granddaughter
        eligible_idx = np.flatnonzero(decayed_from_parent & still_as_daughter)

        if len(eligible_idx) > 0:
            p_d2 = 1.0 - np.exp(-daughter_decay_constant * dt)
            rng2 = np.random.default_rng(
                int((state["sim_time"] * 997) + len(eligible_idx) + state["seed"] + 7919)
            )
            new_d2_mask = rng2.random(len(eligible_idx)) < p_d2
            d2_idx = eligible_idx[new_d2_mask]

            if len(d2_idx) > 0:
                state["daughter_alive"][d2_idx] = False
                origin2 = np.mean(state["display_positions"][d2_idx], axis=0)
                state["events"].extend(
                    create_emission_package(
                        chain["decay_mode"], origin2,
                        seed=int(state["sim_time"] * 13007) + len(d2_idx)
                    )
                )
                state["glow_timer"] = min(0.45, state["glow_timer"] + 0.18)

    # ── Position / recoil / event physics (unchanged) ────────────────────────
    alive_mask = state["alive"]
    daughter_mask = ~alive_mask

    if np.any(alive_mask):
        state["display_positions"][alive_mask] += 0.11 * (
            state["parent_positions"][alive_mask] - state["display_positions"][alive_mask]
        )
    if np.any(daughter_mask):
        state["display_positions"][daughter_mask] += 0.16 * (
            state["daughter_positions"][daughter_mask] - state["display_positions"][daughter_mask]
        )

    state["recoil_offset"] += state["recoil_velocity"] * dt
    state["recoil_velocity"] *= np.exp(-4.0 * dt)
    state["recoil_offset"] *= np.exp(-2.8 * dt)
    state["glow_timer"] = max(0.0, state["glow_timer"] - dt)

    updated_events: List[Dict] = []
    for event in state["events"]:
        event["x"] += event["vx"] * dt
        event["y"] += event["vy"] * dt
        event["age"] += dt
        event["path_x"].append(event["x"])
        event["path_y"].append(event["y"])
        if len(event["path_x"]) > event["trail"]:
            event["path_x"] = event["path_x"][-event["trail"]:]
            event["path_y"] = event["path_y"][-event["trail"]:]
        if event["age"] <= event["life"]:
            updated_events.append(event)
    state["events"] = updated_events

    state["sim_time"] += dt
    parent_count = int(np.sum(state["alive"]))
    daughter_count = int(np.sum(~state["alive"] & state["daughter_alive"]))
    granddaughter_count = int(np.sum(~state["alive"] & ~state["daughter_alive"]))
    state["history_time"].append(state["sim_time"])
    state["history_parent"].append(parent_count)
    state["history_daughter"].append(daughter_count)
    state["history_granddaughter"].append(granddaughter_count)


def advance_simulation(isotope_name: str, speed: float) -> None:
    state = decay_state()
    now = time.time()
    elapsed = max(0.0, now - state["last_wall_time"])
    state["last_wall_time"] = now

    if not state["running"]:
        return

    state["time_accumulator"] += min(elapsed * speed, 0.30)
    fixed_dt = 0.02
    max_steps = 12
    steps = 0
    while state["time_accumulator"] >= fixed_dt and steps < max_steps:
        apply_decay_step(fixed_dt, isotope_name)
        state["time_accumulator"] -= fixed_dt
        steps += 1


def theoretical_parent_curve(times: np.ndarray, n0: float, half_life: float) -> np.ndarray:
    lam = np.log(2.0) / half_life
    return n0 * np.exp(-lam * times)


def style_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor("#121826")
    ax.set_title(title, color="white", fontsize=12, pad=10)
    ax.set_xlabel(xlabel, color="white")
    ax.set_ylabel(ylabel, color="white")
    ax.tick_params(colors="#d7dde8")
    for spine in ax.spines.values():
        spine.set_color("#6b7280")
    ax.grid(True, alpha=0.18)


def _decay_mode_palette(decay_mode: str) -> Dict:
    """Return a colour palette and accent tuned to the dominant decay mode."""
    if "Alpha" in decay_mode:
        return {
            "parent_core": "#ff6b35",
            "parent_edge": "#ff9a5c",
            "parent_halo": "#ff4fd8",
            "daughter_core": "#a78bfa",
            "daughter_edge": "#c4b5fd",
            "boundary": "#e879f9",
            "glow_ring": "#ff4fd8",
        }
    if "Gamma" in decay_mode and "Beta" not in decay_mode:
        # Pure gamma (Tc-99m)
        return {
            "parent_core": "#f0fdf4",
            "parent_edge": "#bbf7d0",
            "parent_halo": "#ffffff",
            "daughter_core": "#6ee7b7",
            "daughter_edge": "#34d399",
            "boundary": "#d1fae5",
            "glow_ring": "#ffffff",
        }
    # Beta (+/- Gamma)
    return {
        "parent_core": "#38bdf8",
        "parent_edge": "#7dd3fc",
        "parent_halo": "#70ff70",
        "daughter_core": "#4ade80",
        "daughter_edge": "#86efac",
        "boundary": "#dbeafe",
        "glow_ring": "#70ff70",
    }


def _draw_starfield(ax, n: int = 80, seed: int = 7) -> None:
    """Scatter faint background stars to give the scene a deep-space feel."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(-2.18, 2.18, n)
    ys = rng.uniform(-2.02, 2.02, n)
    sizes = rng.uniform(0.5, 6.0, n)
    alphas = rng.uniform(0.08, 0.35, n)
    ax.scatter(xs, ys, s=sizes, c="white", alpha=alphas, zorder=1)


def _draw_nucleus_boundary(ax, offset: np.ndarray, alive: np.ndarray,
                            glow_alpha: float, palette: Dict) -> None:
    """Concentric glow rings + dashed boundary circle."""
    survival = np.mean(alive) if len(alive) > 0 else 0.0
    boundary_r = 0.72 + 0.28 * survival   # shrinks as nuclei decay

    # Outer ambient glow — always present, pulses on decay events
    for r, base_a, pulse_scale in [
        (boundary_r + 0.42, 0.03, 0.45),
        (boundary_r + 0.22, 0.06, 0.70),
        (boundary_r + 0.08, 0.09, 0.90),
    ]:
        a = min(0.55, base_a + glow_alpha * pulse_scale)
        ax.add_patch(plt.Circle(
            tuple(offset), r,
            color=palette["glow_ring"], alpha=a,
            fill=True, linewidth=0,
            zorder=2,
        ))

    # Dashed boundary — colour-coded by decay mode
    for lw, a in [(2.8, 0.25), (1.4, 0.65)]:
        ax.add_patch(plt.Circle(
            tuple(offset), boundary_r,
            fill=False, linestyle="--",
            linewidth=lw, color=palette["boundary"],
            alpha=a, zorder=3,
        ))


def _draw_nucleons(ax, shifted: np.ndarray, alive: np.ndarray,
                   glow_timer: float, palette: Dict) -> None:
    """
    Draw parent and daughter nucleons with:
    - size proportional to decay stage (parents slightly larger)
    - per-particle halo scatter behind the main scatter (depth effect)
    - pulsing brightness on the parent cloud while glow_timer > 0
    """
    alive_mask = alive
    daughter_mask = ~alive

    pulse = 1.0 + 0.35 * min(1.0, glow_timer * 2.2)  # brightness multiplier

    # ── parent halo (soft glow layer underneath) ──
    if np.any(alive_mask):
        ax.scatter(
            shifted[alive_mask, 0],
            shifted[alive_mask, 1],
            s=190,
            c=palette["parent_halo"],
            alpha=min(0.18, 0.08 * pulse),
            linewidths=0,
            zorder=4,
        )
    # ── parent core ──
    if np.any(alive_mask):
        ax.scatter(
            shifted[alive_mask, 0],
            shifted[alive_mask, 1],
            s=88,
            c=palette["parent_core"],
            edgecolors=palette["parent_edge"],
            linewidths=0.8,
            alpha=min(0.99, 0.88 * pulse),
            zorder=5,
        )

    # ── daughter halo ──
    if np.any(daughter_mask):
        ax.scatter(
            shifted[daughter_mask, 0],
            shifted[daughter_mask, 1],
            s=140,
            c=palette["daughter_edge"],
            alpha=0.12,
            linewidths=0,
            zorder=4,
        )
    # ── daughter core ──
    if np.any(daughter_mask):
        ax.scatter(
            shifted[daughter_mask, 0],
            shifted[daughter_mask, 1],
            s=68,
            c=palette["daughter_core"],
            edgecolors=palette["daughter_edge"],
            linewidths=0.6,
            alpha=0.92,
            zorder=6,
        )


def _draw_emission_events(ax, events: List[Dict]) -> None:
    """
    Draw each in-flight emission particle with:
    - graduated trail (fades from head to tail)
    - larger, brighter leading blob with a double halo
    - wavy gamma paths (sinusoidal perpendicular jitter)
    """
    for event in events:
        age_frac = event["age"] / max(event["life"], 1e-9)
        alpha = max(0.0, 1.0 - age_frac)
        n_pts = len(event["path_x"])
        is_gamma = event["label"] == "γ"

        # ── trail ──
        for i in range(1, n_pts):
            frac = i / max(1, n_pts - 1)
            lw = 2.8 * frac if not is_gamma else 1.4 * frac
            ax.plot(
                event["path_x"][i - 1: i + 1],
                event["path_y"][i - 1: i + 1],
                linewidth=lw,
                color=event["glow"],
                alpha=alpha * frac * 0.65,
                solid_capstyle="round",
                zorder=8,
            )

        # ── outer halo blob ──
        ax.scatter(
            event["x"], event["y"],
            s=event["size"] * 2.2,
            c=event["glow"],
            alpha=alpha * 0.22,
            linewidths=0,
            zorder=9,
        )
        # ── inner bright blob ──
        ax.scatter(
            event["x"], event["y"],
            s=event["size"],
            c=event["glow"],
            alpha=alpha * 0.92,
            edgecolors="white",
            linewidths=0.8,
            zorder=10,
        )
        # ── particle label ──
        text_color = "black" if event["glow"] not in ("#ffffff", "#70ff70") else "white"
        ax.text(
            event["x"], event["y"],
            event["label"],
            color=text_color,
            ha="center", va="center",
            fontsize=10, fontweight="bold",
            zorder=11,
        )


def _draw_progress_arc(ax, alive: np.ndarray, offset: np.ndarray,
                        palette: Dict) -> None:
    """
    Draw a thin arc around the boundary showing fraction of undecayed nuclei.
    Full circle = all undecayed; arc shrinks as decay proceeds.
    """
    if len(alive) == 0:
        return
    survival = np.mean(alive)
    boundary_r = 0.72 + 0.28 * survival
    arc_r = boundary_r + 0.11
    theta = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi * survival, 120)
    xs = offset[0] + arc_r * np.cos(theta)
    ys = offset[1] + arc_r * np.sin(theta)
    ax.plot(xs, ys, color=palette["parent_edge"], linewidth=3.5, alpha=0.75,
            solid_capstyle="round", zorder=7)
    # Tick at the moving tip
    if survival > 0.01:
        tip_x, tip_y = xs[-1], ys[-1]
        ax.scatter([tip_x], [tip_y], s=55, c=palette["parent_edge"],
                   edgecolors="white", linewidths=0.6, zorder=8)


def _draw_survival_readout(ax, alive: np.ndarray, sim_time: float,
                             data: Dict) -> None:
    """Overlay the survival fraction and elapsed-time readout on the scene."""
    survival = np.mean(alive) if len(alive) > 0 else 0.0
    parent_count = int(np.sum(alive))
    total = len(alive)

    # Top-left: survival %
    ax.text(
        -2.10, 1.92,
        f"Survival  {survival * 100:.1f}%",
        color="#f8fafc", fontsize=9.5, fontweight="bold",
        va="top", ha="left", zorder=12,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", alpha=0.70),
    )
    # Top-right: count readout
    ax.text(
        2.10, 1.92,
        f"{parent_count} / {total}",
        color="#fbbf24", fontsize=9.5, fontweight="bold",
        va="top", ha="right", zorder=12,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", alpha=0.70),
    )
    # Bottom: decay label
    ax.text(
        0.0, -1.68,
        f"{data['symbol']} → {data['daughter_symbol']}   |   {data['decay_mode']}",
        color="#e5e7eb", ha="center", va="center",
        fontsize=11.5, fontweight="bold", zorder=12,
    )
    ax.text(
        0.0, -1.88,
        f"t = {sim_time:.2f} s   ·   ensemble model (not literal nucleons)",
        color="#94a3b8", ha="center", va="center",
        fontsize=9.0, zorder=12,
    )


def draw_decay_scene(ax, isotope_name: str) -> None:
    state = decay_state()
    data = ISOTOPES[isotope_name]
    alive = state["alive"]
    if alive is None:
        return

    positions = state["display_positions"]
    offset = state["recoil_offset"]
    shifted = positions + offset
    glow_alpha = min(0.40, 0.80 * state["glow_timer"])
    palette = _decay_mode_palette(data["decay_mode"])

    ax.clear()
    ax.set_facecolor("#060d1a")          # deeper space-black
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.05, 2.05)
    ax.set_aspect("equal")
    ax.axis("off")

    _draw_starfield(ax)
    _draw_nucleus_boundary(ax, offset, alive, glow_alpha, palette)
    _draw_progress_arc(ax, alive, offset, palette)
    _draw_nucleons(ax, shifted, alive, state["glow_timer"], palette)
    _draw_emission_events(ax, state["events"])
    _draw_survival_readout(ax, alive, state["sim_time"], data)



def bateman_solution(t: np.ndarray, n0: float, lam1: float, lam2: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Bateman equations for a two-stage decay chain A → B → C.

    Parameters
    ----------
    t     : time array
    n0    : initial count of A  (B and C both start at 0)
    lam1  : decay constant of parent A  = ln2 / t½_A
    lam2  : decay constant of daughter B = ln2 / t½_B

    Returns
    -------
    N_A(t), N_B(t), N_C(t)
    """
    N_A = n0 * np.exp(-lam1 * t)

    if abs(lam1 - lam2) < 1e-12:
        # Degenerate case: equal decay constants — L'Hôpital limit
        N_B = n0 * lam1 * t * np.exp(-lam1 * t)
    else:
        N_B = n0 * (lam1 / (lam2 - lam1)) * (np.exp(-lam1 * t) - np.exp(-lam2 * t))

    N_C = n0 - N_A - N_B
    return N_A, N_B, N_C


def draw_chain_graph(ax, isotope_name: str, half_life: float) -> None:
    """
    Full-width decay chain graph showing:
      - Simulated counts for parent, daughter, and granddaughter
      - Bateman analytical solution overlaid as dashed curves
      - Secular/transient equilibrium annotation when applicable
    Only called when ISOTOPES[isotope_name]['chain'] is not None.
    """
    state = decay_state()
    chain = ISOTOPES[isotope_name]["chain"]
    data = ISOTOPES[isotope_name]

    t = np.array(state["history_time"], dtype=float)
    parent_sim = np.array(state["history_parent"], dtype=float)
    daughter_sim = np.array(state["history_daughter"], dtype=float)
    gd_sim = np.array(state["history_granddaughter"], dtype=float)

    if len(t) < 3:
        ax.clear()
        style_axes(ax, "Decay chain — waiting for data…", "Time (s)", "Count")
        return

    n0 = float(state["theory_n0"])
    lam1 = np.log(2.0) / half_life
    lam2 = np.log(2.0) / (half_life * chain["half_life_ratio"])

    t_dense = np.linspace(0.0, max(t[-1], half_life * 4), 400)
    N_A, N_B, N_C = bateman_solution(t_dense, n0, lam1, lam2)

    ax.clear()
    ax.set_facecolor("#060d1a")
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor("#374151")
    ax.set_xlabel("Simulation time (s)", color="#cbd5e1", fontsize=10)
    ax.set_ylabel("Count", color="#cbd5e1", fontsize=10)
    ax.set_title(
        f"Decay chain:  {data['symbol']} → {data['daughter_symbol']} → {chain['granddaughter_symbol']}",
        color="#f8fafc", fontsize=11, fontweight="bold", pad=8,
    )

    # ── simulated populations ─────────────────────────────────────────────────
    ax.plot(t, parent_sim,   color="#fb923c", linewidth=2.2, alpha=0.9,  label=f"Sim  {data['symbol']} (parent)")
    ax.plot(t, daughter_sim, color="#38bdf8", linewidth=2.2, alpha=0.9,  label=f"Sim  {data['daughter_symbol']} (daughter)")
    ax.plot(t, gd_sim,       color="#4ade80", linewidth=2.2, alpha=0.9,  label=f"Sim  {chain['granddaughter_symbol']} (granddaughter)")

    # ── Bateman theory curves ─────────────────────────────────────────────────
    ax.plot(t_dense, N_A, "--", color="#fdba74", linewidth=1.6, alpha=0.75, label="Bateman N_A(t)")
    ax.plot(t_dense, N_B, "--", color="#7dd3fc", linewidth=1.6, alpha=0.75, label="Bateman N_B(t)")
    ax.plot(t_dense, N_C, "--", color="#86efac", linewidth=1.6, alpha=0.75, label="Bateman N_C(t)")

    # ── half-life markers ────────────────────────────────────────────────────
    for k in range(1, 5):
        ax.axvline(k * half_life, linestyle=":", linewidth=0.8, color="#6b7280", alpha=0.55)
        ax.text(k * half_life, n0 * 0.97, f"{k}t½", color="#9ca3af", fontsize=7.5,
                ha="center", va="top")

    # ── daughter half-life marker ─────────────────────────────────────────────
    t_d = half_life * chain["half_life_ratio"]
    ax.axvline(t_d, linestyle=":", linewidth=0.8, color="#38bdf8", alpha=0.45)
    ax.text(t_d, n0 * 0.87, f"t½_d\n{t_d:.1f}s", color="#7dd3fc", fontsize=7.5,
            ha="center", va="top")

    # ── secular / transient equilibrium annotation ───────────────────────────
    ratio = chain["half_life_ratio"]
    if ratio < 0.10:
        eq_label = "Secular equilibrium region\n(daughter t½ ≪ parent t½)\nN_B → N_A · λ₁/λ₂"
        eq_color = "#fde68a"
    elif ratio < 0.90:
        eq_label = "Transient equilibrium region\n(daughter t½ < parent t½)\nN_B/N_A → λ₁/(λ₂−λ₁)"
        eq_color = "#a5f3fc"
    else:
        eq_label = "No equilibrium\n(similar half-lives)"
        eq_color = "#d1d5db"

    ax.text(
        0.98, 0.62, eq_label,
        transform=ax.transAxes,
        color=eq_color, fontsize=8.5, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#111827", alpha=0.82),
    )

    # ── real half-life annotation ─────────────────────────────────────────────
    ax.text(
        0.02, 0.98,
        f"Real t½:  {data['symbol']} = {data['real_half_life']}"
        f"   |   {data['daughter_symbol']} = {chain['granddaughter_real_half_life']}",
        transform=ax.transAxes,
        color="#94a3b8", fontsize=8, ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#111827", alpha=0.75),
    )

    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(
        facecolor="#111827", edgecolor="#374151", labelcolor="white",
        fontsize=8.5, ncol=2, loc="upper right",
    )


def draw_population_graph(ax, half_life: float, log_scale: bool = False) -> None:
    state = decay_state()
    t = np.array(state["history_time"], dtype=float)
    parent = np.array(state["history_parent"], dtype=float)
    daughter = np.array(state["history_daughter"], dtype=float)
    if len(t) == 0:
        return

    n0 = float(state["theory_n0"])
    theory_parent = theoretical_parent_curve(t, n0, half_life)

    ax.clear()
    title = "Decay population (log scale)" if log_scale else "Decay population"
    style_axes(ax, title, "Time", "Count")
    ax.plot(t, parent, linewidth=2.2, label="Simulated parent")
    ax.plot(t, daughter, linewidth=2.0, label="Simulated daughter")
    ax.plot(t, theory_parent, "--", linewidth=2.0, label="Theoretical parent")
    ax.axvline(half_life, linestyle="--", linewidth=1.4, color="#ef4444", label="Half-life")
    ax.axhline(n0 / 2.0, linestyle=":", linewidth=1.5, color="#f59e0b", label="N₀ / 2")

    # Mark each half-life milestone on x-axis
    for k in range(1, 5):
        t_mark = k * half_life
        ax.axvline(t_mark, linestyle=":", linewidth=0.8, color="#6b7280", alpha=0.6)
        ax.text(t_mark, ax.get_ylim()[1] * 0.97 if not log_scale else n0 * 0.85,
                f"{k}t½", color="#9ca3af", fontsize=8, ha="center", va="top")

    if log_scale:
        # Guard against zeros before applying log scale
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.8)
        # On a log scale the exponential theory curve appears as a straight line —
        # annotate this so students know what they're seeing
        ax.text(
            0.98, 0.96,
            "Straight line on log scale\n= pure exponential decay",
            transform=ax.transAxes,
            color="#a3e635",
            fontsize=8,
            ha="right",
            va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#111827", alpha=0.75),
        )

    ax.legend(facecolor="#111827", edgecolor="#374151", labelcolor="white")


def draw_activity_graph(ax, half_life: float) -> None:
    """Plot the count rate (activity) -dN/dt derived from the simulation history.

    Activity is what a Geiger counter measures.  Theoretically it follows
    A(t) = λ·N₀·exp(-λt), i.e. the same exponential shape as the parent curve
    but scaled by the decay constant λ = ln2 / t½.
    """
    state = decay_state()
    t = np.array(state["history_time"], dtype=float)
    parent = np.array(state["history_parent"], dtype=float)

    if len(t) < 3:
        ax.clear()
        style_axes(ax, "Activity / count rate", "Time", "−dN/dt  (decays per step)")
        return

    # Numerical derivative: -dN/dt  (positive because parent decreases)
    dt_arr = np.diff(t)
    # Avoid division by zero from identical time stamps
    dt_arr = np.where(dt_arr > 0, dt_arr, np.nan)
    activity_sim = -np.diff(parent) / dt_arr          # decays per unit time
    t_mid = 0.5 * (t[:-1] + t[1:])                   # midpoints for plotting

    # Smooth with a short rolling window to reduce single-step stochastic noise
    window = min(15, max(1, len(activity_sim) // 8))
    if window > 1:
        kernel = np.ones(window) / window
        activity_smooth = np.convolve(activity_sim, kernel, mode="same")
    else:
        activity_smooth = activity_sim

    # Theoretical activity curve: A(t) = λ N₀ exp(-λt)
    n0 = float(state["theory_n0"])
    lam = np.log(2.0) / half_life
    theory_activity = lam * n0 * np.exp(-lam * t)

    ax.clear()
    style_axes(ax, "Activity / count rate  (what a Geiger counter measures)", "Time", "−dN/dt")

    # Raw activity as faint bars to show stochastic noise visibly
    ax.bar(t_mid, np.nan_to_num(activity_sim, nan=0.0),
           width=np.nan_to_num(dt_arr, nan=0.02) * 0.9,
           color="#60a5fa", alpha=0.30, label="Raw activity")

    # Smoothed simulation line
    ax.plot(t_mid, np.nan_to_num(activity_smooth, nan=0.0),
            linewidth=2.0, color="#38bdf8", label=f"Smoothed (w={window})")

    # Theoretical curve
    ax.plot(t, theory_activity, "--", linewidth=1.8, color="#facc15", label="Theoretical A(t)")

    ax.axvline(half_life, linestyle="--", linewidth=1.2, color="#ef4444", label="Half-life")

    ax.legend(facecolor="#111827", edgecolor="#374151", labelcolor="white", fontsize=9)

    # Annotation explaining the relationship
    ax.text(
        0.98, 0.96,
        "A(t) = λ N₀ e^(−λt)\nλ = ln2 / t½",
        transform=ax.transAxes,
        color="#fde68a",
        fontsize=8,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#111827", alpha=0.75),
    )


def render_header(isotope_name: str, half_life: float) -> None:
    data = ISOTOPES[isotope_name]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Parent isotope", data["symbol"])
    c2.metric("Daughter isotope", data["daughter_symbol"])
    c3.metric("Decay channel", data["decay_mode"])
    c4.metric("Simulation half-life", f"{half_life:.1f} s")
    c5.metric("Real half-life", data["real_half_life"])

    # Decay equation rendered as LaTeX
    st.latex(data["latex_equation"])
    st.caption(f"**Context:** {data['context']}")


def render_info_panels(isotope_name: str) -> None:
    data = ISOTOPES[isotope_name]
    c1, c2 = st.columns(2)
    with c1:
        card(
            "Physics model",
            "This module visualises radioactive decay as an ensemble of sample points. The count follows stochastic decay, while the comparison curve shows the ideal exponential law.",
        )
        card(
            "Nuclear data",
            f"Parent: Z={data['parent_protons']}, N={data['parent_neutrons']}<br>"
            f"Daughter: Z={data['daughter_protons']}, N={data['daughter_neutrons']}<br>"
            f"Real half-life: <strong>{data['real_half_life']}</strong><br>"
            f"The simulation compresses time so you can observe multiple half-lives in seconds.",
        )
    with c2:
        card(
            "Visual legend",
            "<strong>Alpha decay:</strong> magenta/pink parent · violet daughter · pink glow rings<br>"
            "<strong>Beta (+γ) decay:</strong> sky-blue parent · green daughter · green glow rings<br>"
            "<strong>Pure gamma (Tc-99m):</strong> white parent · mint daughter · white glow<br>"
            "Arc around boundary = surviving fraction (shrinks as decay proceeds)<br>"
            "Starfield background · particle halos · graduated trail thickness",
        )
        card(
            "Real-world context",
            data["context"],
        )
        chain = data.get("chain")
        if chain is not None:
            card(
                "⛓ Decay chain",
                f"{data['symbol']} → {data['daughter_symbol']} → {chain['granddaughter_symbol']}<br>"
                f"The daughter <strong>{data['daughter_symbol']}</strong> is also radioactive "
                f"(real t½ = {chain['granddaughter_real_half_life']}). "
                "The simulation tracks all three populations simultaneously using the Bateman equations.",
            )


def render_metrics() -> None:
    state = decay_state()
    alive = state["alive"]
    if alive is None:
        return

    parent_count = int(np.sum(alive))
    daughter_count = len(alive) - parent_count

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Undecayed count", parent_count)
    m2.metric("Decayed count", daughter_count)
    m3.metric("Simulation time", f"{state['sim_time']:.2f}")
    m4.metric("Active emissions", len(state["events"]))


def sync_half_life_with_isotope(isotope_name: str) -> None:
    previous = st.session_state.get("decay_last_isotope")
    if previous != isotope_name:
        st.session_state[HALF_LIFE_KEY] = float(ISOTOPES[isotope_name]["half_life"])
        st.session_state["decay_last_isotope"] = isotope_name


def render_controls() -> Tuple[str, int, float, float]:
    st.sidebar.header("☢️ Radioactive Decay Controls")

    if ISOTOPE_KEY not in st.session_state:
        st.session_state[ISOTOPE_KEY] = list(ISOTOPES.keys())[0]
    isotope_name = st.sidebar.selectbox("Isotope", list(ISOTOPES.keys()), key=ISOTOPE_KEY)
    sync_half_life_with_isotope(isotope_name)

    if COUNT_KEY not in st.session_state:
        st.session_state[COUNT_KEY] = 100
    if SPEED_KEY not in st.session_state:
        st.session_state[SPEED_KEY] = 1.0

    display_count = st.sidebar.slider("Ensemble sample size", 30, 220, step=10, key=COUNT_KEY)
    half_life = st.sidebar.slider(
        "Simulation half-life",
        min_value=1.0,
        max_value=20.0,
        step=0.5,
        key=HALF_LIFE_KEY,
    )
    speed = st.sidebar.slider("Playback speed", 0.2, 4.0, step=0.1, key=SPEED_KEY)

    c1, c2, c3 = st.sidebar.columns(3)
    play = c1.button("▶ Play", width="stretch", key="decay_play")
    pause = c2.button("⏸ Pause", width="stretch", key="decay_pause")
    reset = c3.button("↺ Reset", width="stretch", key="decay_reset")

    state = decay_state()
    if play:
        state["running"] = True
        state["last_wall_time"] = time.time()
    if pause:
        state["running"] = False
    if reset or needs_reset(isotope_name, display_count, half_life):
        reset_decay_state(isotope_name, display_count, half_life)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "This lab uses a stylised ensemble model. The points are not literal nucleons inside one nucleus."
    )

    return isotope_name, display_count, float(half_life), float(speed)


def get_live_statistics(half_life: float) -> Dict[str, float]:
    state = decay_state()
    n0 = max(1, int(state["theory_n0"] or 1))
    parent_count = int(state["history_parent"][-1])
    daughter_count = int(state["history_daughter"][-1])
    sim_time = float(state["sim_time"])
    theory_parent = float(theoretical_parent_curve(np.array([sim_time]), n0, half_life)[0])
    survival_fraction = parent_count / n0
    theory_fraction = theory_parent / n0
    abs_error = abs(parent_count - theory_parent)
    return {
        "time": sim_time,
        "n0": n0,
        "parent": parent_count,
        "daughter": daughter_count,
        "survival": survival_fraction,
        "theory_survival": theory_fraction,
        "abs_error": abs_error,
    }


def render_half_life_panel(half_life: float) -> None:
    stats = get_live_statistics(half_life)
    n0 = stats["n0"]
    sim_time = stats["time"]

    card(
        "Half-life milestones",
        "Each half-life reduces the expected parent population by a factor of two.",
    )

    rows = []
    for k in range(4):
        time_mark = k * half_life
        expected = n0 / (2 ** k)
        reached = sim_time >= time_mark
        rows.append(
            {
                "Step": f"{k} × t₁⁄₂",
                "Time": f"{time_mark:.2f}",
                "Expected parent": f"{expected:.1f}",
                "Expected fraction": f"{expected / n0:.3f}",
                "Reached?": "Yes" if reached else "No",
            }
        )

    left, right = st.columns([1.05, 1.15])
    with left:
        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch", hide_index=True)
    with right:
        labels = ["Now", "1 × t₁⁄₂", "2 × t₁⁄₂", "3 × t₁⁄₂"]
        fractions = [
            stats["survival"],
            0.5,
            0.25,
            0.125,
        ]
        for label, frac in zip(labels, fractions):
            st.markdown(f"**{label}**")
            st.progress(float(max(0.0, min(1.0, frac))))
            st.markdown(
                f"<div class='decay-mini'>Fraction remaining: {frac:.3f}</div>",
                unsafe_allow_html=True,
            )


def render_statistics_panel(half_life: float) -> None:
    stats = get_live_statistics(half_life)

    card(
        "Live numerical diagnostics",
        "This panel shows what the simulation is doing right now and how far it is from the ideal exponential expectation.",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Initial sample N₀", stats["n0"])
    c2.metric("Survival fraction", f"{stats['survival']:.3f}")
    c3.metric("Theory fraction", f"{stats['theory_survival']:.3f}")
    c4.metric("|Sim − Theory|", f"{stats['abs_error']:.2f}")

    details = pd.DataFrame(
        [
            ("Elapsed time", f"{stats['time']:.2f}"),
            ("Undecayed count", f"{stats['parent']}"),
            ("Decayed count", f"{stats['daughter']}"),
            ("Simulation survival", f"{stats['survival']:.4f}"),
            ("Theoretical survival", f"{stats['theory_survival']:.4f}"),
            ("Absolute count error", f"{stats['abs_error']:.4f}"),
            ("Reference half-life", f"{half_life:.2f}"),
        ],
        columns=["Quantity", "Value"],
    )
    st.dataframe(details, width="stretch", hide_index=True)


def build_export_dataframe(isotope_name: str, half_life: float) -> pd.DataFrame:
    """
    Build a tidy DataFrame of the full simulation history suitable for CSV export.

    Columns
    -------
    time                 Simulation elapsed time (s)
    parent_count         Stochastic undecayed count at each step
    daughter_count       Stochastic decayed count at each step
    survival_fraction    parent_count / N₀
    theory_parent        N₀ · exp(−λt)  — ideal exponential
    theory_daughter      N₀ − theory_parent
    theory_survival      theory_parent / N₀
    sim_minus_theory     parent_count − theory_parent  (signed residual)
    half_lives_elapsed   t / t½
    decay_constant       λ = ln2 / t½  (constant column, for reference)
    isotope              Name of the selected isotope
    decay_mode           Decay channel
    N0                   Initial ensemble size
    half_life_sim        Simulation half-life setting (s)
    real_half_life       Actual physical half-life (text)
    """
    state = decay_state()
    data = ISOTOPES[isotope_name]

    t = np.array(state["history_time"], dtype=float)
    parent = np.array(state["history_parent"], dtype=float)
    daughter = np.array(state["history_daughter"], dtype=float)
    n0 = max(1.0, float(state["theory_n0"] or 1))
    lam = np.log(2.0) / half_life

    theory_parent = n0 * np.exp(-lam * t)
    theory_daughter = n0 - theory_parent

    df = pd.DataFrame(
        {
            "time": np.round(t, 4),
            "parent_count": parent.astype(int),
            "daughter_count": daughter.astype(int),
            "survival_fraction": np.round(parent / n0, 6),
            "theory_parent": np.round(theory_parent, 4),
            "theory_daughter": np.round(theory_daughter, 4),
            "theory_survival": np.round(theory_parent / n0, 6),
            "sim_minus_theory": np.round(parent - theory_parent, 4),
            "half_lives_elapsed": np.round(t / half_life, 4),
            "decay_constant": round(lam, 6),
            "isotope": isotope_name,
            "decay_mode": data["decay_mode"],
            "N0": int(n0),
            "half_life_sim": half_life,
            "real_half_life": data["real_half_life"],
        }
    )
    return df


def render_export_panel(isotope_name: str, half_life: float) -> None:
    """Render the CSV download button and a preview of the export data."""
    state = decay_state()
    if state["alive"] is None or len(state["history_time"]) < 2:
        return

    df = build_export_dataframe(isotope_name, half_life)
    n_rows = len(df)
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    card(
        "📥 Export simulation data",
        f"Download the full history ({n_rows} time steps) as a CSV. "
        "Columns include stochastic counts, theoretical exponential values, "
        "signed residuals, and half-lives elapsed — ready for plotting in Python, Excel, or Origin.",
    )

    dl_col, info_col = st.columns([1, 2])
    with dl_col:
        st.download_button(
            label="⬇ Download CSV",
            data=csv_bytes,
            file_name=f"decay_{isotope_name.replace('-', '').replace(' ', '_')}"
                      f"_hl{half_life:.1f}s.csv",
            mime="text/csv",
            width='stretch',
        )
        st.caption(
            f"{n_rows} rows · {len(df.columns)} columns · "
            f"~{len(csv_bytes) // 1024 + 1} KB"
        )

    with info_col:
        # Show the last 5 rows as a live preview so students can see what they're getting
        st.markdown("<div class='decay-mini'>Preview — last 5 recorded steps:</div>",
                    unsafe_allow_html=True)
        preview_cols = [
            "time", "parent_count", "daughter_count",
            "survival_fraction", "theory_survival", "sim_minus_theory",
            "half_lives_elapsed",
        ]
        st.dataframe(
            df[preview_cols].tail(5).reset_index(drop=True),
            hide_index=True,
            width='stretch',
        )


@st.fragment(run_every="80ms")
def render_live_view(isotope_name: str, half_life: float, speed: float) -> None:
    advance_simulation(isotope_name, speed)

    # ── initialise log-scale toggle in session state ──────────────────────────
    if LOG_SCALE_KEY not in st.session_state:
        st.session_state[LOG_SCALE_KEY] = False

    top_left, top_right = st.columns([1.28, 1.0])

    with top_left:
        card("Live decay scene", "Recoil, glow pulse, and emitted radiation are shown in a stylised microscopic view.")
        fig_scene, ax_scene = plt.subplots(figsize=(8.4, 6.6))
        draw_decay_scene(ax_scene, isotope_name)
        fig_scene.tight_layout(pad=1.1)
        st.pyplot(fig_scene, width="stretch")
        plt.close(fig_scene)

    with top_right:
        # Log-scale toggle sits directly above the population graph
        log_scale = st.session_state[LOG_SCALE_KEY]
        toggle_label = "🔢 Switch to linear scale" if log_scale else "📉 Switch to log scale"
        if st.button(toggle_label, key="decay_log_toggle"):
            st.session_state[LOG_SCALE_KEY] = not log_scale
            log_scale = st.session_state[LOG_SCALE_KEY]

        pop_desc = (
            "Log scale: a straight theory line confirms pure exponential decay."
            if log_scale
            else "Linear scale: compares simulated counts with the theoretical exponential law."
        )
        card("Population comparison", pop_desc)
        fig_pop, ax_pop = plt.subplots(figsize=(7.2, 4.1))
        draw_population_graph(ax_pop, half_life, log_scale=log_scale)
        fig_pop.tight_layout(pad=1.1)
        st.pyplot(fig_pop, width="stretch")
        plt.close(fig_pop)

    # ── activity / count-rate row ─────────────────────────────────────────────
    card(
        "Activity — count rate (−dN/dt)",
        "Activity is what a Geiger counter measures. Blue bars = raw stochastic decays per step; "
        "cyan line = smoothed simulation; yellow dashes = theoretical A(t) = λN₀e<sup>−λt</sup>. "
        "Both curves follow the same exponential shape as the parent population.",
    )
    fig_act, ax_act = plt.subplots(figsize=(14.0, 3.4))
    draw_activity_graph(ax_act, half_life)
    fig_act.tight_layout(pad=1.1)
    st.pyplot(fig_act, width="stretch")
    plt.close(fig_act)

    # ── decay chain panel (only for isotopes with a defined chain) ────────────
    chain = ISOTOPES[isotope_name].get("chain")
    if chain is not None:
        data = ISOTOPES[isotope_name]
        card(
            f"⛓ Decay chain:  {data['symbol']} → {data['daughter_symbol']} → {chain['granddaughter_symbol']}",
            f"The daughter <strong>{data['daughter_symbol']}</strong> is itself radioactive "
            f"(real t½ = {chain['granddaughter_real_half_life']}). "
            "Solid lines = stochastic simulation of all three populations. "
            "Dashed lines = exact Bateman analytical solution. "
            "Watch the daughter population rise, peak, and fall as it is both created and destroyed.",
        )
        # Show chain latex equation
        st.latex(chain["latex"])
        fig_chain, ax_chain = plt.subplots(figsize=(14.0, 4.6))
        draw_chain_graph(ax_chain, isotope_name, half_life)
        fig_chain.tight_layout(pad=1.1)
        st.pyplot(fig_chain, width="stretch")
        plt.close(fig_chain)

    lower_left, lower_right = st.columns([1.0, 1.0])
    with lower_left:
        render_statistics_panel(half_life)
    with lower_right:
        render_half_life_panel(half_life)

    render_metrics()

    st.markdown("---")
    render_export_panel(isotope_name, half_life)


def run() -> None:
    inject_module_style()
    st.title("☢️ Radioactive Decay")
    st.caption(
        "An interactive physics lab for Nuclear Decay"
    )

    isotope_name, _display_count, half_life, speed = render_controls()
    render_header(isotope_name, half_life)
    render_info_panels(isotope_name)
    render_live_view(isotope_name, half_life, speed)