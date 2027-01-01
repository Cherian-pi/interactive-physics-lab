# modules/relativity/be_the_observer.py

import time
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon
from matplotlib.path import Path


# ============================================================
# State
# ============================================================

def init_state():
    defaults = {
        "bto_playing": False,
        "bto_t": 0.0,
        "bto_last": time.time(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def gamma(beta):
    return 1.0 / np.sqrt(1.0 - beta**2)


def move_time():
    st.session_state.bto_t = st.session_state.bto_time_slider


def update_clock(speed, t_min, t_max):
    now = time.time()
    dt = now - st.session_state.bto_last
    st.session_state.bto_last = now

    if st.session_state.bto_playing:
        st.session_state.bto_t += speed * dt
        if st.session_state.bto_t > t_max:
            st.session_state.bto_t = t_min
            st.session_state.bto_playing = False


# ============================================================
# Physics
# ============================================================

def physics(beta, L0, obs_frac):
    """
    Units: c = 1.

    Platform frame:
    Both lightning strikes happen at t = 0.

    Train frame:
    The same two events are not simultaneous.
    """

    g = gamma(beta)
    L_platform = L0 / g

    x_back_p = -L_platform / 2
    x_front_p = L_platform / 2
    x_obs_p0 = obs_frac * L_platform / 2

    def to_train(t, x):
        tp = g * (t - beta * x)
        xp = g * (x - beta * t)
        return tp, xp

    t_back_t, x_back_t = to_train(0.0, x_back_p)
    t_front_t, x_front_t = to_train(0.0, x_front_p)

    x_obs_t = obs_frac * L0 / 2

    # Light arrival times in platform frame
    t_back_arr_p = (x_obs_p0 - x_back_p) / max(1.0 - beta, 1e-9)
    t_front_arr_p = (x_front_p - x_obs_p0) / max(1.0 + beta, 1e-9)

    # Light arrival times in train frame
    t_back_arr_t = t_back_t + abs(x_obs_t - x_back_t)
    t_front_arr_t = t_front_t + abs(x_front_t - x_obs_t)

    return {
        "gamma": g,
        "L_platform": L_platform,
        "L_train": L0,

        "x_back_p": x_back_p,
        "x_front_p": x_front_p,
        "x_obs_p0": x_obs_p0,

        "x_back_t": x_back_t,
        "x_front_t": x_front_t,
        "x_obs_t": x_obs_t,

        "t_back_t": t_back_t,
        "t_front_t": t_front_t,

        "t_back_arr_p": t_back_arr_p,
        "t_front_arr_p": t_front_arr_p,
        "t_back_arr_t": t_back_arr_t,
        "t_front_arr_t": t_front_arr_t,
    }


# ============================================================
# Styling
# ============================================================

def inject_css():
    st.markdown(
        """
        <style>
        .bto-hero {
            padding: 1.15rem 1.35rem;
            border-radius: 1.2rem;
            background: linear-gradient(135deg, #0f172a, #1e293b);
            color: white;
            margin-bottom: 1rem;
        }

        .bto-hero h2 {
            margin: 0;
            font-size: 1.6rem;
        }

        .bto-hero p {
            margin: 0.45rem 0 0 0;
            color: #cbd5e1;
            font-size: 0.98rem;
        }

        .metric-box {
            padding: 0.75rem 0.9rem;
            border-radius: 0.9rem;
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            margin-bottom: 0.45rem;
        }

        .metric-label {
            font-size: 0.78rem;
            color: #64748b;
        }

        .metric-value {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0f172a;
        }

        .explain-box {
            padding: 1rem;
            border-radius: 1rem;
            background: #f8fafc;
            border-left: 5px solid #1e293b;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric(label, value):
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# Drawing helpers
# ============================================================

def draw_train(ax, x_back, x_front, y=0.0, height=1.0):
    length = x_front - x_back

    # Main body
    ax.add_patch(
        Rectangle(
            (x_back, y - height / 2),
            length,
            height,
            facecolor="#dbeafe",
            edgecolor="#1e293b",
            linewidth=2.5,
            zorder=2,
        )
    )

    # Roof
    roof = Polygon(
        [
            [x_back + 0.08 * length, y + height / 2],
            [x_front - 0.08 * length, y + height / 2],
            [x_front - 0.16 * length, y + height * 0.82],
            [x_back + 0.16 * length, y + height * 0.82],
        ],
        closed=True,
        facecolor="#bfdbfe",
        edgecolor="#1e293b",
        linewidth=2,
        zorder=3,
    )
    ax.add_patch(roof)

    # Windows
    for i in range(5):
        wx = x_back + length * (0.18 + i * 0.14)
        ax.add_patch(
            Rectangle(
                (wx, y + 0.04),
                length * 0.08,
                height * 0.28,
                facecolor="#f8fafc",
                edgecolor="#334155",
                linewidth=1,
                zorder=4,
            )
        )

    # Wheels
    for frac in [0.18, 0.38, 0.62, 0.82]:
        wx = x_back + frac * length
        ax.add_patch(Circle((wx, y - height * 0.58), height * 0.13, color="#111827", zorder=4))
        ax.add_patch(Circle((wx, y - height * 0.58), height * 0.055, color="#94a3b8", zorder=5))

    ax.text(x_back, y - 0.95, "Back", ha="center", fontsize=9)
    ax.text(x_front, y - 0.95, "Front", ha="center", fontsize=9)


PERSON = Path.make_compound_path(
    Path.circle((0, 0.78), 0.2),
    Path([(-0.24, 0.52), (0.24, 0.52), (0.24, -0.15), (0.14, -0.15), (0.14, -1), (0.02, -1),
          (0.02, -0.25), (-0.02, -0.25), (-0.02, -1), (-0.14, -1), (-0.14, -0.15), (-0.24, -0.15), (-0.24, 0.52)]),
)
BULB_BASE = Path([(-0.2, -0.5), (0.2, -0.5), (0.2, -0.95), (-0.2, -0.95), (-0.2, -0.5)])

BOLT = Path([(0.15, 1.0), (-0.45, -0.1), (-0.05, -0.1), (-0.2, -1.0), (0.45, 0.2), (0.05, 0.2), (0.4, 1.0), (0.15, 1.0)])


def draw_person(ax, x, y, size, zorder):
    ax.plot(x, y, marker=PERSON, markersize=size, color="#d97706", markeredgewidth=0, zorder=zorder)


def draw_bulb(ax, x, y, size, zorder):
    ax.plot(x, y, marker="o", markersize=size * 1.3, color="#fde047", alpha=0.35, markeredgewidth=0, zorder=zorder)
    ax.plot(x, y, marker="o", markersize=size * 0.65, color="#facc15", markeredgecolor="#a16207", zorder=zorder)
    ax.plot(x, y, marker=BULB_BASE, markersize=size * 0.85, color="#64748b", markeredgewidth=0, zorder=zorder)


def draw_bolt(ax, x, y, size, zorder):
    ax.plot(x, y, marker=BOLT, markersize=size, color="#facc15", markeredgecolor="#a16207", zorder=zorder)


def draw_lightning(ax, x, y, label):
    draw_bolt(ax, x, y, 34, 10)
    ax.text(x, y + 0.45, label, fontsize=9, ha="center", color="#334155")


def draw_observer(ax, x, y):
    draw_person(ax, x, y, 34, 12)
    ax.text(x, y - 0.55, "observer", fontsize=9, ha="center", color="#334155")


def draw_light_pulse(ax, x, y, label):
    draw_bulb(ax, x, y, 26, 11)
    ax.text(x, y + 0.34, label, fontsize=8, ha="center", color="#475569")


# ============================================================
# Platform outside view
# ============================================================

def draw_platform_scene(beta, L0, obs_frac, t):
    ev = physics(beta, L0, obs_frac)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")

    ax.axis("off")
    ax.set_xlim(-L0 * 0.95, L0 * 0.95)
    ax.set_ylim(-2.3, 2.7)

    # Platform
    ax.plot([-L0, L0], [-1.2, -1.2], lw=6, color="#64748b")
    ax.text(-L0 * 0.85, -1.6, "Platform frame: ground is at rest", fontsize=11, color="#334155")

    x_back = ev["x_back_p"] + beta * t
    x_front = ev["x_front_p"] + beta * t
    x_obs = ev["x_obs_p0"] + beta * t

    draw_train(ax, x_back, x_front, y=0.0)
    draw_observer(ax, x_obs, 0.15)

    # Lightning events happen at t = 0 in platform frame
    if t >= 0:
        draw_lightning(ax, ev["x_back_p"], 1.75, "back strike")
        draw_lightning(ax, ev["x_front_p"], 1.75, "front strike")

        x_light_back = ev["x_back_p"] + t
        x_light_front = ev["x_front_p"] - t

        draw_light_pulse(ax, x_light_back, 1.08, "light →")
        draw_light_pulse(ax, x_light_front, 1.08, "← light")

        ax.plot([ev["x_back_p"], x_light_back], [1.08, 1.08], "--", lw=3, color="#f59e0b")
        ax.plot([ev["x_front_p"], x_light_front], [1.08, 1.08], "--", lw=3, color="#f59e0b")

    ax.text(
        0.02,
        0.94,
        f"Platform time t = {t:.2f}",
        transform=ax.transAxes,
        fontsize=12,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cbd5e1"),
    )

    ax.set_title(
        "Platform View: both lightning bolts strike at the same platform time",
        fontsize=15,
        weight="bold",
        pad=15,
    )

    return fig


# ============================================================
# First-person inside-train view
# ============================================================

def draw_inside_train_view(beta, L0, obs_frac, t):
    ev = physics(beta, L0, obs_frac)

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#e0f2fe")
    ax.axis("off")

    ax.set_xlim(-6, 6)
    ax.set_ylim(-3, 3)

    # Cabin wall
    ax.add_patch(
        Rectangle(
            (-5.8, -2.35),
            11.6,
            4.7,
            facecolor="#dbeafe",
            edgecolor="#1e293b",
            linewidth=3,
            zorder=1,
        )
    )

    # Floor and ceiling
    ax.add_patch(Rectangle((-5.8, -2.35), 11.6, 0.55, facecolor="#94a3b8", zorder=2))
    ax.add_patch(Rectangle((-5.8, 1.95), 11.6, 0.4, facecolor="#bfdbfe", zorder=2))

    # Windows
    ax.add_patch(
        Rectangle(
            (-5.2, -0.95),
            2.25,
            1.75,
            facecolor="#f8fafc",
            edgecolor="#334155",
            linewidth=2,
            zorder=3,
        )
    )

    ax.add_patch(
        Rectangle(
            (2.95, -0.95),
            2.25,
            1.75,
            facecolor="#f8fafc",
            edgecolor="#334155",
            linewidth=2,
            zorder=3,
        )
    )

    ax.text(-4.05, -1.25, "BACK OF TRAIN", ha="center", fontsize=10, weight="bold", color="#0f172a")
    ax.text(4.05, -1.25, "FRONT OF TRAIN", ha="center", fontsize=10, weight="bold", color="#0f172a")

    # Observer is fixed in cabin view
    draw_person(ax, 0, -1.35, 44, 10)
    ax.text(0, -2.05, "You are inside the train", ha="center", fontsize=12, weight="bold")

    # Screen positions
    x_back_screen = -4.05
    x_front_screen = 4.05
    x_obs_screen = 0.0

    back_event_time = ev["t_back_t"]
    front_event_time = ev["t_front_t"]

    # Back lightning and signal
    if t >= back_event_time:
        draw_bolt(ax, x_back_screen, 1.2, 42, 12)
        ax.text(x_back_screen, 1.75, "back lightning", ha="center", fontsize=9)

        denom = max(ev["t_back_arr_t"] - back_event_time, 1e-9)
        progress = np.clip((t - back_event_time) / denom, 0.0, 1.0)

        x_light = x_back_screen + progress * (x_obs_screen - x_back_screen)

        draw_bulb(ax, x_light, 0.35, 32, 13)
        ax.plot([x_back_screen, x_light], [0.35, 0.35], "--", lw=3, color="#f59e0b", zorder=11)

        if progress >= 1.0:
            ax.text(
                0,
                0.8,
                "Back light reaches you",
                ha="center",
                fontsize=11,
                weight="bold",
                color="#b45309",
            )

    # Front lightning and signal
    if t >= front_event_time:
        draw_bolt(ax, x_front_screen, 1.2, 42, 12)
        ax.text(x_front_screen, 1.75, "front lightning", ha="center", fontsize=9)

        denom = max(ev["t_front_arr_t"] - front_event_time, 1e-9)
        progress = np.clip((t - front_event_time) / denom, 0.0, 1.0)

        x_light = x_front_screen + progress * (x_obs_screen - x_front_screen)

        draw_bulb(ax, x_light, -0.25, 32, 13)
        ax.plot([x_front_screen, x_light], [-0.25, -0.25], "--", lw=3, color="#f59e0b", zorder=11)

        if progress >= 1.0:
            ax.text(
                0,
                -0.75,
                "Front light reaches you",
                ha="center",
                fontsize=11,
                weight="bold",
                color="#b45309",
            )

    ax.text(
        0,
        2.55,
        f"Inside train frame: t′ = {t:.2f}",
        ha="center",
        fontsize=15,
        weight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#94a3b8"),
    )

    ax.text(
        0,
        2.15,
        "The observer is fixed inside the train. Watch which lightning event exists first in this frame.",
        ha="center",
        fontsize=10,
        color="#334155",
    )

    return fig


# ============================================================
# Spacetime diagram
# ============================================================

def draw_spacetime(beta, L0, obs_frac, frame):
    ev = physics(beta, L0, obs_frac)

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")

    if frame == "Platform observer":
        t_max = max(ev["t_back_arr_p"], ev["t_front_arr_p"]) + 1.5
        t_values = np.linspace(-1.0, t_max, 300)

        xb = ev["x_back_p"] + beta * t_values
        xf = ev["x_front_p"] + beta * t_values
        xo = ev["x_obs_p0"] + beta * t_values

        ax.plot(xb, t_values, lw=2.5, label="Back of train")
        ax.plot(xf, t_values, lw=2.5, label="Front of train")
        ax.plot(xo, t_values, lw=3.0, label="Observer")

        ax.scatter([ev["x_back_p"], ev["x_front_p"]], [0, 0], marker="*", s=160, label="Lightning strikes")

        tb = np.linspace(0, ev["t_back_arr_p"], 100)
        tf = np.linspace(0, ev["t_front_arr_p"], 100)

        ax.plot(ev["x_back_p"] + tb, tb, "--", lw=2, label="Light from back")
        ax.plot(ev["x_front_p"] - tf, tf, "--", lw=2, label="Light from front")

        ax.set_title("Spacetime diagram: platform frame")

    else:
        t_min = min(ev["t_back_t"], ev["t_front_t"]) - 1.0
        t_max = max(ev["t_back_arr_t"], ev["t_front_arr_t"]) + 1.5
        t_values = np.linspace(t_min, t_max, 300)

        ax.plot(np.full_like(t_values, -L0 / 2), t_values, lw=2.5, label="Back of train")
        ax.plot(np.full_like(t_values, L0 / 2), t_values, lw=2.5, label="Front of train")
        ax.plot(np.full_like(t_values, ev["x_obs_t"]), t_values, lw=3.0, label="Observer")

        ax.scatter(
            [ev["x_back_t"], ev["x_front_t"]],
            [ev["t_back_t"], ev["t_front_t"]],
            marker="*",
            s=160,
            label="Lightning strikes",
        )

        tb = np.linspace(ev["t_back_t"], ev["t_back_arr_t"], 100)
        tf = np.linspace(ev["t_front_t"], ev["t_front_arr_t"], 100)

        ax.plot(-L0 / 2 + (tb - ev["t_back_t"]), tb, "--", lw=2, label="Light from back")
        ax.plot(L0 / 2 - (tf - ev["t_front_t"]), tf, "--", lw=2, label="Light from front")

        ax.set_title("Spacetime diagram: train frame")

    ax.set_xlabel("position")
    ax.set_ylabel("time")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    return fig


# ============================================================
# Main
# ============================================================

def run():
    init_state()
    inject_css()

    st.markdown(
        """
        <div class="bto-hero">
            <h2>Be the Observer: Relativity of Simultaneity</h2>
            <p>
            Watch the same lightning experiment from the platform and from inside the train.
            The train view is first-person: you are the observer inside the carriage.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([0.31, 0.69], gap="large")

    with left:
        st.subheader("Experiment controls")

        frame = st.radio(
            "Observer frame",
            ["Platform observer", "Train observer"],
            key="bto_frame",
        )

        beta = st.slider(
            "Train speed, v/c",
            0.00,
            0.95,
            0.60,
            0.01,
            key="bto_beta",
        )

        L0 = st.slider(
            "Proper train length",
            6.0,
            20.0,
            12.0,
            0.5,
            key="bto_L0",
        )

        obs_frac = st.slider(
            "Observer position inside train",
            -1.0,
            1.0,
            0.0,
            0.05,
            key="bto_obs_frac",
            help="-1 = near back, 0 = middle, +1 = near front",
        )

        speed = st.slider(
            "Animation speed",
            0.2,
            4.0,
            1.0,
            0.1,
            key="bto_speed",
        )

        ev = physics(beta, L0, obs_frac)

        if frame == "Platform observer":
            t_min = -0.6
            t_max = max(ev["t_back_arr_p"], ev["t_front_arr_p"]) + 1.8
        else:
            t_min = min(ev["t_back_t"], ev["t_front_t"]) - 0.8
            t_max = max(ev["t_back_arr_t"], ev["t_front_arr_t"]) + 1.8

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Play", width="stretch"):
                st.session_state.bto_playing = True
                st.session_state.bto_last = time.time()

        with col2:
            if st.button("Pause", width="stretch"):
                st.session_state.bto_playing = False

        if st.button("Reset", width="stretch"):
            st.session_state.bto_t = t_min
            st.session_state.bto_playing = False
            st.session_state.bto_last = time.time()

        st.session_state.bto_t = float(np.clip(st.session_state.bto_t, t_min, t_max))
        st.session_state.bto_time_slider = st.session_state.bto_t
        st.slider(
            "Time",
            float(t_min),
            float(t_max),
            step=0.02,
            key="bto_time_slider",
            on_change=move_time,
        )

        st.divider()

        metric("Lorentz factor γ", f"{ev['gamma']:.3f}")
        metric("Train length in platform frame", f"{ev['L_platform']:.2f}")
        metric("Train length in train frame", f"{ev['L_train']:.2f}")

        if frame == "Platform observer":
            metric("Back light reaches observer", f"t = {ev['t_back_arr_p']:.2f}")
            metric("Front light reaches observer", f"t = {ev['t_front_arr_p']:.2f}")
        else:
            metric("Back strike time", f"t′ = {ev['t_back_t']:.2f}")
            metric("Front strike time", f"t′ = {ev['t_front_t']:.2f}")
            metric("Back light reaches you", f"t′ = {ev['t_back_arr_t']:.2f}")
            metric("Front light reaches you", f"t′ = {ev['t_front_arr_t']:.2f}")

    update_clock(speed, t_min, t_max)

    with right:
        view = st.radio(
            "View mode",
            ["Observer scene", "Spacetime diagram", "Physics explanation"],
            horizontal=True,
            key="bto_view",
            label_visibility="collapsed",
        )

        if view == "Observer scene":
            if frame == "Train observer":
                fig = draw_inside_train_view(beta, L0, obs_frac, st.session_state.bto_t)
            else:
                fig = draw_platform_scene(beta, L0, obs_frac, st.session_state.bto_t)

            st.pyplot(fig, width="stretch")
            plt.close(fig)

            if frame == "Train observer":
                st.caption(
                    "Train observer mode is now first-person: you stay fixed inside the carriage. "
                    "The back and front lightning signals move toward you from inside the train."
                )
            else:
                st.caption(
                    "Platform observer mode shows the outside view. Both lightning strikes are simultaneous in this frame."
                )

            if st.session_state.bto_playing:
                time.sleep(0.035)
                st.rerun()

        elif view == "Spacetime diagram":
            fig = draw_spacetime(beta, L0, obs_frac, frame)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            st.caption(
                "The spacetime diagram explains the event ordering after you observe the scene."
            )

        else:
            st.markdown(
                """
                <div class="explain-box">
                <h3>What this experiment is showing</h3>

                <p>
                In the platform frame, the two lightning bolts are defined to strike the front and back
                of the moving train at the same platform time.
                </p>

                <p>
                In the train frame, the same two events are assigned different times.
                This is not just because light takes time to reach the observer.
                It comes from the Lorentz transformation.
                </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.latex(r"t' = \gamma\left(t - \frac{vx}{c^2}\right)")

            st.markdown(
                """
                Because the front and back lightning strikes happen at different positions, the term

                $$
                -\\frac{vx}{c^2}
                $$

                changes the time coordinate assigned to each event.

                ### Important distinction

                - The lightning bolt means the **event itself happened**
                - The light bulb means the **light signal is travelling**
                - The person means the **observer receives information**

                The observer seeing the light and the event happening are not the same thing.
                That is the main physics point.
                """
            )