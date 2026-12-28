import time
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.patches import Rectangle, Circle


# ============================================================
# CONFIG
# ============================================================

C = 1.0  # natural units
REAR_COLOR = "#4C78A8"
FRONT_COLOR = "#E45756"
TRAIN_COLOR = "#2F4F4F"
PLATFORM_COLOR = "#666666"
OBSERVER_COLOR = "#222222"

SECTION_OPTIONS = [
    "Time Dilation",
    "Length Contraction",
    "Simultaneity",
    "Spacetime Diagram",
    "Velocity Addition",
    "Twin Paradox",
]


# ============================================================
# PHYSICS HELPERS
# ============================================================

def clip_beta(beta):
    return float(np.clip(beta, -0.999999, 0.999999))


def lorentz_factor(beta):
    beta = clip_beta(beta)
    return 1.0 / np.sqrt(1.0 - beta**2)


def time_dilation(proper_time, beta):
    return lorentz_factor(beta) * proper_time


def length_contraction(proper_length, beta):
    return proper_length / lorentz_factor(beta)


def lorentz_transform(x, t, beta):
    beta = clip_beta(beta)
    gamma = lorentz_factor(beta)
    x_prime = gamma * (x - beta * t)
    t_prime = gamma * (t - beta * x)
    return x_prime, t_prime


def inverse_lorentz_transform(x_prime, t_prime, beta):
    beta = clip_beta(beta)
    gamma = lorentz_factor(beta)
    x = gamma * (x_prime + beta * t_prime)
    t = gamma * (t_prime + beta * x_prime)
    return x, t


def spacetime_interval(x, t):
    return t**2 - x**2


def classify_interval(s2, tol=1e-9):
    if s2 > tol:
        return "Timelike"
    if s2 < -tol:
        return "Spacelike"
    return "Lightlike"


def velocity_addition(u, v):
    denom = 1.0 + u * v
    if abs(denom) < 1e-12:
        return np.sign(u + v) * 0.999999
    return clip_beta((u + v) / denom)


def twin_ages(proper_time, beta):
    gamma = lorentz_factor(abs(beta))
    earth_time = gamma * proper_time
    traveler_time = proper_time
    return earth_time, traveler_time


# ============================================================
# SIMULTANEITY HELPERS
# ============================================================

def simultaneity_platform_events(train_length):
    rear_event = (-train_length / 2.0, 0.0)
    front_event = (train_length / 2.0, 0.0)
    return rear_event, front_event


def simultaneity_train_events(train_length, beta):
    rear_pf, front_pf = simultaneity_platform_events(train_length)
    rear_tf = lorentz_transform(rear_pf[0], rear_pf[1], beta)
    front_tf = lorentz_transform(front_pf[0], front_pf[1], beta)
    return rear_tf, front_tf


def pulse_radius(current_time, emission_time):
    return max(0.0, current_time - emission_time)


# ============================================================
# SESSION STATE
# ============================================================

def init_anim_state(prefix):
    defaults = {
        f"{prefix}_playing": False,
        f"{prefix}_sim_time": 0.0,
        f"{prefix}_last_update": time.time(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def update_anim_state(prefix, speed=1.0):
    now = time.time()
    last = st.session_state[f"{prefix}_last_update"]

    if st.session_state[f"{prefix}_playing"]:
        dt = now - last
        st.session_state[f"{prefix}_sim_time"] += dt * speed

    st.session_state[f"{prefix}_last_update"] = now


def play_anim(prefix):
    st.session_state[f"{prefix}_playing"] = True
    st.session_state[f"{prefix}_last_update"] = time.time()


def pause_anim(prefix):
    st.session_state[f"{prefix}_playing"] = False


def reset_anim(prefix):
    st.session_state[f"{prefix}_playing"] = False
    st.session_state[f"{prefix}_sim_time"] = 0.0
    st.session_state[f"{prefix}_last_update"] = time.time()


def pause_all_other_animations(active_prefix):
    anim_prefixes = ["sr_td", "sr_lc", "sr_sim"]
    for prefix in anim_prefixes:
        if prefix != active_prefix and f"{prefix}_playing" in st.session_state:
            st.session_state[f"{prefix}_playing"] = False


# ============================================================
# UI HELPERS
# ============================================================

def apply_page_styling():
    st.markdown(
        """
        <style>
        .sr-card {
            border: 1px solid rgba(128,128,128,0.18);
            border-radius: 18px;
            padding: 1rem 1rem 0.85rem 1rem;
            background: rgba(255,255,255,0.03);
            margin-bottom: 0.8rem;
            min-height: 112px;
        }
        .sr-card h4 {
            margin: 0 0 0.35rem 0;
            font-size: 1rem;
        }
        .sr-card p {
            margin: 0;
            font-size: 0.92rem;
            line-height: 1.45;
        }
        .sr-caption {
            font-size: 0.88rem;
            opacity: 0.85;
            margin-top: 0.15rem;
            margin-bottom: 0.8rem;
        }
        .sr-small-note {
            font-size: 0.88rem;
            opacity: 0.82;
            margin-top: 0.45rem;
            line-height: 1.4;
        }
        .sr-guide {
            border-left: 3px solid rgba(120,120,120,0.45);
            padding-left: 0.8rem;
            margin: 0.35rem 0 0.8rem 0;
            opacity: 0.92;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def intro_cards():
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="sr-card">
                <h4>What this module teaches</h4>
                <p>How time, length, simultaneity, and motion depend on the observer's frame in special relativity.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="sr-card">
                <h4>How to use it</h4>
                <p>Adjust one slider at a time, watch the main live view, then use the lower comparison plots to interpret what changed.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="sr-card">
                <h4>Best learning order</h4>
                <p>Start with time dilation and length contraction. Then move to simultaneity. Use the spacetime section after the observer picture feels clear.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def section_header(title, subtitle=""):
    st.markdown(f"## {title}")
    if subtitle:
        st.markdown(subtitle)


def metric_row(items):
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)


def control_buttons(prefix):
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Play", key=f"{prefix}_play_btn", width="stretch"):
            play_anim(prefix)
    with c2:
        if st.button("Pause", key=f"{prefix}_pause_btn", width="stretch"):
            pause_anim(prefix)
    with c3:
        if st.button("Reset", key=f"{prefix}_reset_btn", width="stretch"):
            reset_anim(prefix)


def explanation_box(text):
    st.info(text)


def plot_caption(text):
    st.markdown(f"<div class='sr-caption'>{text}</div>", unsafe_allow_html=True)


def setup_axes(ax, title="", xlabel="", ylabel="", equal=False):
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.22)
    if equal:
        ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_alpha(0.4)


def control_visual_layout():
    return st.columns([1, 2])


def learning_guide(lines):
    joined = "".join([f"<div>{line}</div>" for line in lines])
    st.markdown(f"<div class='sr-guide'>{joined}</div>", unsafe_allow_html=True)


# ============================================================
# DRAW HELPERS
# ============================================================

def draw_observer(ax, x, y, label, color=OBSERVER_COLOR, dy_text=-0.14):
    ax.scatter([x], [y], s=90, color=color, zorder=5)
    ax.text(x, y + dy_text, label, ha="center", fontsize=9)


def draw_train_body(ax, x_left, y_bottom, length, height, label=None):
    body = Rectangle(
        (x_left, y_bottom),
        length,
        height,
        fill=False,
        lw=2.2,
        edgecolor=TRAIN_COLOR,
        joinstyle="round"
    )
    ax.add_patch(body)
    if label:
        ax.text(x_left + length / 2, y_bottom + height + 0.1, label, ha="center", fontsize=9)


def draw_event_marker(ax, x, y, label, color):
    ax.scatter([x], [y], s=72, color=color, zorder=6)
    ax.text(x, y + 0.1, label, ha="center", fontsize=9, color=color)


def draw_pulse(ax, x, y, radius, color):
    if radius > 0:
        ax.add_patch(Circle((x, y), radius, fill=False, alpha=0.35, lw=2, edgecolor=color))


# ============================================================
# PLOTS: TIME DILATION
# ============================================================

def plot_light_clock(beta, sim_time, proper_time_interval):
    gamma = lorentz_factor(beta)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    clock_height = 1.0
    period = max(0.4, proper_time_interval)

    phase = (sim_time / period) % 2.0
    if phase <= 1.0:
        y_photon = phase * clock_height
    else:
        y_photon = (2.0 - phase) * clock_height

    ax = axes[0]
    ax.plot([0, 0], [0, clock_height], lw=2.2, color=TRAIN_COLOR)
    ax.scatter([0, 0], [0, clock_height], s=70, color=TRAIN_COLOR)
    ax.scatter([0], [y_photon], s=110, color=FRONT_COLOR)
    ax.plot([0, 0], [0, y_photon], linestyle="--", alpha=0.7, color=FRONT_COLOR)
    ax.set_xlim(-0.8, 0.8)
    ax.set_ylim(-0.2, 1.25)
    setup_axes(ax, "Clock Rest Frame", "x", "y")

    ax = axes[1]
    x_center = -1.2 + (sim_time * abs(beta) * 0.8) % 2.8
    ax.plot([x_center, x_center], [0, clock_height], lw=2.2, color=TRAIN_COLOR)
    ax.scatter([x_center, x_center], [0, clock_height], s=70, color=TRAIN_COLOR)
    ax.scatter([x_center], [y_photon], s=110, color=FRONT_COLOR)

    if phase <= 1.0:
        ax.plot([x_center - 0.35, x_center], [0, y_photon], linestyle="--", alpha=0.75, color=FRONT_COLOR)
    else:
        ax.plot([x_center - 0.35, x_center], [0, clock_height], linestyle="--", alpha=0.45, color=FRONT_COLOR)
        ax.plot([x_center, x_center], [clock_height, y_photon], linestyle="--", alpha=0.75, color=FRONT_COLOR)

    direction = 1 if beta >= 0 else -1
    ax.annotate(
        "",
        xy=(x_center + 0.55 * direction, -0.08),
        xytext=(x_center + 0.05 * direction, -0.08),
        arrowprops=dict(arrowstyle="->", lw=2),
    )
    ax.text(x_center + 0.15 * direction, -0.18, f"v = {beta:.2f}c", fontsize=10)

    ax.set_xlim(-1.8, 2.2)
    ax.set_ylim(-0.2, 1.25)
    setup_axes(ax, f"Observer View (γ = {gamma:.3f})", "x", "y")

    fig.tight_layout()
    return fig


def plot_gamma_curve(beta):
    betas = np.linspace(0.0, 0.99, 400)
    gammas = 1.0 / np.sqrt(1 - betas**2)

    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    ax.plot(betas, gammas, lw=2.3)
    ax.scatter([abs(beta)], [lorentz_factor(abs(beta))], s=70, color=FRONT_COLOR)
    setup_axes(ax, "Lorentz Factor vs Velocity", r"$|v|/c$", r"$\gamma$")
    fig.tight_layout()
    return fig


def plot_time_comparison(proper_time, beta):
    observed = time_dilation(proper_time, abs(beta))

    fig, ax = plt.subplots(figsize=(6.2, 4.1))
    ax.bar(["Proper time", "Observed time"], [proper_time, observed])
    setup_axes(ax, "Elapsed Time Comparison", "", "Time")
    fig.tight_layout()
    return fig


# ============================================================
# PLOTS: LENGTH CONTRACTION
# ============================================================

def plot_length_frames(beta, proper_length, sim_time):
    contracted = length_contraction(proper_length, abs(beta))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    y0 = 0.55
    h = 0.24

    ax = axes[0]
    x0 = 0.8
    rect = Rectangle((x0, y0), proper_length, h, fill=False, lw=2.2, edgecolor=TRAIN_COLOR)
    ax.add_patch(rect)
    ax.annotate("", xy=(x0, 0.25), xytext=(x0 + proper_length, 0.25),
                arrowprops=dict(arrowstyle="<->", lw=2))
    ax.text(x0 + proper_length / 2, 0.10, rf"$L_0 = {proper_length:.2f}$", ha="center")
    ax.set_xlim(0, max(5.5, proper_length + 2.0))
    ax.set_ylim(0, 1.2)
    ax.set_yticks([])
    setup_axes(ax, "Rest Frame", "x", "")

    ax = axes[1]
    x_shift = (sim_time * abs(beta) * 0.9) % 2.0
    x1 = 0.8 + x_shift
    rect2 = Rectangle((x1, y0), contracted, h, fill=False, lw=2.2, edgecolor=TRAIN_COLOR)
    ax.add_patch(rect2)
    ax.annotate("", xy=(x1, 0.25), xytext=(x1 + contracted, 0.25),
                arrowprops=dict(arrowstyle="<->", lw=2))
    ax.text(x1 + contracted / 2, 0.10, rf"$L = {contracted:.2f}$", ha="center")

    direction = 1 if beta >= 0 else -1
    ax.annotate(
        "",
        xy=(x1 + contracted + 0.75 * direction, 0.87),
        xytext=(x1 + contracted + 0.15 * direction, 0.87),
        arrowprops=dict(arrowstyle="->", lw=2),
    )
    ax.text(x1 + contracted + 0.30 * direction, 0.95, f"{beta:.2f}c", fontsize=10)

    ax.set_xlim(0, max(5.5, proper_length + 2.0))
    ax.set_ylim(0, 1.2)
    ax.set_yticks([])
    setup_axes(ax, "Observed Moving Frame", "x", "")

    fig.tight_layout()
    return fig


def plot_length_ratio_curve(beta):
    betas = np.linspace(0.0, 0.99, 400)
    ratios = np.sqrt(1 - betas**2)

    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    ax.plot(betas, ratios, lw=2.3)
    ax.scatter([abs(beta)], [np.sqrt(1 - abs(beta)**2)], s=70, color=FRONT_COLOR)
    setup_axes(ax, "Length Ratio vs Velocity", r"$|v|/c$", r"$L/L_0$")
    fig.tight_layout()
    return fig


def plot_length_comparison(proper_length, beta):
    contracted = length_contraction(proper_length, abs(beta))

    fig, ax = plt.subplots(figsize=(6.2, 4.1))
    ax.bar(["Proper length", "Observed length"], [proper_length, contracted])
    setup_axes(ax, "Length Comparison", "", "Length")
    fig.tight_layout()
    return fig


# ============================================================
# PLOTS: SIMULTANEITY
# ============================================================

def plot_platform_observer_scene(train_length, beta, current_time):
    fig, ax = plt.subplots(figsize=(11, 4.8))

    L = train_length
    rear0, front0 = -L / 2.0, L / 2.0

    x_mid = beta * current_time
    x_rear = x_mid - L / 2.0
    x_front = x_mid + L / 2.0

    train_y = 0.72
    h = 0.30

    ax.plot([-12, 12], [0.0, 0.0], lw=2.1, color=PLATFORM_COLOR)

    draw_train_body(ax, x_rear, train_y, L, h)
    draw_observer(ax, 0.0, 0.0, "Platform observer")
    draw_observer(ax, x_mid, train_y + h / 2, "Observer in train")

    rear_event_x, rear_event_t = rear0, 0.0
    front_event_x, front_event_t = front0, 0.0

    draw_event_marker(ax, rear_event_x, train_y + h, "Rear bolt", REAR_COLOR)
    draw_event_marker(ax, front_event_x, train_y + h, "Front bolt", FRONT_COLOR)

    r_rear = pulse_radius(current_time, rear_event_t)
    r_front = pulse_radius(current_time, front_event_t)

    draw_pulse(ax, rear_event_x, train_y + h, r_rear, REAR_COLOR)
    draw_pulse(ax, front_event_x, train_y + h, r_front, FRONT_COLOR)

    direction = 1 if beta >= 0 else -1
    ax.annotate(
        "",
        xy=(x_front + 1.2 * direction, train_y + 0.10),
        xytext=(x_front + 0.35 * direction, train_y + 0.10),
        arrowprops=dict(arrowstyle="->", lw=2),
    )
    ax.text(x_front + 0.55 * direction, train_y + 0.20, f"train speed = {beta:.2f}c", fontsize=10)

    ax.text(
        0.02, 0.97,
        f"Platform time t = {current_time:.2f}\nBolts are simultaneous here",
        transform=ax.transAxes,
        ha="left", va="top",
        bbox=dict(boxstyle="round", alpha=0.12),
        fontsize=10
    )

    ax.set_xlim(-12, 12)
    ax.set_ylim(-0.7, 3.4)
    ax.set_yticks([])
    setup_axes(ax, "Platform Frame: Live Observer View", "x", "")
    fig.tight_layout()
    return fig


def plot_train_observer_scene(train_length, beta, current_time_prime):
    fig, ax = plt.subplots(figsize=(11, 4.8))

    L = train_length
    rear_event_tf, front_event_tf = simultaneity_train_events(L, beta)

    x_rear = -L / 2.0
    x_front = L / 2.0
    x_mid = 0.0

    train_y = 0.72
    h = 0.30

    xs = np.linspace(-12, 12, 300)
    platform_shift = -beta * current_time_prime
    ax.plot(xs + platform_shift, np.zeros_like(xs), lw=2.1, color=PLATFORM_COLOR)

    draw_train_body(ax, x_rear, train_y, L, h)
    draw_observer(ax, x_mid, train_y + h / 2, "Observer in train")
    draw_observer(ax, platform_shift, 0.0, "Platform midpoint")

    rear_xp, rear_tp = rear_event_tf
    front_xp, front_tp = front_event_tf

    draw_event_marker(ax, rear_xp, train_y + h, "Rear bolt", REAR_COLOR)
    draw_event_marker(ax, front_xp, train_y + h, "Front bolt", FRONT_COLOR)

    r_rear = pulse_radius(current_time_prime, rear_tp)
    r_front = pulse_radius(current_time_prime, front_tp)

    draw_pulse(ax, rear_xp, train_y + h, r_rear, REAR_COLOR)
    draw_pulse(ax, front_xp, train_y + h, r_front, FRONT_COLOR)

    direction = -1 if beta >= 0 else 1
    ax.annotate(
        "",
        xy=(platform_shift + 1.2 * direction, -0.22),
        xytext=(platform_shift + 0.35 * direction, -0.22),
        arrowprops=dict(arrowstyle="->", lw=2),
    )
    ax.text(platform_shift + 0.45 * direction, -0.36, "platform moves", fontsize=9)

    ax.text(
        0.02, 0.97,
        f"Train time t' = {current_time_prime:.2f}\nRear event t' = {rear_tp:.2f}\nFront event t' = {front_tp:.2f}",
        transform=ax.transAxes,
        ha="left", va="top",
        bbox=dict(boxstyle="round", alpha=0.12),
        fontsize=10
    )

    ax.set_xlim(-12, 12)
    ax.set_ylim(-0.7, 3.4)
    ax.set_yticks([])
    setup_axes(ax, "Train Frame: Live Observer View", "x'", "")
    fig.tight_layout()
    return fig


def plot_simultaneity_worldlines(train_length, beta, sim_time):
    fig, ax = plt.subplots(figsize=(8.2, 6.4))

    L = train_length
    b = beta
    tmax = max(4.0, sim_time + 1.5)
    ts = np.linspace(0.0, tmax, 300)

    x_mid = b * ts
    x_rear = -L / 2 + b * ts
    x_front = L / 2 + b * ts

    ax.plot(x_rear, ts, lw=2.2, color=REAR_COLOR, label="Rear of train")
    ax.plot(x_mid, ts, lw=2.2, color=TRAIN_COLOR, label="Midpoint of train")
    ax.plot(x_front, ts, lw=2.2, color=FRONT_COLOR, label="Front of train")
    ax.plot(np.zeros_like(ts), ts, lw=2.0, linestyle="--", color=PLATFORM_COLOR, label="Platform midpoint")

    rear_event = (-L / 2, 0.0)
    front_event = (L / 2, 0.0)
    ax.scatter([rear_event[0]], [0], s=80, color=REAR_COLOR)
    ax.scatter([front_event[0]], [0], s=80, color=FRONT_COLOR)

    t_light = np.linspace(0.0, tmax, 300)
    ax.plot(rear_event[0] + t_light, t_light, linestyle=":", lw=2, color=REAR_COLOR)
    ax.plot(rear_event[0] - t_light, t_light, linestyle=":", lw=2, color=REAR_COLOR)
    ax.plot(front_event[0] + t_light, t_light, linestyle=":", lw=2, color=FRONT_COLOR)
    ax.plot(front_event[0] - t_light, t_light, linestyle=":", lw=2, color=FRONT_COLOR)

    current_t = min(sim_time, tmax)
    ax.axhline(current_t, lw=1.2, alpha=0.7, color=TRAIN_COLOR)
    ax.scatter(
        [-L / 2 + b * current_t, b * current_t, L / 2 + b * current_t],
        [current_t, current_t, current_t],
        s=45,
        color=[REAR_COLOR, TRAIN_COLOR, FRONT_COLOR]
    )

    rear_tf, front_tf = simultaneity_train_events(L, b)
    dt_prime = front_tf[1] - rear_tf[1]

    ax.text(
        0.02, 0.98,
        f"Rear event: t'={rear_tf[1]:.3f}\nFront event: t'={front_tf[1]:.3f}\nΔt'={dt_prime:.3f}",
        transform=ax.transAxes,
        ha="left", va="top",
        bbox=dict(boxstyle="round", alpha=0.12),
        fontsize=10
    )

    ax.set_xlim(-max(6, L), max(6, L))
    ax.set_ylim(0, tmax)
    setup_axes(ax, "Worldlines and Light Signals", "x", "t")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def plot_simultaneity_arrival_bars(train_length, beta):
    rear_event_tf, front_event_tf = simultaneity_train_events(train_length, beta)
    rear_tprime = rear_event_tf[1]
    front_tprime = front_event_tf[1]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))

    ax = axes[0]
    ax.bar(["Rear bolt", "Front bolt"], [0.0, 0.0], color=[REAR_COLOR, FRONT_COLOR])
    setup_axes(ax, "Platform Frame Event Times", "", "t")

    ax = axes[1]
    ax.bar(["Rear bolt", "Front bolt"], [rear_tprime, front_tprime], color=[REAR_COLOR, FRONT_COLOR])
    ax.axhline(0, lw=1, color=PLATFORM_COLOR)
    setup_axes(ax, "Train Frame Event Times", "", "t'")

    fig.tight_layout()
    return fig


# ============================================================
# PLOTS: SPACETIME
# ============================================================

def plot_event_picture(event_x, event_t):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter([event_x], [event_t], s=90, color=FRONT_COLOR)
    ax.plot([event_x, event_x], [0, event_t], linestyle=":", lw=1.2, color=FRONT_COLOR)
    ax.plot([0, event_x], [event_t, event_t], linestyle=":", lw=1.2, color=FRONT_COLOR)
    ax.axhline(0, lw=1, color=PLATFORM_COLOR)
    ax.axvline(0, lw=1, color=PLATFORM_COLOR)
    lim = max(5.5, abs(event_x) + 1.5, abs(event_t) + 1.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    setup_axes(ax, "Single Event in Space and Time", "Position x", "Time t")
    fig.tight_layout()
    return fig


def plot_spacetime_diagram(beta, event_x, event_t,
                           show_light_cone=True,
                           show_moving_axes=True,
                           show_worldlines=True,
                           show_projection=True):
    gamma = lorentz_factor(beta)
    x_prime, t_prime = lorentz_transform(event_x, event_t, beta)
    s2 = spacetime_interval(event_x, event_t)

    fig, ax = plt.subplots(figsize=(7.2, 7.0))
    lim = max(6.0, abs(event_x) + 1.5, abs(event_t) + 1.5)
    xs = np.linspace(-lim, lim, 400)

    if show_light_cone:
        ax.plot(xs, xs, linestyle="--", lw=1.4, color=PLATFORM_COLOR, label="Light cone")
        ax.plot(xs, -xs, linestyle="--", lw=1.4, color=PLATFORM_COLOR)

    if show_worldlines:
        ts = np.linspace(-lim, lim, 300)
        ax.plot(np.zeros_like(ts), ts, lw=2, color=TRAIN_COLOR, label="Rest observer")
        ax.plot(beta * ts, ts, lw=2, color=FRONT_COLOR, label="Moving observer")

    ax.scatter([event_x], [event_t], s=90, color=REAR_COLOR, label="Event")
    ax.text(event_x + 0.12, event_t + 0.12, f"E({event_x:.2f}, {event_t:.2f})", fontsize=9)

    if show_projection:
        ax.plot([event_x, event_x], [0, event_t], linestyle=":", lw=1.2, color=REAR_COLOR)
        ax.plot([0, event_x], [event_t, event_t], linestyle=":", lw=1.2, color=REAR_COLOR)

    if show_moving_axes:
        ax.plot(xs, beta * xs, lw=1.8, color=REAR_COLOR, label=r"$x'$ axis")
        ts = np.linspace(-lim, lim, 300)
        ax.plot(beta * ts, ts, lw=1.8, color=FRONT_COLOR, label=r"$t'$ axis")

    ax.text(
        0.03, 0.97,
        f"γ = {gamma:.3f}\nx' = {x_prime:.3f}\nt' = {t_prime:.3f}\ns² = {s2:.3f}",
        transform=ax.transAxes,
        ha="left", va="top",
        bbox=dict(boxstyle="round", alpha=0.12),
        fontsize=10
    )

    ax.axhline(0, lw=1, color=PLATFORM_COLOR)
    ax.axvline(0, lw=1, color=PLATFORM_COLOR)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    setup_axes(ax, "Minkowski Diagram", "x", "t", equal=True)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def plot_frame_coordinate_compare(beta, event_x, event_t):
    xp, tp = lorentz_transform(event_x, event_t, beta)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.scatter([event_x], [event_t], s=80, color=REAR_COLOR)
    ax.axhline(0, lw=1, color=PLATFORM_COLOR)
    ax.axvline(0, lw=1, color=PLATFORM_COLOR)
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    setup_axes(ax, "Unprimed Frame", "x", "t")

    ax = axes[1]
    ax.scatter([xp], [tp], s=80, color=FRONT_COLOR)
    ax.axhline(0, lw=1, color=PLATFORM_COLOR)
    ax.axvline(0, lw=1, color=PLATFORM_COLOR)
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    setup_axes(ax, "Primed Frame", "x'", "t'")

    fig.tight_layout()
    return fig


def plot_interval_regions():
    xs = np.linspace(-5, 5, 400)

    fig, ax = plt.subplots(figsize=(6.5, 5.3))
    ax.plot(xs, xs, linestyle="--", lw=1.4, color=PLATFORM_COLOR, label="Lightlike")
    ax.plot(xs, -xs, linestyle="--", lw=1.4, color=PLATFORM_COLOR)

    ax.fill_between(xs, xs, 5, alpha=0.15, label="Timelike future")
    ax.fill_between(xs, -5, -xs, alpha=0.15, label="Timelike past")
    ax.fill_between(xs, -xs, xs, alpha=0.08, label="Spacelike")

    ax.axhline(0, lw=1, color=PLATFORM_COLOR)
    ax.axvline(0, lw=1, color=PLATFORM_COLOR)
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    setup_axes(ax, "Interval Regions", "x", "t", equal=True)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


# ============================================================
# PLOTS: EXTRA
# ============================================================

def plot_velocity_addition(u, v):
    result = velocity_addition(u, v)

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.bar(["u", "v", "u ⊕ v"], [u, v, result], color=[REAR_COLOR, FRONT_COLOR, TRAIN_COLOR])
    ax.axhline(1.0, linestyle="--", lw=1, color=PLATFORM_COLOR)
    ax.axhline(-1.0, linestyle="--", lw=1, color=PLATFORM_COLOR)
    setup_axes(ax, "Einstein Velocity Addition", "", "Velocity / c")
    fig.tight_layout()
    return fig


def plot_twin_paradox(proper_time, beta):
    earth_time, traveler_time = twin_ages(proper_time, beta)

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.bar(["Traveler proper time", "Earth elapsed time"], [traveler_time, earth_time], color=[FRONT_COLOR, TRAIN_COLOR])
    setup_axes(ax, "Twin-Paradox Style Time Comparison", "", "Time")
    fig.tight_layout()
    return fig


# ============================================================
# TABS / SECTIONS
# ============================================================

def time_dilation_tab():
    prefix = "sr_td"
    init_anim_state(prefix)
    pause_all_other_animations(prefix)

    section_header(
        "Time Dilation",
        "Start here: compare a clock in its own rest frame with the same clock seen by an observer who sees it moving."
    )

    control_col, visual_col = control_visual_layout()

    with control_col:
        beta = st.slider("Velocity (v/c)", -0.99, 0.99, 0.60, 0.01, key="sr_td_beta")
        proper_time_interval = st.slider("Proper time interval", 0.5, 10.0, 2.0, 0.1, key="sr_td_tau")
        anim_speed = st.slider("Animation speed", 0.2, 3.0, 1.0, 0.1, key="sr_td_speed")
        control_buttons(prefix)

    update_anim_state(prefix, anim_speed)
    gamma = lorentz_factor(beta)
    observed_time = time_dilation(proper_time_interval, abs(beta))

    with visual_col:
        metric_row([
            ("v/c", f"{beta:.2f}"),
            ("γ", f"{gamma:.3f}"),
            ("Proper time", f"{proper_time_interval:.2f}"),
            ("Observed time", f"{observed_time:.2f}")
        ])
        st.pyplot(plot_light_clock(beta, st.session_state[f"{prefix}_sim_time"], proper_time_interval),
                  width="stretch")
        plot_caption("Left: the clock in its own frame. Right: the same clock as seen by an observer who sees it moving.")

    lower_left, lower_right = st.columns(2)
    with lower_left:
        st.pyplot(plot_gamma_curve(beta), width="stretch")
        plot_caption("The Lorentz factor grows quickly as speed approaches the speed of light.")
    with lower_right:
        st.pyplot(plot_time_comparison(proper_time_interval, beta), width="stretch")
        plot_caption("The moving clock accumulates less proper time than the observer's elapsed time.")

    explanation_box(
        "Use this section first. The main idea is simple: different inertial observers do not agree on elapsed time when relative motion is involved."
    )

    with st.expander("Equations and interpretation"):
        st.latex(r"\gamma = \frac{1}{\sqrt{1-\beta^2}}")
        st.latex(r"t = \gamma \tau")
        st.markdown("- Proper time is measured in the clock's own rest frame.")
        st.markdown("- Observed time is measured in a frame where that clock is moving.")
        st.markdown("- This is a frame effect, not a broken clock.")

    if st.session_state[f"{prefix}_playing"]:
        time.sleep(0.03)
        st.rerun()


def length_contraction_tab():
    prefix = "sr_lc"
    init_anim_state(prefix)
    pause_all_other_animations(prefix)

    section_header(
        "Length Contraction",
        "Now compare the same object measured in its own rest frame and in a frame where it is moving."
    )

    control_col, visual_col = control_visual_layout()

    with control_col:
        beta = st.slider("Velocity (v/c)", -0.99, 0.99, 0.70, 0.01, key="sr_lc_beta")
        proper_length = st.slider("Proper length", 1.0, 10.0, 4.0, 0.1, key="sr_lc_L0")
        anim_speed = st.slider("Animation speed", 0.2, 3.0, 1.0, 0.1, key="sr_lc_speed")
        control_buttons(prefix)

    update_anim_state(prefix, anim_speed)

    gamma = lorentz_factor(beta)
    contracted = length_contraction(proper_length, abs(beta))
    ratio = contracted / proper_length

    with visual_col:
        metric_row([
            ("v/c", f"{beta:.2f}"),
            ("γ", f"{gamma:.3f}"),
            ("Proper length", f"{proper_length:.2f}"),
            ("Observed length", f"{contracted:.2f}")
        ])
        st.pyplot(plot_length_frames(beta, proper_length, st.session_state[f"{prefix}_sim_time"]),
                  width="stretch")
        plot_caption("Left: proper length in the object's own frame. Right: contracted length in a frame where the object moves.")

    lower_left, lower_right = st.columns(2)
    with lower_left:
        st.pyplot(plot_length_ratio_curve(beta), width="stretch")
        plot_caption("The observed length ratio decreases as speed increases.")
    with lower_right:
        st.pyplot(plot_length_comparison(proper_length, beta), width="stretch")
        plot_caption("Only the direction parallel to motion contracts.")

    explanation_box(
        f"Current contraction ratio: L/L₀ = {ratio:.3f}. This is a frame-dependent measurement, not physical squeezing in the object's own frame."
    )

    with st.expander("Equations and interpretation"):
        st.latex(r"L = \frac{L_0}{\gamma}")
        st.markdown("- Proper length is measured in the object's own rest frame.")
        st.markdown("- The observed length is shorter only along the direction of motion.")
        st.markdown("- This depends on the observer's frame.")

    if st.session_state[f"{prefix}_playing"]:
        time.sleep(0.03)
        st.rerun()


def simultaneity_tab():
    prefix = "sr_sim"
    init_anim_state(prefix)
    pause_all_other_animations(prefix)

    section_header(
        "Relativity of Simultaneity",
        "Watch the same two bolt strikes from two observer frames. Start with observer view before moving to the worldline picture."
    )

    teach_mode = st.radio(
        "Learning mode",
        ["Observer view", "Worldline view"],
        horizontal=True,
        key="sr_sim_mode"
    )

    learning_guide([
        "1. Press <b>Play</b>.",
        "2. Watch the platform observer first.",
        "3. Compare with the observer inside the train.",
        "4. Change the train speed and see how the time difference grows."
    ])

    control_col, visual_col = control_visual_layout()

    with control_col:
        beta = st.slider("Train speed (v/c)", -0.95, 0.95, 0.60, 0.01, key="sr_sim_beta")
        train_length = st.slider("Train rest length", 4.0, 12.0, 8.0, 0.2, key="sr_sim_length")
        anim_speed = st.slider("Animation speed", 0.2, 3.0, 1.0, 0.1, key="sr_sim_speed")

        if teach_mode == "Observer view":
            view_mode = st.radio(
                "Display mode",
                ["Side by side", "Platform only", "Train only"],
                key="sr_sim_view_mode"
            )
        else:
            view_mode = "Worldline"

        control_buttons(prefix)

        st.markdown(
            "<div class='sr-small-note'>Rear bolt is shown in blue. Front bolt is shown in red.</div>",
            unsafe_allow_html=True
        )

    update_anim_state(prefix, anim_speed)

    t_platform = st.session_state[f"{prefix}_sim_time"]
    gamma = lorentz_factor(beta)
    t_train = t_platform / gamma

    rear_event_tf, front_event_tf = simultaneity_train_events(train_length, beta)
    rear_tprime = rear_event_tf[1]
    front_tprime = front_event_tf[1]
    delta_tprime = front_tprime - rear_tprime

    with visual_col:
        metric_row([
            ("v/c", f"{beta:.2f}"),
            ("γ", f"{gamma:.3f}"),
            ("Rear bolt t'", f"{rear_tprime:.3f}"),
            ("Front bolt t'", f"{front_tprime:.3f}")
        ])

        if teach_mode == "Observer view":
            if view_mode == "Side by side":
                left, right = st.columns(2)
                with left:
                    st.pyplot(
                        plot_platform_observer_scene(train_length, beta, t_platform),
                        width="stretch"
                    )
                    plot_caption("Platform observer: the blue rear bolt and red front bolt happen at the same platform time.")
                with right:
                    st.pyplot(
                        plot_train_observer_scene(train_length, beta, t_train),
                        width="stretch"
                    )
                    plot_caption("Train observer: the same blue and red bolts occur at different train times.")
            elif view_mode == "Platform only":
                st.pyplot(
                    plot_platform_observer_scene(train_length, beta, t_platform),
                    width="stretch"
                )
                plot_caption("Platform observer: the two bolt strikes are simultaneous in this frame.")
            else:
                st.pyplot(
                    plot_train_observer_scene(train_length, beta, t_train),
                    width="stretch"
                )
                plot_caption("Train observer: the rear and front bolt strikes are not simultaneous here.")
        else:
            st.pyplot(
                plot_simultaneity_worldlines(train_length, beta, t_platform),
                width="stretch"
            )
            plot_caption("Worldline view: the same physics shown in spacetime after the observer picture is clear.")

    lower_left, lower_right = st.columns(2)

    with lower_left:
        st.pyplot(plot_simultaneity_arrival_bars(train_length, beta), width="stretch")
        plot_caption("Same physical events, different assigned times.")

    with lower_right:
        betas = np.linspace(-0.95, 0.95, 400)
        offsets = []
        for b in betas:
            re_tf, fr_tf = simultaneity_train_events(train_length, b)
            offsets.append(fr_tf[1] - re_tf[1])

        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        ax.plot(betas, offsets, lw=2.3)
        ax.scatter([beta], [delta_tprime], s=70, color=FRONT_COLOR)
        ax.axhline(0, lw=1, color=PLATFORM_COLOR)
        ax.axvline(0, lw=1, color=PLATFORM_COLOR)
        setup_axes(ax, "How the simultaneity offset changes with speed", r"$v/c$", r"$\Delta t'$")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plot_caption("At zero relative speed, both observers agree. Away from zero, simultaneity becomes frame dependent.")

    explanation_box(
        f"The platform frame says the bolts are simultaneous. The train frame assigns a time difference of Δt' = {delta_tprime:.3f}. That is the core of relativity of simultaneity."
    )

    with st.expander("How to read this section"):
        st.markdown("1. Press **Play**.")
        st.markdown("2. Stay in **Observer view** first.")
        st.markdown("3. Compare the blue rear bolt and red front bolt in both frames.")
        st.markdown("4. Increase train speed and see the train-frame time difference change.")
        st.markdown("5. Switch to **Worldline view** only after the observer picture feels clear.")

    with st.expander("Equations and interpretation"):
        st.latex(r"x' = \gamma (x - \beta t)")
        st.latex(r"t' = \gamma (t - \beta x)")
        st.markdown("- In the platform frame the two bolt strikes happen at the same time.")
        st.markdown("- Because the strikes happen at different positions, the transformed time $t'$ is different in the train frame.")
        st.markdown("- That is why simultaneity depends on the observer's motion.")

    if st.session_state[f"{prefix}_playing"]:
        time.sleep(0.03)
        st.rerun()


def spacetime_tab():
    pause_all_other_animations(active_prefix="none")

    section_header(
        "Spacetime Diagram",
        "This section works best in two stages: first understand what a single event means, then move to the full Lorentz geometry."
    )

    teach_mode = st.radio(
        "Learning mode",
        ["Beginner view", "Advanced view"],
        horizontal=True,
        key="sr_st_mode"
    )

    learning_guide([
        "1. Start with <b>Beginner view</b>.",
        "2. Move the event position and time sliders.",
        "3. Then switch to <b>Advanced view</b> to see tilted axes and the invariant interval."
    ])

    control_col, visual_col = control_visual_layout()

    with control_col:
        beta = st.slider("Frame velocity (v/c)", -0.95, 0.95, 0.50, 0.01, key="sr_st_beta")
        event_x = st.slider("Event position x", -5.0, 5.0, 2.0, 0.1, key="sr_st_x")
        event_t = st.slider("Event time t", -5.0, 5.0, 3.0, 0.1, key="sr_st_t")

        show_light_cone = st.checkbox("Show light cone", True, key="sr_st_lightcone")
        show_moving_axes = st.checkbox("Show moving frame axes", True, key="sr_st_axes")
        show_worldlines = st.checkbox("Show worldlines", True, key="sr_st_worldlines")
        show_projection = st.checkbox("Show event projections", True, key="sr_st_proj")

    xp, tp = lorentz_transform(event_x, event_t, beta)
    s2 = spacetime_interval(event_x, event_t)
    interval_type = classify_interval(s2)
    gamma = lorentz_factor(beta)

    with visual_col:
        metric_row([
            ("v/c", f"{beta:.2f}"),
            ("γ", f"{gamma:.3f}"),
            ("x'", f"{xp:.3f}"),
            ("t'", f"{tp:.3f}")
        ])

        if teach_mode == "Beginner view":
            st.pyplot(plot_event_picture(event_x, event_t), width="stretch")
            plot_caption("An event is one point in spacetime: it has both a position and a time.")
        else:
            st.pyplot(
                plot_spacetime_diagram(
                    beta=beta,
                    event_x=event_x,
                    event_t=event_t,
                    show_light_cone=show_light_cone,
                    show_moving_axes=show_moving_axes,
                    show_worldlines=show_worldlines,
                    show_projection=show_projection,
                ),
                width="stretch"
            )
            plot_caption("The moving frame uses tilted axes. Different observers disagree on x and t, but they agree on the spacetime interval.")

    lower_left, lower_right = st.columns(2)
    with lower_left:
        st.pyplot(plot_frame_coordinate_compare(beta, event_x, event_t), width="stretch")
        plot_caption("The same event gets different coordinates in different inertial frames.")
    with lower_right:
        st.pyplot(plot_interval_regions(), width="stretch")
        plot_caption("Light cones divide spacetime into timelike, spacelike, and lightlike regions.")

    if teach_mode == "Beginner view":
        explanation_box(
            "Start with this: an event is just something happening somewhere at some time. The spacetime diagram places that event on one graph."
        )
    else:
        explanation_box(
            f"The spacetime interval is s² = {s2:.3f}, classified as {interval_type}. The interval stays invariant under Lorentz transformations."
        )

    with st.expander("Equations and interpretation"):
        st.latex(r"x' = \gamma (x - \beta t)")
        st.latex(r"t' = \gamma (t - \beta x)")
        st.latex(r"s^2 = t^2 - x^2")
        st.markdown("- A spacetime diagram treats time and position on one plot.")
        st.markdown("- Different inertial frames assign different coordinates to the same event.")
        st.markdown("- The interval $s^2$ stays the same.")


def velocity_addition_tab():
    pause_all_other_animations(active_prefix="none")

    section_header(
        "Velocity Addition",
        "Relativity replaces ordinary velocity addition when speeds become large."
    )

    control_col, visual_col = control_visual_layout()

    with control_col:
        u = st.slider("Object velocity u/c", -0.95, 0.95, 0.60, 0.01, key="sr_va_u")
        v = st.slider("Frame velocity v/c", -0.95, 0.95, 0.50, 0.01, key="sr_va_v")

    result = velocity_addition(u, v)

    with visual_col:
        metric_row([
            ("u/c", f"{u:.2f}"),
            ("v/c", f"{v:.2f}"),
            ("u ⊕ v", f"{result:.3f}")
        ])
        st.pyplot(plot_velocity_addition(u, v), width="stretch")
        plot_caption("Even when velocities add, the result stays below the speed of light.")

    explanation_box(
        "This is one of the cleanest examples showing that the speed of light is a limiting speed."
    )

    with st.expander("Equation and interpretation"):
        st.latex(r"u' = \frac{u + v}{1 + uv}")
        st.markdown("- This is written in units where $c = 1$.")
        st.markdown("- It replaces the classical rule $u+v$.")
        st.markdown("- The combined speed never exceeds light speed.")


def twin_paradox_tab():
    pause_all_other_animations(active_prefix="none")

    section_header(
        "Twin-Paradox Mini Demo",
        "This mini-demo focuses only on proper time versus frame time."
    )

    control_col, visual_col = control_visual_layout()

    with control_col:
        beta = st.slider("Traveler velocity (v/c)", 0.0, 0.99, 0.80, 0.01, key="sr_tw_beta")
        proper_time = st.slider("Traveler proper time", 1.0, 20.0, 5.0, 0.5, key="sr_tw_tau")

    earth_time, traveler_time = twin_ages(proper_time, beta)

    with visual_col:
        metric_row([
            ("v/c", f"{beta:.2f}"),
            ("γ", f"{lorentz_factor(beta):.3f}"),
            ("Traveler proper time", f"{traveler_time:.2f}"),
            ("Earth elapsed time", f"{earth_time:.2f}")
        ])
        st.pyplot(plot_twin_paradox(proper_time, beta), width="stretch")
        plot_caption("The traveler's proper time can be smaller than the elapsed time measured in the Earth frame.")

    explanation_box(
        "This is deliberately simplified. It captures the time-comparison idea without trying to model the full turnaround story."
    )

    with st.expander("Equation and interpretation"):
        st.latex(r"t = \gamma \tau")
        st.markdown("- Proper time is the time recorded along the traveler's own path.")
        st.markdown("- Earth frame time can be larger for high speeds.")
        st.markdown("- A full twin paradox explanation needs acceleration and frame switching.")


# ============================================================
# MAIN
# ============================================================

def run():
    apply_page_styling()

    st.title("Special Relativity Explorer")

    st.markdown(
        """
This module explores how different observers measure:
- **time**
- **length**
- **simultaneity**
- **events in spacetime**

Use the simpler sections first, then move to the more advanced geometry.
All plots use **natural units with $c = 1$**.
"""
    )

    intro_cards()

    if "sr_active_section" not in st.session_state:
        st.session_state["sr_active_section"] = SECTION_OPTIONS[0]

    selected_section = st.segmented_control(
        "Section",
        SECTION_OPTIONS,
        key="sr_active_section",
    )

    st.markdown("---")

    if selected_section == "Time Dilation":
        time_dilation_tab()
    elif selected_section == "Length Contraction":
        length_contraction_tab()
    elif selected_section == "Simultaneity":
        simultaneity_tab()
    elif selected_section == "Spacetime Diagram":
        spacetime_tab()
    elif selected_section == "Velocity Addition":
        velocity_addition_tab()
    elif selected_section == "Twin Paradox":
        twin_paradox_tab()