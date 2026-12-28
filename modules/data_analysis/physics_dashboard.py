import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.fft import rfft, rfftfreq


# =========================================================
# PAGE SETUP
# =========================================================
st.set_page_config(page_title="Physics Data Analysis Dashboard", layout="wide")


# =========================================================
# STYLING
# =========================================================
def apply_dashboard_style():
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }
        .metric-card {
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 14px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.5rem;
        }
        .section-card {
            background: rgba(255,255,255,0.02);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 16px;
            padding: 1rem 1rem 0.6rem 1rem;
            margin-bottom: 1rem;
        }
        .small-muted {
            color: #A9B3C1;
            font-size: 0.92rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# MODELS
# =========================================================
def linear_model(x, m, c):
    return m * x + c


def exp_decay_model(t, A, tau, C):
    return A * np.exp(-t / tau) + C


def damped_model(t, A, gamma, omega, phi, C):
    return A * np.exp(-gamma * t) * np.cos(omega * t + phi) + C


# =========================================================
# HELPERS
# =========================================================
def init_state():
    defaults = {
        "phys_dashboard_play": False,
        "phys_dashboard_index": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value



def safe_numeric_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="ignore")
    return out



def get_numeric_columns(df: pd.DataFrame):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]



def r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return np.nan
    return 1 - ss_res / ss_tot



def load_demo_dataset(kind: str) -> pd.DataFrame:
    rng = np.random.default_rng(7)

    if kind == "Damped Oscillation":
        t = np.linspace(0, 20, 900)
        y = 2.8 * np.exp(-0.10 * t) * np.cos(2.9 * t + 0.35) + 0.12 * rng.normal(size=t.size)
        return pd.DataFrame({"time": t, "signal": y})

    if kind == "Radioactive Decay":
        t = np.linspace(0, 10, 320)
        counts = 1000 * np.exp(-t / 2.6) + 28 + rng.normal(0, 18, size=t.size)
        return pd.DataFrame({"time": t, "counts": counts})

    if kind == "Projectile Motion":
        t = np.linspace(0, 5, 350)
        vx = 12.0
        vy0 = 21.0
        g = 9.81
        x = vx * t
        y = vy0 * t - 0.5 * g * t**2
        mask = y >= 0
        return pd.DataFrame({"time": t[mask], "x": x[mask], "y": y[mask]})

    if kind == "Wave Interference":
        x = np.linspace(-10, 10, 900)
        amp = np.cos(2.3 * x) + 0.7 * np.cos(5.2 * x + 0.5) + 0.10 * rng.normal(size=x.size)
        return pd.DataFrame({"position": x, "amplitude": amp})

    return pd.DataFrame()



def draw_header():
    st.title("Interactive Physics Data Dashboard")
    st.markdown(
        "<div class='small-muted'>Analyse experimental or simulated physics data with a module-style layout: signal exploration, distributions, spectral analysis, and model fitting.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(" ")



def draw_overview_metrics(df: pd.DataFrame, numeric_cols: list[str]):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", len(df))
    c2.metric("Columns", len(df.columns))
    c3.metric("Numeric columns", len(numeric_cols))
    c4.metric("Missing values", int(df.isna().sum().sum()))



def draw_dataset_controls():
    with st.sidebar:
        st.header("Dataset Controls")
        source_mode = st.radio("Source", ["Demo dataset", "Upload CSV"], key="phys_data_source")

        if source_mode == "Demo dataset":
            demo_choice = st.selectbox(
                "Choose dataset",
                [
                    "Damped Oscillation",
                    "Radioactive Decay",
                    "Projectile Motion",
                    "Wave Interference",
                ],
                key="phys_demo_dataset",
            )
            df = load_demo_dataset(demo_choice)
        else:
            uploaded = st.file_uploader("Upload CSV", type=["csv"], key="phys_csv_upload")
            if uploaded is None:
                st.info("Upload a CSV file to begin analysis.")
                return None
            df = pd.read_csv(uploaded)

        st.markdown("---")
        st.caption("Use clean numeric columns with consistent units for best results.")

    return df



def signal_explorer_section(df: pd.DataFrame, numeric_cols: list[str]):
    st.markdown("### Signal Explorer")
    st.markdown("Inspect trends, smooth noise, and scrub through the dataset.")

    c1, c2, c3 = st.columns([1, 1, 1])
    x_col = c1.selectbox("X-axis", numeric_cols, index=0, key="sig_x")
    y_col = c2.selectbox("Y-axis", numeric_cols, index=min(1, len(numeric_cols) - 1), key="sig_y")
    window = c3.slider("Rolling average", 1, min(120, max(1, len(df))), 1, key="sig_roll")

    plot_df = df[[x_col, y_col]].dropna().sort_values(by=x_col).reset_index(drop=True)
    if len(plot_df) == 0:
        st.warning("No valid rows available for this selection.")
        return

    max_index = max(0, len(plot_df) - 1)

    p1, p2, p3 = st.columns([1, 1, 2])
    if p1.button("Play", key="phys_play_button", use_container_width=True):
        st.session_state.phys_dashboard_play = True
    if p2.button("Pause", key="phys_pause_button", use_container_width=True):
        st.session_state.phys_dashboard_play = False
    if p3.button("Reset", key="phys_reset_button", use_container_width=True):
        st.session_state.phys_dashboard_play = False
        st.session_state.phys_dashboard_index = 0

    if not st.session_state.phys_dashboard_play:
        st.session_state.phys_dashboard_index = st.slider(
            "Data scrubber",
            min_value=0,
            max_value=max_index,
            value=min(st.session_state.phys_dashboard_index, max_index),
            key="phys_manual_scrub",
        )
    else:
        st.session_state.phys_dashboard_index = min(st.session_state.phys_dashboard_index + 4, max_index)

    idx = st.session_state.phys_dashboard_index
    shown = plot_df.iloc[: idx + 1].copy()
    shown["smooth"] = shown[y_col].rolling(window, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(plot_df[x_col], plot_df[y_col], alpha=0.18, label="Full signal")
    ax.plot(shown[x_col], shown[y_col], linewidth=1.8, label="Visible signal")
    if window > 1:
        ax.plot(shown[x_col], shown["smooth"], linewidth=2.0, label="Rolling average")
    ax.scatter([shown[x_col].iloc[-1]], [shown[y_col].iloc[-1]], s=45)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f"{y_col} vs {x_col}")
    ax.grid(alpha=0.3)
    ax.legend()
    st.pyplot(fig, width="stretch")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mean", f"{plot_df[y_col].mean():.4g}")
    m2.metric("Std dev", f"{plot_df[y_col].std():.4g}")
    m3.metric("Min", f"{plot_df[y_col].min():.4g}")
    m4.metric("Max", f"{plot_df[y_col].max():.4g}")

    if st.session_state.phys_dashboard_play and st.session_state.phys_dashboard_index < max_index:
        st.rerun()



def distributions_section(df: pd.DataFrame, numeric_cols: list[str]):
    st.markdown("### Distribution and Correlation Analysis")
    st.markdown("Check spread, pairwise structure, and possible relationships between measured quantities.")

    c1, c2 = st.columns(2)
    hist_col = c1.selectbox("Histogram column", numeric_cols, index=min(1, len(numeric_cols) - 1), key="dist_hist")
    bins = c1.slider("Bins", 10, 100, 30, key="dist_bins")
    sx = c2.selectbox("Scatter X", numeric_cols, index=0, key="dist_sx")
    sy = c2.selectbox("Scatter Y", numeric_cols, index=min(1, len(numeric_cols) - 1), key="dist_sy")

    left, right = st.columns(2)

    fig1, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.hist(df[hist_col].dropna(), bins=bins)
    ax1.set_xlabel(hist_col)
    ax1.set_ylabel("Count")
    ax1.set_title(f"Distribution of {hist_col}")
    ax1.grid(alpha=0.3)
    left.pyplot(fig1, width="stretch")

    scatter_df = df[[sx, sy]].dropna()
    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    ax2.scatter(scatter_df[sx], scatter_df[sy], s=18, alpha=0.75)
    ax2.set_xlabel(sx)
    ax2.set_ylabel(sy)
    ax2.set_title(f"{sy} vs {sx}")
    ax2.grid(alpha=0.3)
    right.pyplot(fig2, width="stretch")

    if len(scatter_df) > 1:
        st.metric("Pearson correlation", f"{scatter_df[sx].corr(scatter_df[sy]):.4f}")

    if len(numeric_cols) >= 2:
        st.markdown("#### Correlation matrix")
        corr = df[numeric_cols].corr(numeric_only=True)
        st.dataframe(corr, width="stretch")



def fft_section(df: pd.DataFrame, numeric_cols: list[str]):
    st.markdown("### Fourier Spectrum")
    st.markdown("Reveal dominant frequencies and mixed-mode behaviour in oscillatory or wave-like datasets.")

    c1, c2 = st.columns(2)
    x_col = c1.selectbox("Independent variable", numeric_cols, index=0, key="fft_x_col")
    y_col = c2.selectbox("Signal variable", numeric_cols, index=min(1, len(numeric_cols) - 1), key="fft_y_col")

    fft_df = df[[x_col, y_col]].dropna().sort_values(by=x_col)
    if len(fft_df) < 4:
        st.warning("Not enough data points for spectral analysis.")
        return

    x = fft_df[x_col].to_numpy(dtype=float)
    y = fft_df[y_col].to_numpy(dtype=float)
    dx = np.mean(np.diff(x))

    if not np.isfinite(dx) or dx <= 0:
        st.error("The chosen independent variable does not have valid monotonic spacing for FFT.")
        return

    centered = y - np.mean(y)
    freq = rfftfreq(len(centered), d=dx)
    amp = np.abs(rfft(centered))

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(freq, amp)
    ax.set_xlabel(f"Frequency (1/{x_col})")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Spectrum of {y_col}")
    ax.grid(alpha=0.3)
    st.pyplot(fig, width="stretch")

    if len(amp) > 1:
        peak_idx = int(np.argmax(amp[1:]) + 1)
        st.metric("Dominant frequency", f"{freq[peak_idx]:.4g}")



def fitting_section(df: pd.DataFrame, numeric_cols: list[str]):
    st.markdown("### Physics Model Fitting")
    st.markdown("Fit simple analytical models and inspect whether the chosen physics matches the data behaviour.")

    c1, c2, c3 = st.columns(3)
    model_name = c1.selectbox(
        "Model",
        ["Linear", "Exponential Decay", "Damped Oscillation"],
        key="fit_model_choice",
    )
    x_col = c2.selectbox("Fit X", numeric_cols, index=0, key="fit_section_x")
    y_col = c3.selectbox("Fit Y", numeric_cols, index=min(1, len(numeric_cols) - 1), key="fit_section_y")

    fit_df = df[[x_col, y_col]].dropna().sort_values(by=x_col)
    if len(fit_df) < 5:
        st.warning("Not enough valid rows for fitting.")
        return

    x = fit_df[x_col].to_numpy(dtype=float)
    y = fit_df[y_col].to_numpy(dtype=float)

    try:
        if model_name == "Linear":
            popt, _ = curve_fit(linear_model, x, y, p0=[1.0, 0.0], maxfev=20000)
            y_fit = linear_model(x, *popt)
            params_text = f"slope = {popt[0]:.4g}, intercept = {popt[1]:.4g}"

        elif model_name == "Exponential Decay":
            A0 = max(y) - min(y)
            tau0 = max((x.max() - x.min()) / 3, 1e-6)
            C0 = min(y)
            popt, _ = curve_fit(exp_decay_model, x, y, p0=[A0, tau0, C0], maxfev=40000)
            y_fit = exp_decay_model(x, *popt)
            params_text = f"A = {popt[0]:.4g}, tau = {popt[1]:.4g}, C = {popt[2]:.4g}"

        else:
            A0 = 0.5 * (np.max(y) - np.min(y))
            gamma0 = 0.1
            freq_guess = 1.0 / max((x.max() - x.min()) / 5, 1e-6)
            omega0 = 2 * np.pi * freq_guess
            phi0 = 0.0
            C0 = np.mean(y)
            popt, _ = curve_fit(
                damped_model,
                x,
                y,
                p0=[A0, gamma0, omega0, phi0, C0],
                maxfev=80000,
            )
            y_fit = damped_model(x, *popt)
            params_text = (
                f"A = {popt[0]:.4g}, gamma = {popt[1]:.4g}, "
                f"omega = {popt[2]:.4g}, phi = {popt[3]:.4g}, C = {popt[4]:.4g}"
            )

        score = r_squared(y, y_fit)

        fig, ax = plt.subplots(figsize=(10, 4.8))
        ax.scatter(x, y, s=18, alpha=0.7, label="Data")
        ax.plot(x, y_fit, linewidth=2.0, label="Fit")
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f"{model_name} fit")
        ax.grid(alpha=0.3)
        ax.legend()
        st.pyplot(fig, width="stretch")

        k1, k2 = st.columns([2, 1])
        k1.markdown(f"**Fit parameters:** {params_text}")
        k2.metric("R²", f"{score:.4f}")

        residuals = y - y_fit
        fig_res, ax_res = plt.subplots(figsize=(10, 3.6))
        ax_res.scatter(x, residuals, s=16, alpha=0.75)
        ax_res.axhline(0.0, linewidth=1.2)
        ax_res.set_xlabel(x_col)
        ax_res.set_ylabel("Residual")
        ax_res.set_title("Residual check")
        ax_res.grid(alpha=0.3)
        st.pyplot(fig_res, width="stretch")

    except Exception as exc:
        st.error(f"Fit failed: {exc}")



def interpretation_section(df: pd.DataFrame, numeric_cols: list[str]):
    st.markdown("### Interpretation and Physics Notes")

    left, right = st.columns([1.2, 1])

    with left:
        st.markdown(
            """
**What to check in real analysis**

**Oscillation data**
- Does the amplitude decay smoothly or irregularly?
- Is there one dominant frequency or several?
- Do residuals suggest nonlinearity or multiple modes?

**Decay data**
- Is the decay approximately exponential?
- Does the fitted time constant remain stable if you trim noisy tails?
- Is background offset important?

**Projectile or kinematics data**
- Is the vertical motion curved as expected?
- Are there systematic deviations that suggest drag?
- Are your units and timestamps consistent?

**Wave or interference data**
- Is the FFT dominated by narrow peaks or broad structure?
- Are multiple wavelengths clearly present?
- Is noise masking weaker components?
            """
        )

    with right:
        st.markdown("**Recommended CSV structure**")
        st.code(
            """time,signal
0.00,1.24
0.01,1.19
0.02,1.11
0.03,1.03"""
        )
        st.markdown("**Good practice**")
        st.write("Use one independent variable column, one or more measured quantities, and keep units consistent in your exported lab files.")
        st.write(f"Current dataset has **{len(df)}** rows and **{len(numeric_cols)}** numeric columns.")


# =========================================================
# RUN APP
# =========================================================
def run():
    apply_dashboard_style()
    init_state()
    draw_header()

    df = draw_dataset_controls()
    if df is None:
        st.stop()

    df = safe_numeric_df(df)
    numeric_cols = get_numeric_columns(df)

    if len(numeric_cols) == 0:
        st.error("No numeric columns found. Upload a dataset with numeric values for analysis.")
        st.stop()

    draw_overview_metrics(df, numeric_cols)

    st.markdown("---")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Signal Explorer",
            "Distributions",
            "Fourier Analysis",
            "Model Fitting",
            "Interpretation",
        ]
    )

    with tab1:
        signal_explorer_section(df, numeric_cols)

    with tab2:
        distributions_section(df, numeric_cols)

    with tab3:
        fft_section(df, numeric_cols)

    with tab4:
        fitting_section(df, numeric_cols)

    with tab5:
        interpretation_section(df, numeric_cols)


if __name__ == "__main__":
    run()
