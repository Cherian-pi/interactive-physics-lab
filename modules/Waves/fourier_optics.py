import numpy as np
import streamlit as st
import plotly.graph_objects as go


# ============================================================
# Fourier Optics / Diffraction Lab
# ============================================================

XMIN = -8.0
XMAX = 8.0
NX = 1400


# -----------------------------
# Helpers
# -----------------------------
def _safe_sinc(u):
    # numpy sinc uses sin(pi x)/(pi x), so scale accordingly
    return np.sinc(u / np.pi)


def _normalize(y):
    y = np.asarray(y, dtype=float)
    ymax = np.max(y)
    if ymax <= 0:
        return y
    return y / ymax


def _styled_section_title(title, subtitle=""):
    st.markdown(f"## {title}")
    if subtitle:
        st.caption(subtitle)


def _metric_row(metrics):
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)


def _make_line_plot(x, y, title, xlab, ylab, barrier_y=None):
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name=ylab,
        )
    )

    if barrier_y is not None:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=barrier_y,
                mode="lines",
                name="Envelope / Reference",
                line=dict(dash="dash"),
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title=xlab,
        yaxis_title=ylab,
        template="plotly_white",
        height=430,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _make_2d_heatmap(z, title, x_title="x", y_title="y"):
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            colorbar=dict(title="Intensity"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        template="plotly_white",
        height=470,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def _x_grid():
    return np.linspace(XMIN, XMAX, NX)


# -----------------------------
# Physics models
# -----------------------------
def single_slit_intensity(x, slit_width, wavelength, screen_distance):
    beta = np.pi * slit_width * x / (wavelength * screen_distance)
    intensity = _safe_sinc(beta) ** 2
    return _normalize(intensity), beta


def double_slit_intensity(x, slit_width, slit_separation, wavelength, screen_distance):
    beta = np.pi * slit_width * x / (wavelength * screen_distance)
    alpha = np.pi * slit_separation * x / (wavelength * screen_distance)
    envelope = _safe_sinc(beta) ** 2
    fringes = np.cos(alpha) ** 2
    intensity = envelope * fringes
    return _normalize(intensity), _normalize(envelope), alpha, beta


def grating_intensity(x, slit_width, slit_separation, n_slits, wavelength, screen_distance):
    beta = np.pi * slit_width * x / (wavelength * screen_distance)
    alpha = np.pi * slit_separation * x / (wavelength * screen_distance)

    envelope = _safe_sinc(beta) ** 2

    denom = np.sin(alpha)
    numer = np.sin(n_slits * alpha)

    ratio = np.ones_like(alpha)
    mask = np.abs(denom) > 1e-10
    ratio[mask] = (numer[mask] / denom[mask]) ** 2
    ratio[~mask] = n_slits ** 2

    intensity = envelope * ratio
    return _normalize(intensity), _normalize(envelope)


def airy_disk_pattern(grid_size, radius_pixels):
    n = grid_size
    y, x = np.indices((n, n))
    cx = cy = n // 2

    aperture = ((x - cx) ** 2 + (y - cy) ** 2 <= radius_pixels ** 2).astype(float)

    fft_field = np.fft.fftshift(np.fft.fft2(aperture))
    intensity = np.abs(fft_field) ** 2
    intensity = np.log1p(intensity)
    intensity = _normalize(intensity)

    return aperture, intensity


def build_aperture(aperture_type, grid_size, **kwargs):
    n = grid_size
    aperture = np.zeros((n, n), dtype=float)

    y, x = np.indices((n, n))
    cx = cy = n // 2

    if aperture_type == "Single slit":
        width = kwargs.get("width", 18)
        aperture[:, max(cx - width // 2, 0):min(cx + width // 2, n)] = 1.0

    elif aperture_type == "Double slit":
        width = kwargs.get("width", 12)
        separation = kwargs.get("separation", 60)

        left_c = cx - separation // 2
        right_c = cx + separation // 2

        aperture[:, max(left_c - width // 2, 0):min(left_c + width // 2, n)] = 1.0
        aperture[:, max(right_c - width // 2, 0):min(right_c + width // 2, n)] = 1.0

    elif aperture_type == "Grating":
        width = kwargs.get("width", 8)
        separation = kwargs.get("separation", 30)
        n_slits = kwargs.get("n_slits", 5)

        centres = np.arange(-(n_slits - 1) / 2, (n_slits - 1) / 2 + 1) * separation + cx
        for c in centres.astype(int):
            aperture[:, max(c - width // 2, 0):min(c + width // 2, n)] = 1.0

    elif aperture_type == "Circular":
        radius = kwargs.get("radius", 35)
        aperture[((x - cx) ** 2 + (y - cy) ** 2) <= radius ** 2] = 1.0

    elif aperture_type == "Cross":
        width = kwargs.get("width", 14)
        aperture[:, max(cx - width // 2, 0):min(cx + width // 2, n)] = 1.0
        aperture[max(cy - width // 2, 0):min(cy + width // 2, n), :] = 1.0

    return aperture


def aperture_fft_intensity(aperture):
    fft_field = np.fft.fftshift(np.fft.fft2(aperture))
    intensity = np.abs(fft_field) ** 2
    intensity = np.log1p(intensity)
    return _normalize(intensity)


# -----------------------------
# Section renderers
# -----------------------------
def render_single_slit():
    _styled_section_title(
        "Single Slit Diffraction",
        "Fraunhofer diffraction from a finite slit. The far-field pattern follows a sinc² envelope.",
    )

    c1, c2, c3 = st.columns([1.1, 1.1, 1.1])
    with c1:
        slit_width = st.slider("Slit width a", 0.10, 2.50, 0.60, 0.01, key="fo_ss_a")
    with c2:
        wavelength = st.slider("Wavelength λ", 0.20, 1.50, 0.55, 0.01, key="fo_ss_lambda")
    with c3:
        screen_distance = st.slider("Screen distance L", 1.00, 10.00, 4.00, 0.10, key="fo_ss_L")

    x = _x_grid()
    intensity, beta = single_slit_intensity(x, slit_width, wavelength, screen_distance)

    first_min = wavelength * screen_distance / slit_width
    central_width = 2 * first_min

    _metric_row([
        ("First minimum", f"±{first_min:.3f}"),
        ("Central maximum width", f"{central_width:.3f}"),
        ("Peak intensity", "1.000"),
    ])

    st.plotly_chart(
        _make_line_plot(
            x, intensity,
            "Single Slit Intensity Pattern",
            "Screen position x (arb. units)",
            "Normalized intensity",
        ),
        width="stretch",
        key="fo_ss_plot",
    )

    with st.expander("Model", expanded=False):
        st.latex(r"I(x)\propto \mathrm{sinc}^2\!\left(\frac{\pi a x}{\lambda L}\right)")
        st.markdown(
            """
- Narrower slit → broader diffraction pattern  
- Larger wavelength → broader central maximum  
- Larger screen distance spreads the pattern spatially
            """
        )


def render_double_slit():
    _styled_section_title(
        "Double Slit Interference",
        "Interference fringes modulated by a single-slit diffraction envelope.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        slit_width = st.slider("Slit width a", 0.05, 1.00, 0.18, 0.01, key="fo_ds_a")
    with c2:
        separation = st.slider("Separation d", 0.20, 3.00, 1.00, 0.01, key="fo_ds_d")
    with c3:
        wavelength = st.slider("Wavelength λ", 0.20, 1.50, 0.55, 0.01, key="fo_ds_lambda")
    with c4:
        screen_distance = st.slider("Screen distance L", 1.00, 10.00, 4.00, 0.10, key="fo_ds_L")

    x = _x_grid()
    intensity, envelope, alpha, beta = double_slit_intensity(
        x, slit_width, separation, wavelength, screen_distance
    )

    fringe_spacing = wavelength * screen_distance / separation
    envelope_width = 2 * wavelength * screen_distance / slit_width

    _metric_row([
        ("Fringe spacing", f"{fringe_spacing:.3f}"),
        ("Envelope width", f"{envelope_width:.3f}"),
        ("d / a", f"{separation / slit_width:.2f}"),
    ])

    st.plotly_chart(
        _make_line_plot(
            x, intensity,
            "Double Slit Pattern",
            "Screen position x (arb. units)",
            "Normalized intensity",
            barrier_y=envelope,
        ),
        width='stretch',
        key="fo_ds_plot",
    )

    with st.expander("Model", expanded=False):
        st.latex(
            r"I(x)\propto \cos^2\!\left(\frac{\pi d x}{\lambda L}\right)\,"
            r"\mathrm{sinc}^2\!\left(\frac{\pi a x}{\lambda L}\right)"
        )
        st.markdown(
            """
- Increasing slit separation reduces fringe spacing  
- Increasing slit width narrows the diffraction envelope  
- The envelope determines which fringes remain visible
            """
        )


def render_grating():
    _styled_section_title(
        "Diffraction Grating",
        "Many slits produce sharper principal maxima and stronger angular selectivity.",
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        slit_width = st.slider("Slit width a", 0.03, 0.60, 0.08, 0.01, key="fo_gr_a")
    with c2:
        separation = st.slider("Separation d", 0.10, 2.50, 0.45, 0.01, key="fo_gr_d")
    with c3:
        n_slits = st.slider("Number of slits N", 2, 20, 6, 1, key="fo_gr_n")
    with c4:
        wavelength = st.slider("Wavelength λ", 0.20, 1.50, 0.55, 0.01, key="fo_gr_lambda")
    with c5:
        screen_distance = st.slider("Screen distance L", 1.00, 10.00, 4.00, 0.10, key="fo_gr_L")

    x = _x_grid()
    intensity, envelope = grating_intensity(
        x, slit_width, separation, n_slits, wavelength, screen_distance
    )

    principal_spacing = wavelength * screen_distance / separation
    resolving_hint = n_slits / separation

    _metric_row([
        ("Principal spacing", f"{principal_spacing:.3f}"),
        ("Slits", f"{n_slits:d}"),
        ("Sharpness indicator", f"{resolving_hint:.2f}"),
    ])

    st.plotly_chart(
        _make_line_plot(
            x, intensity,
            "Grating Intensity Pattern",
            "Screen position x (arb. units)",
            "Normalized intensity",
            barrier_y=envelope,
        ),
        width="stretch",
        key="fo_gr_plot",
    )

    with st.expander("Model", expanded=False):
        st.latex(
            r"I(x)\propto \mathrm{sinc}^2\!\left(\frac{\pi a x}{\lambda L}\right)"
            r"\left(\frac{\sin(N\alpha)}{\sin\alpha}\right)^2,"
            r"\quad \alpha=\frac{\pi d x}{\lambda L}"
        )
        st.markdown(
            """
More slits make the principal maxima much sharper. This is why gratings are useful in spectroscopy.
            """
        )


def render_circular():
    _styled_section_title(
        "Circular Aperture and Airy Pattern",
        "A circular aperture produces a 2D diffraction pattern with a bright Airy disk and rings.",
    )

    c1, c2 = st.columns(2)
    with c1:
        grid_size = st.slider("Grid size", 128, 512, 256, 32, key="fo_circ_grid")
    with c2:
        radius = st.slider("Aperture radius (pixels)", 10, max(20, grid_size // 4), 28, 1, key="fo_circ_r")

    aperture, intensity = airy_disk_pattern(grid_size, radius)

    airy_scale_hint = 1.22 / max(radius, 1)

    _metric_row([
        ("Radius", f"{radius:d} px"),
        ("Grid", f"{grid_size:d} × {grid_size:d}"),
        ("Resolution hint", f"{airy_scale_hint:.4f}"),
    ])

    lcol, rcol = st.columns(2)
    with lcol:
        st.plotly_chart(
            _make_2d_heatmap(aperture, "Circular Aperture", "Column", "Row"),
            width="stretch",
            key="fo_circ_ap",
        )
    with rcol:
        st.plotly_chart(
            _make_2d_heatmap(intensity, "Far-field Intensity (Airy-like Pattern)", "kx", "ky"),
            width="stretch",
            key="fo_circ_fft",
        )

    with st.expander("Interpretation", expanded=False):
        st.markdown(
            """
A larger circular aperture produces a narrower central diffraction spot, which means better angular resolution.
            """
        )


def render_fft_explorer():
    _styled_section_title(
        "Aperture → Fourier Transform Explorer",
        "This is the core Fourier optics idea: the far-field diffraction pattern is the Fourier transform of the aperture.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        aperture_type = st.selectbox(
            "Aperture type",
            ["Single slit", "Double slit", "Grating", "Circular", "Cross"],
            key="fo_fft_type",
        )
    with c2:
        grid_size = st.slider("Grid size", 128, 512, 256, 32, key="fo_fft_grid")
    with c3:
        width = st.slider("Feature width", 4, 80, 14, 1, key="fo_fft_width")
    with c4:
        spacing = st.slider("Spacing / separation", 10, 120, 40, 1, key="fo_fft_spacing")

    extra_kwargs = {"width": width, "separation": spacing}

    if aperture_type == "Grating":
        n_slits = st.slider("Number of slits", 2, 10, 5, 1, key="fo_fft_n")
        extra_kwargs["n_slits"] = n_slits
    elif aperture_type == "Circular":
        radius = st.slider("Radius", 8, 80, 28, 1, key="fo_fft_radius")
        extra_kwargs = {"radius": radius}
    elif aperture_type == "Cross":
        extra_kwargs = {"width": width}

    aperture = build_aperture(aperture_type, grid_size, **extra_kwargs)
    intensity = aperture_fft_intensity(aperture)

    lcol, rcol = st.columns(2)
    with lcol:
        st.plotly_chart(
            _make_2d_heatmap(aperture, f"{aperture_type} Aperture", "Column", "Row"),
            width="stretch",
            key="fo_fft_ap",
        )
    with rcol:
        st.plotly_chart(
            _make_2d_heatmap(intensity, "FFT Intensity Pattern", "kx", "ky"),
            width="stretch",
            key="fo_fft_pat",
        )

    st.info(
        "Key idea: narrow structures in the aperture produce broad structures in Fourier space, "
        "while wider apertures give tighter central diffraction features."
    )


# -----------------------------
# Main entry point
# -----------------------------
def run():
    st.title("Fourier Optics Lab")
    st.markdown(
        """
Explore how aperture geometry controls diffraction and interference patterns.
This module links physical optics to the Fourier transform picture used across imaging,
spectroscopy, signal processing, and quantum wave analysis.
        """
    )

    section = st.radio(
        "Choose a section",
        [
            "Single Slit Diffraction",
            "Double Slit Interference",
            "Diffraction Grating",
            "Circular Aperture",
            "Aperture → Fourier Transform Explorer",
        ],
        horizontal=True,
        key="fo_section",
    )

    st.divider()

    if section == "Single Slit Diffraction":
        render_single_slit()
    elif section == "Double Slit Interference":
        render_double_slit()
    elif section == "Diffraction Grating":
        render_grating()
    elif section == "Circular Aperture":
        render_circular()
    elif section == "Aperture → Fourier Transform Explorer":
        render_fft_explorer()

    st.divider()
    with st.expander("Physics summary", expanded=False):
        st.markdown(
            """
### Core idea
In the Fraunhofer regime, the diffraction pattern is determined by the Fourier transform of the aperture.

### Why this matters
- **Single slit:** finite aperture width gives a $\\mathrm{sinc}^2$ envelope, $(\\sin\\beta/\\beta)^2$ with $\\beta=\\pi a\\sin\\theta/\\lambda$  
- **Double slit:** interference fringes sit inside the diffraction envelope  
- **Grating:** many slits sharpen the main maxima  
- **Circular aperture:** produces an Airy-like diffraction pattern  
- **FFT explorer:** shows the aperture ↔ diffraction connection directly
            """
        )
