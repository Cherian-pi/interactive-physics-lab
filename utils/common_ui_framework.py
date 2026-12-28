import streamlit as st


# ============================================================
# Common UI framework for Interactive Physics Lab
# ============================================================
# Rules:
# 1. app.py owns the sidebar navigation.
# 2. Modules must not write to st.sidebar.
# 3. Each module uses the same body layout:
#       - title + short intro
#       - controls on left
#       - one dominant live simulation on right
#       - optional expanders below
# ============================================================


def module_header(title: str, intro: str):
    st.title(title)
    st.markdown(intro)



def simulation_layout(control_ratio: float = 0.9, display_ratio: float = 1.55):
    return st.columns([control_ratio, display_ratio])



def section_heading(text: str):
    st.subheader(text)



def metric_row(items, columns_per_row: int = 2):
    """
    items = [(label, value, help_text_or_None), ...]
    Render metrics in wider cards so labels and values do not get truncated.
    """
    if columns_per_row <= 0:
        columns_per_row = 2

    for start in range(0, len(items), columns_per_row):
        chunk = items[start:start + columns_per_row]
        cols = st.columns(len(chunk))
        for col, item in zip(cols, chunk):
            label, value, help_text = item
            with col:
                st.metric(label=label, value=value, help=help_text)



def analysis_expander(title: str, expanded: bool = False):
    return st.expander(title, expanded=expanded)



def help_expander(markdown_text: str, title: str = "How to read this module", expanded: bool = False):
    with st.expander(title, expanded=expanded):
        st.markdown(markdown_text)



def equation_expander(latex_blocks, notes: str = "", title: str = "Model equations", expanded: bool = False):
    with st.expander(title, expanded=expanded):
        for block in latex_blocks:
            st.latex(block)
        if notes:
            st.markdown(notes)
