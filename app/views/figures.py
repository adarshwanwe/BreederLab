import io
import json
import re
import zipfile
from datetime import datetime

import streamlit as st

import state
import ui
from breederlab import __version__
from breederlab.core.exceptions import BreederLabError
from breederlab.services import analysis as svc
from breederlab.visualization import publication as pub

ui.page_header("Figures", "Publication-quality figures in alternative styles. Choose the ones you prefer and "
                          "download them at journal resolution, with the numbers behind each figure.")
res, data, spec_json = state.require_current_result()
if st.session_state.is_example:
    ui.simulated_banner()
ss = st.session_state
all_traits = list(res.traits)
if len(all_traits) < 2:
    st.info("Analyse at least two traits to draw correlation, PCA and clustering figures.")
    st.stop()

# ---------------------------------------------------------------- what to draw
roles = ss.roles
entity = roles.get("entity")
exclude = [c for c in (roles.get("block"), roles.get("replication")) if c] + list(all_traits)
group_cols = svc.group_columns(data, entity, exclude)

c1, c2, c3 = st.columns([2.2, 1, 1.2])
traits = c1.multiselect("Traits", all_traits, default=[t for t in (state.choice("mv_traits") or all_traits)
                                                         if t in all_traits] or all_traits, key="fig_traits")
ward_k = c2.number_input("Ward clusters", 2, 10, int(state.choice("ward_k", 4)), key="fig_ward_k")
groups = c3.multiselect("Grouping columns", group_cols, default=group_cols[:2], key="fig_groups",
                        help="Columns with one value per genotype, e.g. origin, material type, parent or treatment dose. "
                             "Used to colour, shape and annotate genotypes.")
if len(traits) < 2:
    st.stop()
ward_dist = state.choice("ward_dist", "standardised Euclidean")
scale = bool(state.choice("mv_scale", True))

try:
    cov, corr = state.cached_association(ss.result_key, tuple(traits), data, ss.design, spec_json, res)
    mv = state.cached_multivariate(ss.result_key, tuple(traits), scale, int(ward_k), ward_dist, cov, res)
except (BreederLabError, ValueError) as exc:
    st.error(str(exc))
    st.stop()
fd = svc.figure_data(res, data, entity, cov, corr, mv, groups=groups, simulated=bool(ss.is_example))
unused = [g for g in groups if fd.groups is None or g not in fd.groups.columns]
if unused:
    st.caption("Not used for grouping (one value among the genotypes drawn"
               + (", which are the test entries only" if ss.design == "augmented" else "") + "): " + ", ".join(unused))

# ---------------------------------------------------------------- style
with st.expander("Style and export settings", expanded=False, icon=":material/tune:"):
    s1, s2, s3, s4 = st.columns(4)
    width_label = s1.selectbox("Width", list(pub.WIDTHS_MM) + ["Custom"], index=0, key="fig_width",
                               help="Auto picks a single (85 mm), 1.5 (120 mm) or double (175 mm) journal column "
                                    "for each figure from how much it has to show.")
    width_mm = s1.number_input("Width (mm)", 60.0, 250.0, 175.0, 5.0, key="fig_width_mm") \
        if width_label == "Custom" else pub.WIDTHS_MM[width_label]
    font = s2.selectbox("Font", list(pub.FONTS), key="fig_font")
    font_pt = s2.slider("Base font size (pt)", 6.0, 12.0, 8.0, 0.5, key="fig_font_pt",
                        help="Size at the final printed width. Most journals ask for 6–9 pt.")
    div = s3.selectbox("Diverging colours (correlations, z-scores)", list(pub.DIVERGING), key="fig_div")
    cat = s3.selectbox("Group / cluster colours", list(pub.CATEGORICAL), key="fig_cat")
    fmt_label = s4.selectbox("File format", list(pub.FORMATS), key="fig_fmt",
                             help="TIFF or PNG for most journals; PDF, SVG or EPS keep text and lines as vectors.")
    dpi = s4.select_slider("Resolution (dpi)", [300, 600, 1200], 600 if fmt_label.startswith("TIFF") else 300,
                           key="fig_dpi", help="Raster formats only. 300 dpi for photos/colour, 600–1200 for line art.")
    titles = s4.toggle("Titles inside figures", value=True, key="fig_titles",
                       help="Journals usually want the title in the caption instead: switch off for submission.")
style = pub.Style(width_mm=float(width_mm), font=font, font_pt=float(font_pt), diverging=div, categorical=cat,
                  titles=titles)
fmt = pub.FORMATS[fmt_label]
style_key = json.dumps(style.__dict__, sort_keys=True)


@st.cache_data(show_spinner=False, max_entries=120)
def _preview(key: str, fig_key: str, opts_json: str, style_json: str, _fd):
    fig, tables = pub.render(fig_key, _fd, pub.Style(**json.loads(style_json)), json.loads(opts_json))
    return pub.export(fig, "png", 110), {k: v.to_csv() for k, v in tables.items()}, \
        (fig.get_figwidth() * 25.4, fig.get_figheight() * 25.4)


@st.cache_data(show_spinner=False, max_entries=60)
def _file(key: str, fig_key: str, opts_json: str, style_json: str, fmt: str, dpi: int, _fd) -> bytes:
    fig, _ = pub.render(fig_key, _fd, pub.Style(**json.loads(style_json)), json.loads(opts_json))
    return pub.export(fig, fmt, dpi)


data_key = f"{ss.result_key}|{tuple(traits)}|{ward_k}|{ward_dist}|{scale}|{tuple(groups)}"


def _option_widget(spec, o, container):
    wkey = f"fig_{spec.key}_{o.key}"
    ch = o.choices(fd) if callable(o.choices) else o.choices
    default = pub.default_options(spec, fd).get(o.key)
    if o.kind == "choice":
        ch = list(ch or [])
        if not ch:
            return None
        fmt_fn = (lambda v: "(none)" if v == "" else str(v))
        return container.selectbox(o.label, ch, index=ch.index(default) if default in ch else 0, key=wkey,
                                   format_func=fmt_fn, help=o.help or None)
    if o.kind == "int":
        lo, hi = ch
        return container.number_input(o.label, lo, hi, int(default), key=wkey)
    if o.kind == "float":
        lo, hi = ch
        return container.slider(o.label, float(lo), float(hi), float(default), 0.5, key=wkey)
    if o.kind == "bool":
        return container.checkbox(o.label, value=bool(default), key=wkey)
    if o.kind == "traits":
        return container.multiselect(o.label, list(ch), default=[t for t in (default or []) if t in ch], key=wkey)
    return None


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_")


# ---------------------------------------------------------------- catalogue
family = st.segmented_control("Figure family", pub.FAMILIES, default=pub.FAMILIES[0], key="fig_family") \
    or pub.FAMILIES[0]
st.caption({"Correlation": "Correlation matrices: choose the matrix (phenotypic, genotypic, environmental, "
                           "genotype means) in each figure's options.",
            "PCA": "Principal component analysis of adjusted genotype means.",
            "Clustering": f"Ward (k = {ward_k}, {ward_dist}) and Tocher (Mahalanobis D²) clusters.",
            "Groups": "Genotype means by the grouping columns chosen above."}.get(family, ""))
chosen = ss.setdefault("fig_chosen", {})
specs = [s for s in pub.CATALOGUE if s.family == family]
cols = st.columns(2, gap="large")
for i, spec in enumerate(specs):
    with cols[i % 2], st.container(border=True):
        st.markdown(f"**{spec.name}**")
        st.caption(spec.description)
        opts = {}
        if spec.options:
            with st.expander("Options"):
                for o in spec.options:
                    v = _option_widget(spec, o, st)
                    if v is not None:
                        opts[o.key] = v
        merged = {**pub.default_options(spec, fd), **opts}
        reason = spec.needs(fd, merged)
        if reason:
            st.info(reason, icon=":material/info:")
            chosen.pop(spec.key, None)
            continue
        oj = json.dumps(merged, sort_keys=True, default=str)
        try:
            png, tables, size = _preview(data_key, spec.key, oj, style_key, fd)
        except Exception as exc:  # a figure that cannot be drawn must not break the page
            st.warning(f"Could not draw this figure: {exc}")
            continue
        st.image(png, width="stretch")
        st.caption(f"{size[0]:.0f} × {size[1]:.0f} mm")
        b1, b2 = st.columns([1, 1])
        pick = b1.checkbox("Add to download set", value=spec.key in chosen, key=f"fig_pick_{spec.key}")
        if pick:
            chosen[spec.key] = oj
        else:
            chosen.pop(spec.key, None)
        if b2.button(f"Prepare {fmt_label.split()[0]}", key=f"fig_prep_{spec.key}", width="stretch"):
            ss[f"fig_ready_{spec.key}"] = (oj, style_key, fmt, dpi)
        ready = ss.get(f"fig_ready_{spec.key}")
        if ready == (oj, style_key, fmt, dpi):
            with st.spinner("Rendering…"):
                blob = _file(data_key, spec.key, oj, style_key, fmt, int(dpi), fd)
            st.download_button(f"Download {fmt_label.split()[0]} ({len(blob) / 1e6:.1f} MB)", blob,
                               f"{_slug(spec.key)}.{fmt}", pub.MIME[fmt], key=f"fig_dl_{spec.key}",
                               type="primary", width="stretch")

# ---------------------------------------------------------------- set download
st.divider()
st.subheader("Download set")
if not chosen:
    st.caption("Tick “Add to download set” on the figures you want. The set can include figures from every family.")
else:
    names = [pub.BY_KEY[k].name for k in chosen]
    st.markdown(f"{len(chosen)} figure(s): " + "; ".join(names))
    zip_sig = json.dumps([data_key, style_key, fmt, int(dpi), sorted(chosen.items())])
    if st.button(f"Build ZIP ({fmt_label}, {dpi} dpi)", type="primary"):
        buf = io.BytesIO()
        with st.spinner("Rendering figures…"), zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            lines = [f"BreederLab {__version__} figure set, {datetime.now():%Y-%m-%d %H:%M}",
                     f"Project: {ss.project_name}", f"Design: {ss.design}", f"Traits: {', '.join(traits)}",
                     f"Style: {style_key}", f"Format: {fmt} at {dpi} dpi (raster only)", ""]
            if ss.is_example:
                lines.insert(1, "SIMULATED EXAMPLE DATA - not real trial results")
            for n, (k, oj) in enumerate(chosen.items(), 1):
                spec = pub.BY_KEY[k]
                stem = f"Fig{n:02d}_{_slug(k)}"
                try:
                    fig, tables = pub.render(k, fd, style, json.loads(oj))
                except ValueError as exc:
                    lines.append(f"{stem}: not drawn ({exc})")
                    continue
                z.writestr(f"{stem}.{fmt}", pub.export(fig, fmt, int(dpi)))
                for tn, t in tables.items():
                    z.writestr(f"tables/{stem}_{_slug(tn)}.csv", t.to_csv())
                lines.append(f"{stem}: {spec.name}. Options: {oj}")
            z.writestr("README.txt", "\n".join(lines) + "\n")
        ss.fig_zip = buf.getvalue()
        ss.fig_zip_sig = zip_sig
    if ss.get("fig_zip") and ss.get("fig_zip_sig") == zip_sig:  # never offer a ZIP built from other settings
        stem = _slug(ss.project_name) or "breederlab"
        st.download_button("Download figures (.zip)", ss.fig_zip,
                           f"{stem}_figures{'_SIMULATED' if ss.is_example else ''}.zip", "application/zip",
                           width="stretch")
st.caption("Each figure comes with CSV files of the numbers drawn. PDF/SVG/EPS embed the fonts as TrueType, "
           "so text stays editable; Arial is used where installed, otherwise the metrically identical "
           "Liberation Sans shipped with BreederLab.")
