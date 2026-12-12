"""
StreakClean - the app.

Run it with:   streamlit run app.py

How this file is organised:
  1. Setup and helpers
  2. The top navigation bar and the sidebar
  3. One function per page: Home, Results, Metrics, About
"""

import base64
import html
import io
import time
import uuid
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import pipeline

BASE = Path(__file__).parent
PAGES = ["Home", "Results", "Metrics", "About"]
SCAN_SECONDS = 3.8          # how long the processing animation plays
COMET_SECONDS = 1.0         # the spark's lap around the Initiate button (matches .sc-comet in style.css)

# Colours for each theme. The charts use two colours (blue and amber), checked to stay
# distinct for colour-blind readers; the light theme uses darker versions of the same two.
THEMES = {
    "dark": {"text": "#CFE0FF", "muted": "#8FA3CC", "blue": "#3F8AD6", "amber": "#C57F30",
             "grid": "rgba(120,190,255,0.12)", "axis": "rgba(120,190,255,0.25)"},
    "light": {"text": "#0A0F1C", "muted": "#1F2738", "blue": "#1F5FA8", "amber": "#A8561A",
              "grid": "rgba(10,15,28,0.10)", "axis": "rgba(10,15,28,0.45)"},
}

# The three built-in sample images: (label, trail type, seed, optional second trail type)
SAMPLES = [
    ("Bright trail", "solid", 3, None),
    ("Faint trail", "faint", 1, None),
    ("Flare and dashes", "flare", 2, "dashed"),
]

st.set_page_config(page_title="StreakClean", page_icon="✦", layout="wide")


# ---------------------------------------------------------------------------
# 1. Setup and helpers
# ---------------------------------------------------------------------------
@st.cache_data
def font_face_css() -> str:
    """The Montserrat font, stored inside the project so the app works offline."""
    rules = []
    for weight in (300, 400):
        data = (BASE / "assets" / "fonts" / f"montserrat-latin-{weight}-normal.woff2").read_bytes()
        b64 = base64.b64encode(data).decode()
        rules.append(
            "@font-face { font-family: 'Montserrat'; font-style: normal; "
            f"font-weight: {weight}; font-display: swap; "
            f"src: url(data:font/woff2;base64,{b64}) format('woff2'); }}"
        )
    return "\n".join(rules)


@st.cache_data
def html_file(name: str, theme: str = "dark") -> str:
    """Read one of the .html pieces and put the font and the current theme into it."""
    return ((BASE / name).read_text(encoding="utf-8")
            .replace("/*FONT_FACE*/", font_face_css()).replace("__THEME__", theme))


def embed(html: str, height: int, fit_content: bool = False):
    """Show a piece of HTML (the banner, the scan animation, the slider) inside the page.
    fit_content lets newer Streamlit size the frame to the HTML; older versions use height."""
    if hasattr(st, "iframe"):                       # newer Streamlit versions
        st.iframe(html, height="content" if fit_content else height)
    else:                                           # older versions
        import streamlit.components.v1 as components
        components.html(html, height=height)


def to_data_url(rgb: np.ndarray, max_side: int = 1400, fmt: str = "JPEG") -> str:
    """Turn an image into text that can be placed straight inside HTML."""
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        rgb = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    if fmt == "PNG":                                # sharp edges (the mask) stay sharp
        Image.fromarray(rgb).save(buf, format="PNG")
    else:
        Image.fromarray(rgb).save(buf, format="JPEG", quality=92)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def get_sample(index: int) -> dict:
    label, kind, seed, extra = SAMPLES[index]
    sample = pipeline.make_sample(kind, seed=seed, extra_kind=extra)
    sample["png"] = to_png_bytes(sample["image"])
    return sample


@st.cache_data(ttl=30, show_spinner=False)
def available_models() -> list:
    """The trained models for the Model menu. Checked again every 30 s, so a newly
    trained model shows up without restarting the app."""
    return pipeline.list_models()


@st.cache_resource(show_spinner="Loading the model...")
def get_unet(model_path):
    """Load a model once and keep it in memory, one copy per checkpoint path (shared by
    everyone using the app). None as the path = no model: the baseline runs."""
    return pipeline.load_unet(model_path)


# The model_path argument is part of each cache key below, so a result made with one
# model is never shown for another. star_repair is in run_pipeline's key too.
# Star repair (rebuilding bright stars a trail crossed) runs with every model.
STAR_REPAIR = True


@st.cache_data(show_spinner=False)
def run_pipeline(image_bytes: bytes, sensitivity: int, model_path, star_repair: bool) -> dict:
    """Detect and remove trails. Cached, so the same image + setting + model + star repair is only
    processed once. The result records which model ran and whether star repair was on.
    star_repair is always STAR_REPAIR (on): the pipeline turns it on for every model."""
    result = pipeline.process(pipeline.load_image(image_bytes), sensitivity, get_unet(model_path))
    return {**result, "model_path": model_path}


@st.cache_data(show_spinner="Testing the detector on synthetic trails...")
def run_benchmark(sensitivity: int, model_path) -> pd.DataFrame:
    return pd.DataFrame(pipeline.run_benchmark(sensitivity, unet=get_unet(model_path)))


def analyse(image_bytes: bytes, name: str, sensitivity: int, model_path, sample_index=None) -> dict:
    """Run the pipeline and collect everything the Results page needs."""
    result = dict(run_pipeline(image_bytes, sensitivity, model_path, STAR_REPAIR))
    result.update({"name": name, "bytes": image_bytes, "sample_index": sample_index, "truth": None,
                   "model_path": model_path})
    if sample_index is not None:
        # Synthetic samples come with the true answer, so we can score the result
        sample = get_sample(sample_index)
        scores = pipeline.mask_metrics(result["mask"], sample["true_mask"])
        scores.update(pipeline.restoration_metrics(result["cleaned"], sample["clean"]))
        result["truth"] = scores
    return result


def go_to(page: str):
    st.session_state["page"] = page


# Short definitions shown by the "?" next to each score on the Metrics page
METRIC_HELP = {
    "Precision": "Of the pixels the detector marked as trail, the share that really are trail. "
                 "High means few false alarms.",
    "Recall": "Of the real trail pixels, the share the detector found. High means few missed trails.",
    "F1": "One score that balances precision and recall (their harmonic mean). "
          "It is only high when both are high.",
    "IoU": "Intersection over Union: the overlap between the detected trail and the true trail, "
           "divided by the area they cover together. 1.0 is a perfect match.",
    "PSNR": "Peak signal-to-noise ratio: how close the cleaned image is to the true clean sky, in decibels (dB). "
            "Higher is closer.",
    "SSIM": "Structural similarity: how alike the cleaned image and the clean sky look in brightness, "
            "contrast and detail, from 0 to 1. 1.0 means identical.",
}


def stat_row(items):
    """A row of headline numbers. items = list of (value, label) or (value, label, help).
    With help, a small "?" after the label opens a short definition when clicked (and closes on a second click).
    All the "?" share one name, so opening one closes the one that was open."""
    cells = []
    for v, l, *tip in items:
        label = l
        if tip and tip[0]:
            label = (f'{l}<details class="stat-help" name="stat-help"><summary aria-label="What is {html.escape(l)}?" '
                     f'title="What is {html.escape(l)}?">?</summary>'
                     f'<div class="stat-tip" role="note">{html.escape(tip[0])}</div></details>')
        cells.append(f'<div class="stat"><div class="stat-value">{v}</div><div class="stat-label">{label}</div></div>')
    st.markdown(f'<div class="stat-row">{"".join(cells)}</div>', unsafe_allow_html=True)


st.session_state.setdefault("page", "Home")
st.session_state.setdefault("source", None)        # "upload" or "sample"
st.session_state.setdefault("sample_index", 0)
st.session_state.setdefault("result", None)
# Light or dark. The choice is kept in the address bar (?theme=light), so it survives a page reload.
st.session_state.setdefault("light_theme", st.query_params.get("theme") == "light")


def switch_theme():
    """The sun / moon button in the navigation bar: flip the theme and keep it in the address bar."""
    st.session_state["light_theme"] = not st.session_state["light_theme"]
    if st.session_state["light_theme"]:
        st.query_params["theme"] = "light"
    else:
        st.query_params.pop("theme", None)


THEME = "light" if st.session_state["light_theme"] else "dark"
COLORS = THEMES[THEME]

css = (BASE / "style.css").read_text(encoding="utf-8")
if THEME == "light":
    css += "\n" + (BASE / "light.css").read_text(encoding="utf-8")   # light overrides go on top
st.markdown(f"<style>{font_face_css()}\n{css}</style>", unsafe_allow_html=True)

# Effects played once when you switch to one of these models (the training run's folder name).
# They are drawn by sky.html: "first-light" = focus + aurora, "starfall" = shooting stars + title shine.
MODEL_EFFECTS = {"outputs_finetune_v5": "first-light", "outputs_finetune_v4_asta": "starfall"}
st.session_state.setdefault("fx_token", uuid.uuid4().hex[:8])    # makes every switch's id unique


def run_folder(path):
    """A model's training-run folder name (outputs_v3/checkpoints/best.pt -> outputs_v3), or None."""
    if not path:
        return None
    ck = Path(path)
    return ck.parent.parent.name if ck.parent.name == "checkpoints" else ck.parent.name


def model_switched():
    """Runs when you pick a model in the sidebar: ask for that model's effect, if it has one."""
    folder = run_folder(st.session_state.get("model_path"))
    st.session_state["fx_count"] = st.session_state.get("fx_count", 0) + 1
    effect = MODEL_EFFECTS.get(folder)
    st.session_state["fx"] = (effect, f'{st.session_state["fx_token"]}-{st.session_state["fx_count"]}') if effect else None


# Models whose Home page takes on the "deeper void" look (training-run folder name), like MODEL_EFFECTS.
VOID_MODELS = {"outputs_finetune_v5"}       # Specula V-R


def model_mode(path) -> str:
    """"void" for a model in VOID_MODELS, otherwise "baseline". On "void" the Home page takes on the
    "deeper void" look: the page darkens (style.css, html[data-sc-model="void"]) and the
    banner's glow and vignette close in (intro.html). Purely a look: every model runs the same way."""
    return "void" if run_folder(path) in VOID_MODELS else "baseline"


# The animated starfield behind every page (an invisible frame that starts it; see sky.html).
# It also marks the page with the theme and the model mode (data-sc-theme, data-sc-model).
with st.container(key="sky"):
    embed(html_file("sky.html", THEME).replace("__MODEL__", model_mode(st.session_state.get("model_path"))),
          height=1)                                     # 1 px: Streamlit needs a size; CSS hides it
    if st.session_state.get("fx"):
        # a tiny invisible frame that tells the starfield to play the effect (once per switch)
        effect, fx_id = st.session_state["fx"]
        embed("<script>(function(){var n=0;(function go(){try{var w=window.parent;"
              f"if(w.__scFx){{w.__scFx('{effect}','{fx_id}');return;}}}}catch(e){{return;}}"
              "if(++n<50)setTimeout(go,100);})();})();</script>", height=1)


# ---------------------------------------------------------------------------
# 2. Navigation bar and sidebar
# ---------------------------------------------------------------------------
page = st.session_state["page"]

with st.container(key="nav"):
    brand, *slots, theme_slot = st.columns([5, 1, 1, 1, 1, 1.1], vertical_alignment="center")
    if page != "Home":       # the Home page already shows the big animated title
        brand.markdown('<div class="brand">Streak<span>Clean</span></div>', unsafe_allow_html=True)
    for slot, name in zip(slots, PAGES):
        slot.button(name, key=f"nav_{name.lower()}", on_click=go_to, args=(name,),
                    type="primary" if name == page else "secondary", width="stretch")
    with theme_slot, st.container(key="theme_switch"):
        st.button("☾  Dark" if THEME == "light" else "☀  Light", key="theme_button", on_click=switch_theme,
                  help="Switch to the dark theme" if THEME == "light" else "Switch to the light theme",
                  width="stretch")

def display_name(name: str) -> str:
    """A model's name as the app shows it: just the name. pipeline.MODEL_NAMES calls the first
    model "Specula IV-R (default)"; the "(default)" is dropped here, on screen only."""
    return name.removesuffix(" (default)")


def model_label(path) -> str:
    return display_name(pipeline.model_name(path)) if path else "Baseline"


# Each model's name is drawn as gradient text in its own colours: "ivr" = moonlight silver,
# "vr" = aurora. The colours are CSS variables (--sc-ivr-*, --sc-vr-*) set at the top of
# style.css for the dark theme and again in light.css, so they follow the theme by themselves.
MODEL_TONES = {"Specula IV-R": "ivr", "Specula V-R": "vr"}


def model_name_html(name: str) -> str:
    """A model's name, escaped, in its gradient colours (plain text for any other name)."""
    name = display_name(name)
    tone = MODEL_TONES.get(name)
    return f'<span class="sc-name sc-name-{tone}">{html.escape(name)}</span>' if tone else html.escape(name)


def tone_css(selector: str, tone: str) -> str:
    """The same gradient text as .sc-name-<tone> in style.css, for elements Streamlit draws
    (the Model menu's box and its list), which cannot be given a class. The menu is dark in
    both themes, so it uses the --sc-menu-* colours (style.css), which do not switch."""
    v = f"--sc-menu-{tone}"
    return (f"{selector} {{ color: var({v}-solid); caret-color: var({v}-solid); }}\n"
            "@supports (-webkit-background-clip: text) or (background-clip: text) {\n"
            f"  {selector} {{ -webkit-background-clip: text; background-clip: text;\n"
            "    -webkit-text-fill-color: transparent;\n"
            f"    background-image: var({v}-grad); background-size: var({v}-size); animation: var({v}-motion); }}\n"
            "}\n")


def model_menu_css(paths: list) -> str:
    """Colour the Model menu: the chosen name in its box, and each name in the open list.
    The list's options are numbered 0, 1, ... in the order of `paths` (data-key)."""
    rules = []
    tone = MODEL_TONES.get(model_label(st.session_state.get("model_path")))
    if tone:
        rules.append(tone_css('.stApp [data-testid="stSelectbox"] input[aria-label="Model"]', tone))
    for i, path in enumerate(paths):
        tone = MODEL_TONES.get(model_label(path))
        if tone:
            rules.append(tone_css(f'[role="listbox"][aria-label="Model"] [role="option"][data-key="{i}"] [data-item-hl]', tone))
    return "<style>\n" + "".join(rules) + "</style>" if rules else ""


def sidebar_model_name(path, paths):
    """Show the selected model's name under the Model menu, in its gradient colours, with the
    "Star-preserving restoration" line (star repair runs with every model)."""
    if not path:
        return
    note = '<div class="sc-model-note">✦ Star-preserving restoration</div>'
    st.sidebar.markdown(f'{model_menu_css(paths)}<div class="sc-model">{model_name_html(model_label(path))}</div>{note}',
                        unsafe_allow_html=True)


MODELS = available_models()
with st.sidebar:
    st.header("Settings")
    # The chosen model is kept in st.session_state["model_path"] (the selectbox's key), so it
    # stays the same when you move between pages. The first model in the list is the default.
    if MODELS:
        paths = [m["path"] for m in MODELS]
        names = {m["path"]: display_name(m["name"]) for m in MODELS}
        if st.session_state.get("model_path") not in paths:
            st.session_state["model_path"] = paths[0]
        st.selectbox("Model", paths, key="model_path", format_func=lambda p: names.get(p, p), on_change=model_switched,
                     help="Which trained U-Net finds the trails. Each model uses its own tuned threshold.")
        sidebar_model_name(st.session_state["model_path"], paths)
    else:
        st.session_state["model_path"] = None
        st.selectbox("Model", ["Baseline (no trained model found)"], disabled=True,
                     help="No best.pt was found in the main project's outputs folders.")
    sensitivity = st.slider(
        "Detection sensitivity", min_value=0, max_value=100, value=50,
        help="Higher values catch fainter trails but may also pick up other bright lines.",
    )
    st.caption("Higher = catches fainter trails.")

MODEL_PATH = st.session_state["model_path"]


# ---------------------------------------------------------------------------
# 3a. Home
# ---------------------------------------------------------------------------
def choose_sample(index: int):
    st.session_state["source"] = "sample"
    st.session_state["sample_index"] = index


def uploaded_changed():
    if st.session_state.get("uploader") is not None:
        st.session_state["source"] = "upload"


def page_home():
    embed(html_file("intro.html", THEME).replace("__MODEL__", model_mode(MODEL_PATH)), height=460)

    st.markdown('<p class="intro-line">Upload a night-sky photo and StreakClean will find '
                "and remove satellite trails.</p>", unsafe_allow_html=True)

    left, middle, right = st.columns([1, 3, 1])
    with middle:
        uploaded = st.file_uploader("Upload your astrophotography image", key="uploader",
                                    type=["png", "jpg", "jpeg", "tif", "tiff"], on_change=uploaded_changed)

        # Sample images, for trying the app without a photo of your own
        with st.container(key="samples"):
            st.markdown('<p class="quiet">No photo to hand? Try a synthetic sample.</p>', unsafe_allow_html=True)
            for i, col in enumerate(st.columns(len(SAMPLES))):
                with col:
                    st.image(get_sample(i)["image"], width="stretch")
                    chosen = st.session_state["source"] == "sample" and st.session_state["sample_index"] == i
                    st.button(SAMPLES[i][0], key=f"sample_{i}", on_click=choose_sample, args=(i,),
                              type="primary" if chosen else "secondary", width="stretch")

        # Which image are we working on? The most recent choice wins.
        image_bytes, name, sample_index = None, None, None
        if st.session_state["source"] == "upload" and uploaded is not None:
            image_bytes, name = uploaded.getvalue(), uploaded.name
        elif st.session_state["source"] == "sample":
            sample_index = st.session_state["sample_index"]
            image_bytes, name = get_sample(sample_index)["png"], f"Sample: {SAMPLES[sample_index][0]}"

        preview_slot = st.empty()
        if image_bytes is not None:
            try:
                preview = to_data_url(pipeline.load_image(image_bytes), max_side=1100)
            except Exception:
                st.error("StreakClean couldn't open this file. Save it as a PNG or JPEG and upload it again.")
                image_bytes = None
            else:
                with preview_slot:
                    embed(
                        html_file("scan.html", THEME).replace("__MODE__", "idle").replace("__ORIGINAL__", preview)
                        .replace("__ALT__", "The image you selected").replace("__CAPTION__", html.escape(name))
                        .replace("__OVERLAY__", "").replace("__CLEANED__", ""),
                        height=460,
                    )

        # The button stays greyed out until an image is chosen
        with st.container(key="initiate"):
            start = st.button("✦   Initiate StarClean   →", disabled=image_bytes is None)

        if start:
            clicked_at = time.time()
            result = analyse(image_bytes, name, sensitivity, MODEL_PATH, sample_index)
            # let the comet finish its lap around the button before the scan begins
            time.sleep(max(0.0, COMET_SECONDS - (time.time() - clicked_at)))
            st.session_state["result"] = result
            with preview_slot:                      # play the processing animation
                embed(
                    html_file("scan.html", THEME).replace("__MODE__", "scan")
                    .replace("__ORIGINAL__", to_data_url(result["original"], 1100))
                    .replace("__ALT__", "Processing your image").replace("__CAPTION__", "")
                    .replace("__OVERLAY__", to_data_url(result["overlay"], 1100))
                    .replace("__CLEANED__", to_data_url(result["cleaned"], 1100)),
                    height=460,
                )
            time.sleep(SCAN_SECONDS)
            go_to("Results")
            st.rerun()


# ---------------------------------------------------------------------------
# 3b. Results
# ---------------------------------------------------------------------------
def rerun_with(value: int, model_path):
    old = st.session_state["result"]
    st.session_state["result"] = analyse(old["bytes"], old["name"], value, model_path, old["sample_index"])


def open_large(label: str, picture: np.ndarray):
    """Show one result image on its own in a pop-up: whole image first, zoom in to scroll around."""
    @st.dialog(label, width="large")
    def window():
        data = (to_data_url(picture, 4000, "PNG") if picture.ndim == 2      # the mask: keep sharp edges
                else to_data_url(picture, 4000))
        embed(html_file("zoom.html", THEME).replace("__IMAGE__", data).replace("__LABEL__", label),
              height=620, fit_content=True)
    window()


def page_results():
    result = st.session_state["result"]
    st.markdown('<h1 class="page-title">Results</h1>', unsafe_allow_html=True)

    if result is None:
        st.markdown('<p class="lead">Nothing has been cleaned yet. Choose a photo on the Home page '
                    "and press Initiate StarClean.</p>", unsafe_allow_html=True)
        st.button("Go to Home", on_click=go_to, args=("Home",))
        return

    # the method reads "<model name>: U-Net + trail subtraction"; the name gets its gradient colours
    method, ran = html.escape(result["method"]), result.get("model_path")
    if ran and result["method"].startswith(pipeline.model_name(ran) + ":"):
        method = model_name_html(model_label(ran)) + html.escape(result["method"][len(pipeline.model_name(ran)):])
    st.markdown(f'<p class="lead">{html.escape(result["name"])} &nbsp;|&nbsp; {method} '
                f'&nbsp;|&nbsp; sensitivity {result["sensitivity"]}</p>', unsafe_allow_html=True)

    count = result["trail_count"]
    stat_row([
        (count, "trail found" if count == 1 else "trails found"),
        (f'{result["affected_pct"]:.2f}%', "of the image repaired"),
        (f'{result["seconds"]:.2f} s', "processing time"),
    ])

    if count == 0:
        st.info(f'No trails were found at sensitivity {result["sensitivity"]}. '
                "Raise the sensitivity in the sidebar and run again.")
    model_changed = MODEL_PATH != result.get("model_path")
    if sensitivity != result["sensitivity"] or model_changed:
        label = (f"Run again with {model_label(MODEL_PATH)} at sensitivity {sensitivity}" if model_changed
                 else f"Run again at sensitivity {sensitivity}")
        st.button(label, on_click=rerun_with, args=(sensitivity, MODEL_PATH))

    view = st.segmented_control("How to compare", ["Side by side", "Slider"], default="Side by side",
                                key="view", label_visibility="collapsed") or "Side by side"

    if view == "Side by side":
        show_mask = st.toggle("Show the plain mask", value=False,
                              help="The mask is the black-and-white map of pixels that get repaired.")
        with st.container(key="triptych"):
            middle = ("Mask", result["mask"]) if show_mask else ("Detected trails", result["overlay"])
            pictures = [("Original", result["original"]), middle, ("Cleaned", result["cleaned"])]
            for i, (col, (label, picture)) in enumerate(zip(st.columns(3), pictures)):
                # the button is stretched over the picture (style.css), so clicking the picture opens it
                with col.container(key=f"pic_{i}"):
                    st.image(picture, caption=label, width="stretch")
                    if st.button(f"Open {label} larger", key=f"open_{i}"):
                        open_large(label, picture)
    else:
        embed(
            html_file("compare.html", THEME).replace("__BEFORE__", to_data_url(result["original"]))
            .replace("__AFTER__", to_data_url(result["cleaned"])),
            height=564,
        )

    stem = Path(result["name"].replace("Sample: ", "sample ").replace(" ", "_")).stem
    d1, d2, _ = st.columns([3, 2, 4])
    d1.download_button("Download cleaned image", to_png_bytes(result["cleaned"]),
                       file_name=f"{stem}_cleaned.png", mime="image/png", type="primary", width="stretch")
    d2.download_button("Download mask", to_png_bytes(result["mask"]),
                       file_name=f"{stem}_mask.png", mime="image/png", width="stretch")

    if result["truth"]:
        t = result["truth"]
        st.markdown('<h2 class="section-title">Accuracy on this sample</h2>'
                    '<p class="quiet">This sample is synthetic, so the true trail position and the clean sky '
                    "are known and the result can be scored.</p>", unsafe_allow_html=True)
        stat_row([
            (f'{t["precision"]:.2f}', "Precision"), (f'{t["recall"]:.2f}', "Recall"),
            (f'{t["f1"]:.2f}', "F1"), (f'{t["iou"]:.2f}', "IoU"),
            (f'{t["psnr"]:.1f} dB', "PSNR"), (f'{t["ssim"]:.3f}', "SSIM"),
        ])


# ---------------------------------------------------------------------------
# 3c. Metrics
# ---------------------------------------------------------------------------
def themed(chart: alt.Chart) -> alt.Chart:
    """Make a chart match the app: transparent background, quiet axes."""
    return (chart.configure(background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=COLORS["text"], titleColor=COLORS["muted"], labelFont="Montserrat",
                            titleFont="Montserrat", labelFontSize=12, titleFontSize=12, titleFontWeight=400,
                            gridColor=COLORS["grid"], domainColor=COLORS["axis"], tickColor=COLORS["axis"])
            .configure_legend(labelColor=COLORS["text"], titleColor=COLORS["muted"], labelFont="Montserrat", labelFontSize=12,
                              orient="top", title=None))


def page_metrics():
    st.markdown('<h1 class="page-title">Metrics</h1>', unsafe_allow_html=True)
    df = run_benchmark(sensitivity, MODEL_PATH)
    by_kind = df.groupby("label", sort=False).mean(numeric_only=True).reset_index()

    status = pipeline.unet_status(get_unet(MODEL_PATH))
    running = (f'the trained U-Net {model_name_html(status["name"])} with trail subtraction' if status["active"]
               else "the classical baseline (line detection + inpainting), because no trained U-Net was found")
    st.markdown(
        f'<h2 class="section-title">{model_name_html(status["name"]) if status["active"] else "Baseline"} detector on synthetic trails</h2>'
        f'<p class="lead">Measured just now on {len(df)} generated test images, '
        f'{len(df) // len(by_kind)} for each trail type, at sensitivity {sensitivity}. '
        f"These numbers describe {running}.</p>",
        unsafe_allow_html=True)

    stat_row([
        (f'{df["precision"].mean():.2f}', "Precision", METRIC_HELP["Precision"]),
        (f'{df["recall"].mean():.2f}', "Recall", METRIC_HELP["Recall"]),
        (f'{df["f1"].mean():.2f}', "F1", METRIC_HELP["F1"]),
        (f'{df["iou"].mean():.2f}', "IoU", METRIC_HELP["IoU"]),
        (f'{df["psnr"].mean():.1f} dB', "PSNR after cleaning", METRIC_HELP["PSNR"]),
        (f'{df["ssim"].mean():.3f}', "SSIM after cleaning", METRIC_HELP["SSIM"]),
    ])

    left, right = st.columns(2, gap="large")
    order = list(by_kind["label"])
    with left:
        st.markdown('<h3 class="chart-title">Detection: IoU for each trail type</h3>'
                    '<p class="quiet">1.0 would be a perfect match with the true mask.</p>', unsafe_allow_html=True)
        base = alt.Chart(by_kind).encode(
            y=alt.Y("label:N", sort=order, title=None),
            x=alt.X("iou:Q", title="IoU", scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("label:N", title="Trail type"), alt.Tooltip("iou:Q", format=".2f", title="IoU"),
                     alt.Tooltip("precision:Q", format=".2f", title="Precision"),
                     alt.Tooltip("recall:Q", format=".2f", title="Recall")],
        )
        bars = base.mark_bar(color=COLORS["blue"], cornerRadiusEnd=4, height=16)
        labels = base.mark_text(align="left", dx=6, color=COLORS["text"], font="Montserrat", fontSize=12).encode(
            text=alt.Text("iou:Q", format=".2f"))
        st.altair_chart(themed((bars + labels).properties(height=300)), width="stretch")

    with right:
        st.markdown('<h3 class="chart-title">Restoration: PSNR before and after cleaning</h3>'
                    '<p class="quiet">Higher is closer to the clean sky. Measured in dB.</p>', unsafe_allow_html=True)
        long = by_kind.melt(id_vars="label", value_vars=["psnr_before", "psnr"], var_name="stage", value_name="db")
        long["stage"] = long["stage"].map({"psnr_before": "With trail", "psnr": "After cleaning"})
        chart = alt.Chart(long).mark_bar(cornerRadiusEnd=4, height=9).encode(
            y=alt.Y("label:N", sort=order, title=None),
            yOffset=alt.YOffset("stage:N", sort=["With trail", "After cleaning"]),
            x=alt.X("db:Q", title="PSNR (dB)"),
            color=alt.Color("stage:N", sort=["With trail", "After cleaning"],
                            scale=alt.Scale(domain=["With trail", "After cleaning"], range=[COLORS["amber"], COLORS["blue"]])),
            tooltip=[alt.Tooltip("label:N", title="Trail type"), alt.Tooltip("stage:N", title="Image"),
                     alt.Tooltip("db:Q", format=".1f", title="PSNR (dB)")],
        )
        st.altair_chart(themed(chart.properties(height=300)), width="stretch")

    with st.expander("Show the numbers as a table"):
        table = by_kind[["label", "precision", "recall", "f1", "iou", "psnr_before", "psnr", "ssim", "mse"]].rename(
            columns={"label": "Trail type", "precision": "Precision", "recall": "Recall", "f1": "F1", "iou": "IoU",
                     "psnr_before": "PSNR with trail (dB)", "psnr": "PSNR cleaned (dB)", "ssim": "SSIM", "mse": "MSE"})
        st.dataframe(table.round(3), hide_index=True, width="stretch")

    # ---- U-Net training curves: appear once a training log exists ----
    st.markdown('<h2 class="section-title">U-Net training</h2>', unsafe_allow_html=True)
    # the selected model's own training log; without one, metrics/training_log.csv if you made it
    model_log = pipeline.training_log_path(MODEL_PATH) if status["active"] else None
    log_path = model_log or BASE / "metrics" / "training_log.csv"
    if model_log:
        st.markdown(f'<p class="quiet">From <code>{html.escape(model_log.parent.parent.name)}/logs/history.csv</code>, '
                    f'the training run of {model_name_html(status["name"])}.</p>', unsafe_allow_html=True)
    if not log_path.exists():
        st.markdown(
            '<p class="lead">No training log yet. When you train the U-Net, save a file at '
            "<code>metrics/training_log.csv</code> with the columns <code>epoch</code>, <code>train_loss</code> "
            "and <code>val_loss</code> (and <code>val_iou</code> if you have it). "
            "The loss curves will appear here.</p>", unsafe_allow_html=True)
        return
    log = pd.read_csv(log_path)
    if not {"epoch", "train_loss", "val_loss"} <= set(log.columns):
        st.error("metrics/training_log.csv needs the columns epoch, train_loss and val_loss.")
        return
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown('<h3 class="chart-title">Loss for each epoch</h3>', unsafe_allow_html=True)
        long = log.melt(id_vars="epoch", value_vars=["train_loss", "val_loss"], var_name="series", value_name="loss")
        long["series"] = long["series"].map({"train_loss": "Training", "val_loss": "Validation"})
        chart = alt.Chart(long).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30)).encode(
            x=alt.X("epoch:Q", title="Epoch"), y=alt.Y("loss:Q", title="Loss"),
            color=alt.Color("series:N", scale=alt.Scale(domain=["Training", "Validation"], range=[COLORS["blue"], COLORS["amber"]])),
            tooltip=["epoch:Q", "series:N", alt.Tooltip("loss:Q", format=".4f")],
        )
        st.altair_chart(themed(chart.properties(height=300)), width="stretch")
    if "val_iou" in log.columns:
        with right:
            st.markdown('<h3 class="chart-title">Validation IoU for each epoch</h3>', unsafe_allow_html=True)
            chart = alt.Chart(log).mark_line(strokeWidth=2, color=COLORS["blue"], point=alt.OverlayMarkDef(size=30, color=COLORS["blue"])).encode(
                x=alt.X("epoch:Q", title="Epoch"), y=alt.Y("val_iou:Q", title="IoU", scale=alt.Scale(domain=[0, 1])),
                tooltip=["epoch:Q", alt.Tooltip("val_iou:Q", format=".3f", title="IoU")],
            )
            st.altair_chart(themed(chart.properties(height=300)), width="stretch")


# ---------------------------------------------------------------------------
# 3d. About
# ---------------------------------------------------------------------------
def page_about():
    st.markdown('<h1 class="page-title">About</h1>', unsafe_allow_html=True)
    status = pipeline.unet_status(get_unet(MODEL_PATH))
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(
            """
            <p class="lead">Satellites crossing a telescope's view during a long exposure leave bright
            streaks that hide stars, galaxies and nebulae. StreakClean finds those streaks and rebuilds
            the sky underneath them, leaving the rest of the photo untouched.</p>

            <h2 class="section-title">How it works</h2>
            <ol class="steps">
              <li><b>Read the photo.</b> The image is opened and cut into overlapping 256 x 256 pieces.</li>
              <li><b>Detect the trails.</b> A lightweight U-Net, trained on synthetic trails drawn onto
                  real sky images and then fine-tuned on real trails, marks every trail pixel. It also
                  looks at flipped copies of the image and averages the answers.</li>
              <li><b>Build the mask.</b> Pixels above the sensitivity threshold become the mask. Lone
                  round marks (stars) are dropped, and the mask is widened just enough to cover the
                  trail's glow.</li>
              <li><b>Restore the sky.</b> The trail's own light is estimated along its length and
                  subtracted, in two passes, so the real stars and sky grain underneath are kept.
                  Then <b>star repair</b> rebuilds any bright star the trail crossed. Both models
                  restore this way.</li>
              <li><b>Measure.</b> Detection is scored with Precision, Recall, F1 and IoU. Restoration
                  is scored with PSNR, SSIM and MSE.</li>
            </ol>
            """, unsafe_allow_html=True)
    with right:
        if status["active"]:
            threshold = (f'tuned threshold {status["threshold"]:.2f}' if status["tuned"]
                         else f'threshold {status["threshold"]:.2f} (the default: this model has no tuning file)')
            running = (f'<p class="body">The <b>trained U-Net {model_name_html(status["name"])}</b> with '
                       f'<b>trail subtraction plus star repair</b>, running on {html.escape(status["device"])}, {threshold}.</p>'
                       f'<p class="quiet">Checkpoint: <code>{html.escape(status["model"])}</code></p>')
        else:
            running = ('<p class="body">The <b>baseline method</b>: classical line detection with OpenCV '
                       "inpainting, because the trained U-Net could not be loaded"
                       + (f' (<code>{html.escape(status["error"])}</code>)' if status["error"] else "") + ".</p>")
        st.markdown('<h2 class="section-title first">What is running today</h2>' + running, unsafe_allow_html=True)
        st.markdown(
            """
            <h2 class="section-title">Synthetic trail types</h2>
            <p class="body">Solid, faint, thick or blurred, fading, flare, dashed, parallel groups and
            beaded (chains of faint dots). Each is drawn onto a clean star field, so the true mask is
            known exactly. Star spikes, halos and glows are added too, unmasked, so the model learns
            to leave them alone.</p>
            <p class="body">""" + model_name_html("Specula V-R") + """ also trained on hair-thin trails; cut
            trails, broken into pieces or ending partway across the image; real trails from the ASTA
            and StreaksYolo telescopes, transplanted onto new skies; trails over bright stars; heavy
            grain and phone/WhatsApp-style compression; and smooth and star-field skies
            (DeepSpaceYolo). In all, about 97,000 training images: about 91,000 synthetic and
            5,867 real.</p>

            <h2 class="section-title">Known limits</h2>
            <p class="body">Where a very bright trail saturates the pixels, the sky underneath was never
            recorded and can only be estimated. Slightly curved trails can leave a faint leftover.
            Stars under dashed trails may be dimmed. Results are saved as 8-bit PNG files.</p>
            """, unsafe_allow_html=True)


{"Home": page_home, "Results": page_results, "Metrics": page_metrics, "About": page_about}[page]()
