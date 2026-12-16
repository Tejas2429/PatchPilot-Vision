"""PatchPilot Vision: interactive CIFAR-10 image classification demo."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


PROJECT_NAME = "PatchPilot Vision"
REFERENCE_MODEL = "pfpdostudent/deit-tiny-cifar10-lab"
LOCAL_MODEL = Path("outputs/best_model")
SMOKE_METRICS = Path("outputs/cpu_smoke/test_metrics.json")
LABELS = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

st.set_page_config(page_title=PROJECT_NAME, page_icon="🧭", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
    .stApp { background: #080d16; color: #edf3ff; }
    [data-testid="stSidebar"] { background: #0c1422; border-right: 1px solid #202c40; }
    [data-testid="stHeader"] { background: rgba(8,13,22,0.75); }
    .block-container { max-width: 1280px; padding-top: 2rem; padding-bottom: 4rem; }
    .eyebrow { color:#72e0c1; text-transform:uppercase; letter-spacing:.18em; font:500 11px 'DM Mono',monospace; }
    .hero { padding: 28px 32px; border:1px solid #26364d; border-radius:22px; background:radial-gradient(circle at 90% 10%,#1a3b43 0,transparent 32%),linear-gradient(135deg,#111c2b,#0d1421 62%,#111a29); margin-bottom:22px; }
    .hero h1 { color:#f4f7ff; font-size:clamp(32px,5vw,54px); line-height:1.04; letter-spacing:-.055em; margin:.55rem 0 .8rem; }
    .hero p { color:#a8b6ca; max-width:720px; margin:0; font-size:15px; }
    .panel { border:1px solid #26364d; border-radius:18px; background:#0e1725; padding:20px 22px; min-height:130px; }
    .panel-label { color:#8fa1ba; text-transform:uppercase; letter-spacing:.12em; font:500 10px 'DM Mono',monospace; }
    .panel-value { color:#f1f6ff; font-weight:800; font-size:30px; letter-spacing:-.04em; margin-top:10px; }
    .panel-note { color:#89a0b6; font-size:12px; margin-top:3px; }
    .section-title { color:#f0f4fc; font-size:20px; font-weight:750; letter-spacing:-.025em; margin:10px 0 4px; }
    .muted { color:#92a2b8; font-size:13px; }
    .result-card { border:1px solid #2b4654; border-radius:18px; padding:20px; background:linear-gradient(135deg,#10231f,#0d1724 75%); }
    .pill { display:inline-block; padding:5px 9px; border-radius:100px; background:#183d39; color:#7ce4c3; font:500 10px 'DM Mono',monospace; text-transform:uppercase; letter-spacing:.08em; }
    div[data-testid="stFileUploader"] { background:#0e1725; border:1px dashed #39516a; border-radius:18px; padding:16px; }
    .small-code { color:#7ce4c3; font:12px 'DM Mono',monospace; }
    hr { border-color:#223047; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the selected vision transformer…")
def load_model(model_id: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(model_id).to(device).eval()
    return processor, model, device


def read_smoke_metrics():
    for path in (Path("outputs/test_metrics.json"), SMOKE_METRICS):
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
    return None


def label_for(model, index: int) -> str:
    mapping = model.config.id2label or {}
    value = mapping.get(str(index), mapping.get(index))
    if not value or value.lower().startswith("label_"):
        return LABELS[index] if 0 <= index < len(LABELS) else str(index)
    return value


st.markdown(
    f"""
    <div class="hero">
      <div class="eyebrow">Vision intelligence · CIFAR-10</div>
      <h1>{PROJECT_NAME}</h1>
      <p>Drop in a small image and see how a patch-based transformer reads it. Explore the top predictions, confidence distribution, and the model behind each result.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("<div class='eyebrow'>Workbench</div>", unsafe_allow_html=True)
    st.markdown("### Model setup")
    choices = {"CIFAR-10 tuned · recommended": REFERENCE_MODEL}
    if (LOCAL_MODEL / "config.json").exists():
        choices["My local checkpoint · smoke run"] = str(LOCAL_MODEL)
    selected_name = st.selectbox("Checkpoint", list(choices))
    selected_model = choices[selected_name]
    top_k = st.slider("Top predictions", min_value=1, max_value=5, value=3)
    st.caption("The recommended checkpoint is community fine-tuned. Its published benchmark is author-reported and not independently reproduced here.")
    st.markdown("---")
    st.markdown("**Classes**")
    st.caption("airplane · automobile · bird · cat · deer · dog · frog · horse · ship · truck")
    st.markdown("<span class='small-code'>DEIT-TINY / 224PX / RGB</span>", unsafe_allow_html=True)

smoke = read_smoke_metrics()
cols = st.columns(3)
published_score = "94.35%*"
score_note = "checkpoint author-reported CIFAR-10 test accuracy"
if smoke:
    local_acc = float(smoke.get("accuracy", 0)) * 100
    local_f1 = float(smoke.get("macro_f1", 0)) * 100
    data_n = smoke.get("num_test_examples", "subset")
else:
    local_acc, local_f1, data_n = None, None, None
cards = [
    ("REFERENCE SCORE", published_score, score_note),
    ("LOCAL SMOKE ACCURACY", f"{local_acc:.1f}%" if local_acc is not None else "Not run", f"{data_n} test images · partial smoke run" if local_acc is not None else "Run train.py to measure this project"),
    ("LOCAL MACRO F1", f"{local_f1:.2f}%" if local_f1 is not None else "Not run", "Per-class F1 averaged equally"),
]
for column, card in zip(cols, cards):
    with column:
        st.markdown(
            f"<div class='panel'><div class='panel-label'>{card[0]}</div><div class='panel-value'>{card[1]}</div><div class='panel-note'>{card[2]}</div></div>",
            unsafe_allow_html=True,
        )

st.markdown("<div class='section-title'>Try an image</div><div class='muted'>CIFAR-10 has ten everyday object classes. The benchmark images are only 32×32 pixels.</div>", unsafe_allow_html=True)
upload_col, result_col = st.columns([0.95, 1.05], gap="large")
with upload_col:
    uploaded = st.file_uploader("Choose a JPG, PNG, or WEBP image", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=False)
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption=f"Uploaded image · {image.width} × {image.height}", use_container_width=True)
    run = st.button("Classify image", type="primary", use_container_width=True, disabled=uploaded is None)

with result_col:
    if uploaded is None:
        st.markdown("<div class='panel'><div class='pill'>Ready when you are</div><div class='section-title'>Predictions appear here</div><p class='muted'>Upload an image to see the leading class and the model's score distribution.</p></div>", unsafe_allow_html=True)
    elif run:
        try:
            processor, model, device = load_model(selected_model)
            inputs = processor(images=image, return_tensors="pt").to(device)
            with torch.inference_mode():
                probabilities = model(**inputs).logits.softmax(dim=-1)[0]
            values, indices = probabilities.topk(min(top_k, probabilities.numel()))
            best_label = label_for(model, int(indices[0]))
            best_score = float(values[0])
            st.markdown(
                f"<div class='result-card'><div class='pill'>Top match</div><div style='font-size:34px;font-weight:800;letter-spacing:-.04em;margin-top:12px'>{best_label.title()}</div><div class='muted' style='margin-top:4px'>Model score {best_score:.1%} · {selected_name}</div></div>",
                unsafe_allow_html=True,
            )
            st.markdown("<div class='section-title'>Other likely classes</div>", unsafe_allow_html=True)
            rows = []
            for value, index in zip(values.cpu().tolist(), indices.cpu().tolist()):
                rows.append({"Class": label_for(model, index).title(), "Score": value})
            st.bar_chart({row["Class"]: row["Score"] for row in rows}, y_label="Softmax score", height=260, color="#70dfbf")
            st.caption("Scores are softmax outputs and are not calibrated probabilities. CIFAR-10 labels are the only classes supported by these checkpoints.")
        except Exception as error:  # show actionable download/model errors in the UI
            st.error(f"Could not load or run this checkpoint: {error}")
            st.info("Check your internet connection and try the classifier again. The first run downloads the model from Hugging Face.")
    else:
        st.markdown("<div class='panel'><div class='pill'>Image loaded</div><div class='section-title'>Ready to classify</div><p class='muted'>Press the button to run the selected checkpoint.</p></div>", unsafe_allow_html=True)

st.markdown("---")
left, right = st.columns([1.15, 0.85], gap="large")
with left:
    st.markdown("<div class='section-title'>How the transformer sees it</div>", unsafe_allow_html=True)
    stage_cols = st.columns(4)
    stages = [("01", "Prepare", "RGB resize & normalization"), ("02", "Patchify", "16×16 patch embeddings + class token"), ("03", "Attend", "12 self-attention encoder blocks"), ("04", "Classify", "10-class prediction head")]
    for column, (number, name, description) in zip(stage_cols, stages):
        with column:
            st.markdown(f"<div class='panel' style='min-height:125px'><div class='eyebrow'>{number}</div><div style='font-weight:750;margin:8px 0'>{name}</div><div class='muted'>{description}</div></div>", unsafe_allow_html=True)
with right:
    st.markdown("<div class='section-title'>Model notes</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='panel'><div class='panel-label'>BENCHMARK TRANSPARENCY</div><p class='muted' style='margin-top:12px'>*The reference checkpoint card reports 94.35% test accuracy and 93.15% validation accuracy. Those figures belong to that checkpoint's author; this project has not independently reproduced them.</p><p class='muted'>The locally trained checkpoint currently shown is from a limited CPU smoke run and is not suitable for accuracy-sensitive use.</p></div>",
        unsafe_allow_html=True,
    )

st.markdown("<div style='text-align:center;color:#71839b;font-size:11px;margin-top:30px'>PATCHPILOT VISION · TRANSFORMER DEMO · CIFAR-10</div>", unsafe_allow_html=True)
