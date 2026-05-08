"""
╔══════════════════════════════════════════════════════════╗
║   Document → Markdown Generator                          ║
║   Qwen2-VL-2B · QLoRA Fine-Tuned · Streamlit App        ║
╚══════════════════════════════════════════════════════════╝

Deploy:
    streamlit run streamlit_app.py

Install:
    pip install streamlit transformers peft bitsandbytes accelerate qwen-vl-utils torch pillow
"""

import os
import tempfile
import warnings
from pathlib import Path

import streamlit as st
from PIL import Image
import torch

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
#  PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Doc → Markdown | VLM",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:ital,wght@0,400;0,500;1,400&family=Syne:wght@400;600;700;800&display=swap');

/* ── global reset ── */
html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}

/* ── app background ── */
.stApp {
    background: #0a0d14;
    color: #c8d0e0;
}

/* ── sidebar ── */
[data-testid="stSidebar"] {
    background: #0f1420 !important;
    border-right: 1px solid #1e2535 !important;
}
[data-testid="stSidebar"] * {
    color: #9aa5be !important;
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #e2e8f4 !important;
}
[data-testid="stSidebar"] hr {
    border-color: #1e2535 !important;
}

/* ── main header ── */
.hero-wrap {
    background: linear-gradient(135deg, #0f1728 0%, #111a2e 50%, #0d1520 100%);
    border: 1px solid #1e2d47;
    border-radius: 16px;
    padding: 36px 40px 28px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.hero-wrap::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 240px; height: 240px;
    background: radial-gradient(circle, #2563eb18 0%, transparent 70%);
    pointer-events: none;
}
.hero-wrap::after {
    content: '';
    position: absolute;
    bottom: -40px; left: -40px;
    width: 180px; height: 180px;
    background: radial-gradient(circle, #0f766e18 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    background: linear-gradient(90deg, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 6px 0;
}
.hero-sub {
    color: #64748b;
    font-size: 0.9rem;
    font-family: 'DM Mono', monospace;
    letter-spacing: 0.02em;
}
.badge-row {
    display: flex;
    gap: 8px;
    margin-top: 16px;
    flex-wrap: wrap;
}
.badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-family: 'DM Mono', monospace;
    font-weight: 500;
    letter-spacing: 0.04em;
}
.badge-blue  { background: #1e3a5f; color: #60a5fa; border: 1px solid #2563eb44; }
.badge-teal  { background: #0f3030; color: #34d399; border: 1px solid #10b98144; }
.badge-amber { background: #2d1f00; color: #fbbf24; border: 1px solid #f59e0b44; }
.badge-gray  { background: #1a1f2e; color: #94a3b8; border: 1px solid #33415544; }

/* ── upload zone ── */
[data-testid="stFileUploader"] {
    border: 2px dashed #1e3a5f !important;
    border-radius: 12px !important;
    background: #0d1520 !important;
    transition: border-color 0.2s !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: #2563eb !important;
}

/* ── buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 0.6rem 2rem !important;
    transition: opacity 0.2s, transform 0.1s !important;
    width: 100%;
}
.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}

/* ── output panels ── */
.output-panel {
    background: #0d1520;
    border: 1px solid #1e2d47;
    border-radius: 12px;
    padding: 20px;
    min-height: 380px;
}
.panel-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #475569;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 6px;
}
.panel-label .dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    display: inline-block;
}
.dot-green  { background: #34d399; }
.dot-blue   { background: #60a5fa; }
.dot-amber  { background: #fbbf24; }

/* ── textarea / code output ── */
.stTextArea textarea {
    background: #060a10 !important;
    color: #7dd3fc !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.82rem !important;
    border: 1px solid #1e2d47 !important;
    border-radius: 8px !important;
    line-height: 1.7 !important;
}

/* ── sliders ── */
[data-testid="stSlider"] {
    padding: 0 !important;
}
[data-testid="stSlider"] > div > div > div {
    background: #2563eb !important;
}

/* ── metrics ── */
[data-testid="stMetric"] {
    background: #0d1520;
    border: 1px solid #1e2d47;
    border-radius: 10px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"] {
    color: #475569 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.72rem !important;
}
[data-testid="stMetricValue"] {
    color: #60a5fa !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
}

/* ── tabs ── */
[data-testid="stTabs"] [role="tab"] {
    font-family: 'DM Mono', monospace;
    font-size: 0.8rem;
    color: #475569;
    border-bottom: 2px solid transparent;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: #60a5fa !important;
    border-bottom: 2px solid #2563eb !important;
}

/* ── info / warning boxes ── */
.stAlert {
    border-radius: 10px !important;
    background: #0d1520 !important;
    border: 1px solid #1e2d47 !important;
    color: #94a3b8 !important;
}

/* ── spinner ── */
.stSpinner > div {
    border-top-color: #2563eb !important;
}

/* ── selectbox / number input ── */
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] > div > div {
    background: #0d1520 !important;
    border-color: #1e2d47 !important;
    color: #c8d0e0 !important;
    border-radius: 8px !important;
}

/* ── divider ── */
hr { border-color: #1e2535 !important; }

/* ── hide streamlit branding ── */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────
BASE_MODEL_ID   = "Qwen/Qwen2-VL-2B-Instruct"
ADAPTER_DIR     = "./qwen2vl-qlora-nougat/final_adapter"

SYSTEM_PROMPT = (
    "You are an expert document parser. "
    "Given an image of a document page, extract and reproduce its content "
    "as clean, well-structured Markdown. "
    "Preserve headings, lists, tables, equations, and code blocks. "
    "Output ONLY the Markdown text, nothing else."
)

INSTRUCTION_VARIANTS = {
    "Standard": (
        "Convert this document image into structured Markdown. "
        "Extract all text, headings, lists, tables, and mathematical "
        "expressions accurately. Output only the Markdown."
    ),
    "Detailed": (
        "Carefully analyze this document image and produce a complete, "
        "well-formatted Markdown representation. Preserve all structural "
        "elements: section headings (use #/##/###), bullet lists, numbered "
        "lists, tables (pipe syntax), code blocks (triple backticks), "
        "bold/italic emphasis, and LaTeX math ($$...$$). Output only Markdown."
    ),
    "Concise": (
        "Extract the text from this document image as Markdown. "
        "Focus on structure and accuracy. Output only Markdown."
    ),
}


# ─────────────────────────────────────────
#  MODEL LOADING  (cached across reruns)
# ─────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model_and_processor(adapter_dir: str):
    from transformers import AutoProcessor, AutoModelForVision2Seq, BitsAndBytesConfig
    from peft import PeftModel

    processor = AutoProcessor.from_pretrained(
        BASE_MODEL_ID,
        trust_remote_code=True,
        min_pixels=256 * 28 * 28,
        max_pixels=1280 * 28 * 28,
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForVision2Seq.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    adapter_loaded = False
    if Path(adapter_dir).exists():
        try:
            model = PeftModel.from_pretrained(model, adapter_dir)
            model = model.merge_and_unload()
            adapter_loaded = True
        except Exception:
            pass

    model.eval()
    return model, processor, adapter_loaded


# ─────────────────────────────────────────
#  INFERENCE
# ─────────────────────────────────────────
@torch.inference_mode()
def generate_markdown(image_path: str, model, processor,
                      instruction: str,
                      max_new_tokens: int = 512,
                      temperature: float = 0.1,
                      top_p: float = 0.9,
                      repetition_penalty: float = 1.05) -> str:
    from qwen_vl_utils import process_vision_info

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": instruction},
            ],
        },
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        return_tensors="pt",
    ).to(model.device)

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature if temperature > 0 else None,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        do_sample=temperature > 0,
        pad_token_id=processor.tokenizer.pad_token_id,
    )

    new_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(
        new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )[0].strip()


# ─────────────────────────────────────────
#  HERO HEADER
# ─────────────────────────────────────────
st.markdown("""
<div class="hero-wrap">
  <p class="hero-title">🧠 Document → Markdown</p>
  <p class="hero-sub">Vision Language Model · QLoRA Fine-Tuned · Nougat Dataset</p>
  <div class="badge-row">
    <span class="badge badge-blue">Qwen2-VL-2B-Instruct</span>
    <span class="badge badge-teal">4-bit NF4 · LoRA r=16</span>
    <span class="badge badge-amber">GPU Accelerated</span>
    <span class="badge badge-gray">Document Understanding</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    st.markdown("### Model")
    adapter_dir_input = st.text_input(
        "LoRA Adapter Path",
        value=ADAPTER_DIR,
        help="Path to your fine-tuned LoRA adapter folder"
    )

    load_btn = st.button("🔄 Load / Reload Model", use_container_width=True)

    st.markdown("---")
    st.markdown("### Generation")

    prompt_style = st.selectbox(
        "Prompt Style",
        options=list(INSTRUCTION_VARIANTS.keys()),
        index=0,
        help="Different instruction phrasings for the model"
    )

    max_tokens = st.slider("Max New Tokens", 64, 1024, 512, 32)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05,
                             help="0 = greedy, higher = more creative")
    top_p       = st.slider("Top-p", 0.5, 1.0, 0.9, 0.05)
    rep_penalty = st.slider("Repetition Penalty", 1.0, 1.3, 1.05, 0.01)

    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
<div style="font-size:0.78rem;color:#475569;line-height:1.7;font-family:'DM Mono',monospace">
Fine-tuned on the <b style="color:#60a5fa">Nougat</b> dataset for structured document understanding.<br><br>
<b style="color:#60a5fa">Architecture:</b> Qwen2-VL-2B<br>
<b style="color:#60a5fa">Quantization:</b> BnB 4-bit NF4<br>
<b style="color:#60a5fa">LoRA rank:</b> 16, α=32<br>
<b style="color:#60a5fa">Epochs:</b> 3<br>
<b style="color:#60a5fa">Trainable params:</b> ~0.5%
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  MODEL STATE
# ─────────────────────────────────────────
if "model" not in st.session_state:
    st.session_state.model = None
    st.session_state.processor = None
    st.session_state.adapter_loaded = False
    st.session_state.model_ready = False

if load_btn or not st.session_state.model_ready:
    with st.spinner("⏳ Loading model... this takes 1-2 min on first run"):
        try:
            m, p, al = load_model_and_processor(adapter_dir_input)
            st.session_state.model          = m
            st.session_state.processor      = p
            st.session_state.adapter_loaded = al
            st.session_state.model_ready    = True
        except Exception as e:
            st.error(f"❌ Failed to load model: {e}")

# Model status strip
if st.session_state.model_ready:
    status_color = "#34d399" if st.session_state.adapter_loaded else "#fbbf24"
    status_label = "Fine-tuned adapter loaded" if st.session_state.adapter_loaded else "Base model (zero-shot)"
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:8px;'
        f'background:#0d1520;border:1px solid #1e2d47;border-radius:8px;'
        f'padding:8px 16px;margin-bottom:20px;font-size:0.8rem;font-family:\'DM Mono\',monospace;">'
        f'<span style="color:{status_color}">●</span>'
        f'<span style="color:#94a3b8">Model ready · {status_label}</span>'
        f'<span style="margin-left:auto;color:#334155">GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}</span>'
        f'</div>',
        unsafe_allow_html=True
    )


# ─────────────────────────────────────────
#  MAIN LAYOUT
# ─────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown('<div class="panel-label"><span class="dot dot-blue"></span>INPUT DOCUMENT</div>',
                unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop a document image here",
        type=["png", "jpg", "jpeg", "tiff", "bmp", "webp"],
        label_visibility="collapsed"
    )

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, use_container_width=True,
                 caption=f"📄 {uploaded.name}  ·  {img.width}×{img.height}px")

        w, h   = img.size
        aspect = f"{w/h:.2f}"
        c1, c2, c3 = st.columns(3)
        c1.metric("Width",  f"{w}px")
        c2.metric("Height", f"{h}px")
        c3.metric("Aspect", aspect)

        st.markdown("<br>", unsafe_allow_html=True)

        generate_btn = st.button(
            "🔮  Generate Markdown",
            disabled=not st.session_state.model_ready,
            use_container_width=True,
        )
    else:
        st.markdown("""
        <div style="background:#0d1520;border:1px dashed #1e2d47;border-radius:10px;
                    padding:60px 20px;text-align:center;color:#334155;
                    font-family:'DM Mono',monospace;font-size:0.85rem;margin-top:8px;">
          <div style="font-size:2.5rem;margin-bottom:12px;">📄</div>
          Upload a document image<br>to get started
        </div>
        """, unsafe_allow_html=True)
        generate_btn = False


# ─────────────────────────────────────────
#  GENERATION & RIGHT PANEL
# ─────────────────────────────────────────
with col_right:
    st.markdown('<div class="panel-label"><span class="dot dot-green"></span>GENERATED MARKDOWN</div>',
                unsafe_allow_html=True)

    # Trigger generation
    if generate_btn and uploaded and st.session_state.model_ready:
        instruction = INSTRUCTION_VARIANTS[prompt_style]

        with tempfile.NamedTemporaryFile(suffix=f".{uploaded.name.split('.')[-1]}",
                                         delete=False) as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = tmp.name

        with st.spinner("🔮 Generating Markdown..."):
            try:
                result = generate_markdown(
                    tmp_path,
                    st.session_state.model,
                    st.session_state.processor,
                    instruction=instruction,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=rep_penalty,
                )
                st.session_state.last_result   = result
                st.session_state.last_filename = uploaded.name
                os.unlink(tmp_path)
            except Exception as e:
                st.error(f"⚠️ Generation failed: {e}")
                os.unlink(tmp_path)

    # Display result
    if "last_result" in st.session_state and st.session_state.last_result:
        result = st.session_state.last_result

        tab_raw, tab_render, tab_diff = st.tabs(
            ["📝 Raw Markdown", "🖥️ Rendered", "📊 Stats"]
        )

        with tab_raw:
            st.code(result, language="markdown")
            st.download_button(
                label="⬇️  Download .md",
                data=result,
                file_name=f"{Path(st.session_state.last_filename).stem}_output.md",
                mime="text/markdown",
                use_container_width=True,
            )

        with tab_render:
            st.markdown(result)

        with tab_diff:
            words    = len(result.split())
            chars    = len(result)
            lines    = result.count("\n") + 1
            headings = result.count("\n#")
            tables   = result.count("|---|")
            code_blk = result.count("```")

            r1, r2, r3 = st.columns(3)
            r1.metric("Words",    words)
            r2.metric("Chars",    chars)
            r3.metric("Lines",    lines)

            r4, r5, r6 = st.columns(3)
            r4.metric("Headings", headings)
            r5.metric("Tables",   tables)
            r6.metric("Code blocks", code_blk // 2)

            st.markdown("---")
            st.markdown("**Prompt style used:**")
            st.code(INSTRUCTION_VARIANTS[prompt_style], language="text")

    else:
        st.markdown("""
        <div style="background:#0d1520;border:1px dashed #1e2d47;border-radius:10px;
                    padding:60px 20px;text-align:center;color:#334155;
                    font-family:'DM Mono',monospace;font-size:0.85rem;min-height:380px;
                    display:flex;align-items:center;justify-content:center;">
          <div>
            <div style="font-size:2.5rem;margin-bottom:12px;">✨</div>
            Markdown output will appear here<br>after generation
          </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────
#  HISTORY SECTION
# ─────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# Save to history on successful generation
if generate_btn and "last_result" in st.session_state:
    entry = {
        "filename": st.session_state.get("last_filename", "unknown"),
        "prompt_style": prompt_style,
        "word_count": len(st.session_state.last_result.split()),
        "preview": st.session_state.last_result[:120] + "...",
    }
    # Avoid duplicate consecutive entries
    if not st.session_state.history or st.session_state.history[-1]["preview"] != entry["preview"]:
        st.session_state.history.insert(0, entry)
        st.session_state.history = st.session_state.history[:5]  # keep last 5

if st.session_state.history:
    st.markdown("---")
    st.markdown("### 🕓 Recent Generations")

    for i, h in enumerate(st.session_state.history):
        with st.expander(
            f"📄 {h['filename']}  ·  {h['word_count']} words  ·  [{h['prompt_style']}]",
            expanded=(i == 0)
        ):
            st.code(h["preview"], language="markdown")


# ─────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#1e2d47;font-size:0.75rem;
            font-family:'DM Mono',monospace;padding:8px 0 20px;">
  VLM Document Parser · Qwen2-VL-2B-Instruct · QLoRA (rank 16) · Nougat Dataset
</div>
""", unsafe_allow_html=True)