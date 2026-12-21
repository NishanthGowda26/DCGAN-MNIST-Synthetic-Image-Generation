import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import base64
import io
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Digit Atelier | DCGAN Studio",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

LATENT_DIM = 100
BATCH_SIZE = 128
MODEL_PATH = Path("dcgan_generator.keras")
CLASSIFIER_PATH = Path("mnist_classifier.keras")

tf.random.set_seed(42)
np.random.seed(42)

# Design tokens (also used by matplotlib)
INK = "#0f1226"
PANEL = "#171b36"
PANEL_2 = "#1d2242"
LINE = "#2d3463"
CHALK = "#f3efe4"
MUTED = "#9aa3cc"
PEN = "#6c8cff"
MARKER = "#ffb454"

# =========================================================
# STYLE
# =========================================================

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700;9..144,800&family=DM+Sans:wght@400;500;600;700&display=swap');

:root {{
    --ink: {INK};
    --panel: {PANEL};
    --panel-2: {PANEL_2};
    --line: {LINE};
    --chalk: {CHALK};
    --muted: {MUTED};
    --pen: {PEN};
    --marker: {MARKER};
}}

html, body, [class*="css"] {{
    font-family: 'DM Sans', sans-serif;
}}

.stApp {{
    background:
        radial-gradient(900px 500px at 85% -10%, #2a2f6a55, transparent 60%),
        radial-gradient(700px 400px at -5% 30%, #3a2a5a33, transparent 60%),
        var(--ink);
    color: var(--chalk);
}}

header[data-testid="stHeader"] {{ background: transparent; }}
footer, #MainMenu {{ visibility: hidden; }}

.block-container {{ padding-top: 2.2rem; max-width: 1200px; }}

[data-testid="stSidebar"] {{
    background: #12152d;
    border-right: 1px solid var(--line);
}}

h1, h2, h3, h4 {{
    font-family: 'Fraunces', serif !important;
    color: var(--chalk) !important;
    letter-spacing: -0.01em;
}}
p, label, li, .stMarkdown {{ color: #c9cfe8; }}

/* ---------- Hero ---------- */
.hero {{
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 36px;
    align-items: center;
    padding: 44px 48px;
    border: 1px solid var(--line);
    border-radius: 28px;
    background: linear-gradient(160deg, #1b2048, #141831 70%);
    margin-bottom: 26px;
}}
.hero h1 {{
    font-size: clamp(38px, 5vw, 64px);
    line-height: 1.04;
    margin: 0 0 16px;
    font-weight: 800 !important;
}}
.hero p {{
    font-size: 17px;
    line-height: 1.7;
    max-width: 520px;
    color: #b9c1e3;
    margin: 0;
}}
.hero-status {{
    display: inline-flex;
    align-items: center;
    gap: 9px;
    margin-top: 22px;
    padding: 8px 15px;
    border-radius: 999px;
    border: 1px solid var(--line);
    background: #ffffff0a;
    font-size: 14px;
    color: var(--chalk);
}}
.dot {{ width: 9px; height: 9px; border-radius: 50%; background: var(--marker); }}
.dot.ready {{ background: #5ee0a0; box-shadow: 0 0 10px #5ee0a0aa; }}

.hero-strip {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 10px;
}}
.hero-strip div.tile {{
    aspect-ratio: 1;
    border-radius: 14px;
    background: #05060f;
    border: 1px solid var(--line);
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
}}
.hero-strip img {{ width: 100%; height: 100%; image-rendering: auto; }}
.hero-strip .numeral {{
    font-family: 'Fraunces', serif;
    font-size: 44px;
    font-weight: 700;
    color: var(--chalk);
}}

@media (max-width: 820px) {{
    .hero {{ grid-template-columns: 1fr; padding: 30px 24px; }}
}}

/* ---------- Stat tiles ---------- */
.stat {{
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 20px 22px;
    height: 100%;
}}
.stat .label {{ color: var(--muted); font-size: 14px; }}
.stat .value {{
    font-family: 'Fraunces', serif;
    font-size: 30px;
    font-weight: 700;
    color: var(--chalk);
    margin-top: 4px;
}}
.stat .sub {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}

/* ---------- Panels ---------- */
.panel {{
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 24px 26px;
    margin-bottom: 16px;
}}
.panel h3 {{ margin-top: 0; font-size: 22px; }}
.panel p {{ line-height: 1.7; margin-bottom: 0; }}

/* ---------- Digit cards ---------- */
.digit-card {{
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 10px;
    margin-bottom: 14px;
    text-align: center;
    transition: border-color .15s ease, transform .15s ease;
}}
.digit-card:hover {{ border-color: var(--pen); transform: translateY(-2px); }}
.digit-card img {{
    width: 100%;
    border-radius: 10px;
    background: #05060f;
    display: block;
}}
.digit-number {{
    font-family: 'Fraunces', serif;
    font-size: 26px;
    font-weight: 700;
    color: var(--chalk);
    margin-top: 8px;
    line-height: 1;
}}
.conf-track {{
    height: 5px;
    border-radius: 5px;
    background: #ffffff14;
    margin: 9px 6px 5px;
    overflow: hidden;
}}
.conf-fill {{ height: 100%; border-radius: 5px; background: var(--pen); }}
.conf-fill.low {{ background: var(--marker); }}
.digit-confidence {{ color: var(--muted); font-size: 12px; }}

/* ---------- Controls ---------- */
div.stButton > button, .stDownloadButton button {{
    border-radius: 12px;
    min-height: 46px;
    font-weight: 600;
    border: 1px solid var(--line);
    background: var(--panel-2);
    color: var(--chalk);
    transition: border-color .15s ease, background .15s ease;
}}
div.stButton > button:hover, .stDownloadButton button:hover {{
    border-color: var(--pen);
    color: #fff;
}}
div.stButton > button[kind="primary"] {{
    background: linear-gradient(100deg, #5a79f0, #7a62e8);
    border: 0;
    color: #fff;
}}
div.stButton > button[kind="primary"]:hover {{
    filter: brightness(1.08);
    box-shadow: 0 6px 24px #5a79f055;
}}
button:focus-visible {{ outline: 2px solid var(--marker) !important; outline-offset: 2px; }}

div[data-baseweb="tab-list"] {{
    gap: 6px;
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 6px;
}}
div[data-baseweb="tab"] {{ border-radius: 10px; padding: 8px 16px; }}
div[data-baseweb="tab-highlight"] {{ background: var(--pen); height: 3px; border-radius: 3px; }}

[data-testid="stMetric"] {{
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 16px 18px;
}}
[data-testid="stMetricLabel"] p {{ color: var(--muted); }}

@media (prefers-reduced-motion: reduce) {{
    * {{ transition: none !important; }}
}}
</style>
""",
    unsafe_allow_html=True,
)

# =========================================================
# IMAGE HELPERS
# =========================================================


def to_uint8(images):
    """Convert generator output in [-1, 1] with shape (N, 28, 28, 1) to uint8 (N, 28, 28)."""
    return np.clip((images[:, :, :, 0] + 1) * 127.5, 0, 255).astype("uint8")


def png_bytes(pil_image):
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return buf.getvalue()


def array_to_data_uri(arr, scale=6):
    img = Image.fromarray(arr, mode="L").resize(
        (arr.shape[1] * scale, arr.shape[0] * scale), Image.BICUBIC
    )
    return "data:image/png;base64," + base64.b64encode(png_bytes(img)).decode()


def make_grid(images, cols=5, scale=4, pad=6):
    """Return a PIL image containing a grid of generated digits."""
    arr = to_uint8(images)
    n = len(arr)
    rows = int(np.ceil(n / cols))
    size = 28 * scale
    grid = Image.new(
        "L", (cols * size + (cols + 1) * pad, rows * size + (rows + 1) * pad), 12
    )
    for i, a in enumerate(arr):
        tile = Image.fromarray(a, mode="L").resize((size, size), Image.BICUBIC)
        r, c = divmod(i, cols)
        grid.paste(tile, (pad + c * (size + pad), pad + r * (size + pad)))
    return grid


def show_image(container, image, **kwargs):
    """Streamlit renamed image width options between versions; support both."""
    try:
        container.image(image, use_container_width=True, **kwargs)
    except TypeError:
        container.image(image, use_column_width=True, **kwargs)


# =========================================================
# DATA
# =========================================================


@st.cache_resource(show_spinner=False)
def load_mnist():
    (x_train, _), (_, _) = tf.keras.datasets.mnist.load_data()
    x_train = (x_train.astype("float32") - 127.5) / 127.5
    x_train = np.expand_dims(x_train, -1)

    dataset = tf.data.Dataset.from_tensor_slices(x_train)
    dataset = (
        dataset.shuffle(60000, seed=42)
        .batch(BATCH_SIZE, drop_remainder=True)
        .repeat()
        .prefetch(tf.data.AUTOTUNE)
    )
    return dataset


# =========================================================
# MODELS
# =========================================================


def build_generator():
    model = tf.keras.Sequential(name="Generator")
    model.add(tf.keras.layers.Input(shape=(LATENT_DIM,)))
    model.add(tf.keras.layers.Dense(7 * 7 * 256, use_bias=False))
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.LeakyReLU(negative_slope=0.2))
    model.add(tf.keras.layers.Reshape((7, 7, 256)))

    model.add(
        tf.keras.layers.Conv2DTranspose(
            128, 5, strides=1, padding="same", use_bias=False
        )
    )
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.LeakyReLU(negative_slope=0.2))

    model.add(
        tf.keras.layers.Conv2DTranspose(
            64, 5, strides=2, padding="same", use_bias=False
        )
    )
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.LeakyReLU(negative_slope=0.2))

    model.add(
        tf.keras.layers.Conv2DTranspose(
            1, 5, strides=2, padding="same", activation="tanh"
        )
    )
    return model


def build_discriminator():
    model = tf.keras.Sequential(name="Discriminator")
    model.add(tf.keras.layers.Input(shape=(28, 28, 1)))
    model.add(tf.keras.layers.Conv2D(64, 5, strides=2, padding="same"))
    model.add(tf.keras.layers.LeakyReLU(negative_slope=0.2))
    model.add(tf.keras.layers.Dropout(0.3))
    model.add(tf.keras.layers.Conv2D(128, 5, strides=2, padding="same"))
    model.add(tf.keras.layers.LeakyReLU(negative_slope=0.2))
    model.add(tf.keras.layers.Dropout(0.3))
    model.add(tf.keras.layers.Flatten())
    model.add(tf.keras.layers.Dense(1))
    return model


@st.cache_resource(show_spinner=False)
def load_classifier():
    """Small CNN used only to read the generated digits. Trained once, then saved."""
    if CLASSIFIER_PATH.exists():
        try:
            return tf.keras.models.load_model(CLASSIFIER_PATH)
        except Exception:
            pass

    (x_train, y_train), _ = tf.keras.datasets.mnist.load_data()
    x_train = np.expand_dims(x_train.astype("float32") / 255.0, -1)

    classifier = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )
    classifier.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    classifier.fit(x_train, y_train, epochs=3, batch_size=128, verbose=0)

    try:
        classifier.save(CLASSIFIER_PATH)
    except Exception:
        pass
    return classifier


def classify_images(images, classifier):
    images = np.clip((images + 1) / 2, 0, 1)
    predictions = classifier.predict(images, verbose=0)
    return np.argmax(predictions, axis=1), np.max(predictions, axis=1) * 100


def get_classifier():
    if "classifier" not in st.session_state:
        with st.spinner("Preparing the digit reader (first time only)..."):
            st.session_state["classifier"] = load_classifier()
    return st.session_state["classifier"]


# =========================================================
# GALLERY
# =========================================================


def display_gallery(images, labels=None, confidence=None, cols=5, title=None, caption=None):
    if title:
        st.markdown(f"### {title}")
    if caption:
        st.caption(caption)

    arr = to_uint8(images)
    columns = st.columns(cols)

    for i, a in enumerate(arr):
        with columns[i % cols]:
            if labels is not None:
                head = f'<div class="digit-number">{int(labels[i])}</div>'
            else:
                head = f'<div class="digit-number">#{i + 1}</div>'

            conf_html = ""
            if confidence is not None:
                c = float(confidence[i])
                cls = "conf-fill" if c >= 80 else "conf-fill low"
                conf_html = (
                    f'<div class="conf-track"><div class="{cls}" style="width:{c:.0f}%"></div></div>'
                    f'<div class="digit-confidence">{c:.1f}% sure</div>'
                )

            st.markdown(
                f"""
                <div class="digit-card">
                    <img src="{array_to_data_uri(a)}" alt="Generated digit"/>
                    {head}
                    {conf_html}
                </div>
                """,
                unsafe_allow_html=True,
            )


# =========================================================
# TRAINING
# =========================================================


def train_dcgan(epochs, batches, progress, status, preview):
    dataset_iter = iter(load_mnist())

    generator = build_generator()
    discriminator = build_discriminator()

    cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    gen_optimizer = tf.keras.optimizers.Adam(1e-4, beta_1=0.5)
    disc_optimizer = tf.keras.optimizers.Adam(1e-4, beta_1=0.5)

    @tf.function
    def train_step(real_images):
        noise = tf.random.normal([BATCH_SIZE, LATENT_DIM])

        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            fake_images = generator(noise, training=True)

            real_output = discriminator(real_images, training=True)
            fake_output = discriminator(fake_images, training=True)

            gen_loss = cross_entropy(tf.ones_like(fake_output), fake_output)
            real_loss = cross_entropy(tf.ones_like(real_output), real_output)
            fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)
            disc_loss = real_loss + fake_loss

        gen_grads = gen_tape.gradient(gen_loss, generator.trainable_variables)
        disc_grads = disc_tape.gradient(disc_loss, discriminator.trainable_variables)

        gen_optimizer.apply_gradients(zip(gen_grads, generator.trainable_variables))
        disc_optimizer.apply_gradients(
            zip(disc_grads, discriminator.trainable_variables)
        )
        return gen_loss, disc_loss

    fixed_noise = tf.random.normal([10, LATENT_DIM])

    history = []
    total_steps = epochs * batches
    step = 0

    for epoch in range(epochs):
        gen_losses, disc_losses = [], []

        for batch_index in range(batches):
            real_batch = next(dataset_iter)
            gen_loss, disc_loss = train_step(real_batch)

            gen_losses.append(float(gen_loss))
            disc_losses.append(float(disc_loss))
            step += 1

            progress.progress(step / total_steps)
            status.info(
                f"Epoch {epoch + 1} of {epochs}, batch {batch_index + 1} of {batches}"
            )

        history.append([np.mean(gen_losses), np.mean(disc_losses)])

        samples = generator(fixed_noise, training=False).numpy()
        show_image(
            preview,
            make_grid(samples, cols=5, scale=3),
            caption=f"The same 10 noise vectors after epoch {epoch + 1}",
        )

    return generator, discriminator, history


# =========================================================
# LOAD SAVED GENERATOR
# =========================================================

if "generator" not in st.session_state and MODEL_PATH.exists():
    try:
        st.session_state["generator"] = tf.keras.models.load_model(
            MODEL_PATH, compile=False
        )
    except Exception:
        pass

generator_ready = "generator" in st.session_state

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## ✍️ Digit Atelier")
    st.caption("A DCGAN studio for handwritten digits")
    st.divider()

    st.markdown("### Training settings")
    epochs = st.slider("Epochs", 1, 30, 5, help="One epoch runs the number of batches set below.")
    batches = st.slider("Batches per epoch", 10, 200, 30, step=10)
    st.caption(f"{epochs * batches:,} training steps in total")

    st.divider()
    st.markdown("### The three networks")
    st.write("**Generator**")
    st.caption("Turns random noise into a digit image.")
    st.write("**Discriminator**")
    st.caption("Judges whether an image is real or generated.")
    st.write("**Digit reader**")
    st.caption("A CNN that guesses which digit was generated.")

    st.divider()
    if generator_ready:
        st.success("Generator ready")
    else:
        st.warning("No generator yet. Train one in the Training tab.")

# =========================================================
# HERO
# =========================================================

if generator_ready:
    preview_noise = tf.random.normal([5, LATENT_DIM], seed=7)
    preview_imgs = to_uint8(
        st.session_state["generator"](preview_noise, training=False).numpy()
    )
    strip = "".join(
        f'<div class="tile"><img src="{array_to_data_uri(a, 5)}" alt="Generated digit"/></div>'
        for a in preview_imgs
    )
    status_html = '<span class="dot ready"></span>Generator trained and ready'
else:
    strip = "".join(f'<div class="tile"><span class="numeral">{d}</span></div>' for d in range(5))
    status_html = '<span class="dot"></span>Waiting for your first training run'

st.markdown(
    f"""
<div class="hero">
    <div>
        <h1>Teach a network to write numbers.</h1>
        <p>
            Train a Deep Convolutional GAN on 60,000 handwritten MNIST digits,
            then draw new ones from pure noise and see how well a second network can read them.
        </p>
        <div class="hero-status">{status_html}</div>
    </div>
    <div class="hero-strip">{strip}</div>
</div>
""",
    unsafe_allow_html=True,
)

# =========================================================
# STATS
# =========================================================

s1, s2, s3, s4 = st.columns(4)
stats = [
    ("Dataset", "MNIST", "60,000 training images"),
    ("Image size", "28 × 28", "Grayscale"),
    ("Noise vector", f"{LATENT_DIM}", "Numbers fed to the generator"),
    (
        "Steps this session",
        f"{st.session_state.get('total_batches', 0):,}",
        "Batches trained since opening",
    ),
]
for col, (label, value, sub) in zip((s1, s2, s3, s4), stats):
    with col:
        st.markdown(
            f"""
            <div class="stat">
                <div class="label">{label}</div>
                <div class="value">{value}</div>
                <div class="sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")

# =========================================================
# TABS
# =========================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Overview", "Training", "Gallery", "Digit Lab", "Analytics", "About"]
)

# ---------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------

with tab1:
    st.markdown("## How it works")

    st.markdown(
        """
        <div class="panel">
            <h3>Two networks, one contest</h3>
            <p>
                The generator tries to fool the discriminator with fake digits.
                The discriminator tries to catch it. Each round, both get better,
                until the fakes look like real handwriting.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="panel">
                <h3>Generator</h3>
                <p>Takes 100 random numbers and upsamples them through
                transposed convolutions into a 28 × 28 image.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="panel">
                <h3>Discriminator</h3>
                <p>Looks at an image and scores it as real MNIST or generated,
                using two convolution layers with dropout.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if generator_ready:
        st.success("Your generator is ready. Open Gallery to create digits or Digit Lab to explore.")
    else:
        st.info("Open the Training tab and start your first run.")

# ---------------------------------------------------------
# TRAINING
# ---------------------------------------------------------

with tab2:
    st.markdown("## Training")
    st.write("Train a new generator and discriminator from scratch on MNIST.")
    st.warning(
        "Each run starts from random weights and replaces the saved generator. "
        "Training on a CPU can be slow, so start with the default settings."
    )

    if st.button("Start training", type="primary", use_container_width=True):
        progress = st.progress(0.0)
        status = st.empty()
        preview = st.empty()
        start_time = time.time()

        try:
            generator, discriminator, history = train_dcgan(
                epochs, batches, progress, status, preview
            )

            st.session_state["generator"] = generator
            st.session_state["discriminator"] = discriminator
            st.session_state["history"] = history
            st.session_state["total_batches"] = epochs * batches
            st.session_state["training_time"] = time.time() - start_time

            generator.save(MODEL_PATH)
            status.success(
                f"Training finished in {time.time() - start_time:.1f} seconds. "
                "Generator saved to dcgan_generator.keras."
            )
            st.balloons()

            classifier = get_classifier()
            samples = generator(tf.random.normal([25, LATENT_DIM]), training=False).numpy()
            labels, confidence = classify_images(samples, classifier)
            st.session_state["gallery_images"] = samples
            st.session_state["gallery_labels"] = labels
            st.session_state["gallery_confidence"] = confidence

            st.info("Open the Gallery tab to see your first 25 digits.")

        except Exception as error:
            status.error("Training stopped because of an error.")
            st.exception(error)

    if "training_time" in st.session_state:
        st.metric("Last training time", f"{st.session_state['training_time']:.1f} s")

# ---------------------------------------------------------
# GALLERY
# ---------------------------------------------------------

with tab3:
    st.markdown("## Gallery")
    st.write("Draw new digits from random noise.")

    count = st.select_slider("Number of digits", options=[5, 10, 15, 20, 25, 50], value=25)

    if st.button("Generate digits", type="primary", use_container_width=True, key="gen_btn"):
        if not generator_ready:
            st.warning("Train a generator first, or place dcgan_generator.keras next to app.py.")
        else:
            noise = tf.random.normal([count, LATENT_DIM])
            generated = st.session_state["generator"](noise, training=False).numpy()
            labels, confidence = classify_images(generated, get_classifier())

            st.session_state["gallery_images"] = generated
            st.session_state["gallery_labels"] = labels
            st.session_state["gallery_confidence"] = confidence

    if "gallery_images" in st.session_state:
        images = st.session_state["gallery_images"]
        labels = st.session_state.get("gallery_labels")
        confidence = st.session_state.get("gallery_confidence")

        display_gallery(
            images,
            labels,
            confidence,
            cols=5,
            caption="The number is the reader's best guess. The bar shows how sure it is.",
        )

        if labels is not None:
            st.markdown("### Digit mix")
            counts = np.bincount(labels, minlength=10)
            fig, ax = plt.subplots(figsize=(8, 2.4))
            fig.patch.set_alpha(0)
            ax.set_facecolor(PANEL)
            ax.bar(range(10), counts, color=PEN, width=0.65)
            ax.set_xticks(range(10))
            ax.tick_params(colors=MUTED)
            for spine in ax.spines.values():
                spine.set_color(LINE)
            ax.set_ylabel("Count", color=MUTED)
            st.pyplot(fig)
            plt.close(fig)

        st.divider()
        d1, d2 = st.columns(2)

        with d1:
            st.download_button(
                "Download as PNG grid",
                data=png_bytes(make_grid(images, cols=5, scale=6)),
                file_name="digit_atelier_grid.png",
                mime="image/png",
                use_container_width=True,
            )
        with d2:
            buffer = io.BytesIO()
            np.savez_compressed(
                buffer,
                images=images,
                predicted_labels=labels if labels is not None else np.array([]),
                confidence=confidence if confidence is not None else np.array([]),
            )
            st.download_button(
                "Download raw data (.npz)",
                data=buffer.getvalue(),
                file_name="digit_atelier_generated_digits.npz",
                mime="application/octet-stream",
                use_container_width=True,
            )

# ---------------------------------------------------------
# DIGIT LAB
# ---------------------------------------------------------

with tab4:
    st.markdown("## Digit Lab")
    st.write("Explore what the generator learned.")

    if not generator_ready:
        st.info("Train or load a generator to use the lab.")
    else:
        gen = st.session_state["generator"]

        st.markdown("### Morph between two digits")
        st.caption("Each seed picks a noise vector. The strip blends smoothly from the first to the second.")

        m1, m2, m3 = st.columns(3)
        seed_a = m1.number_input("Start seed", 0, 99999, 11)
        seed_b = m2.number_input("End seed", 0, 99999, 42)
        steps = m3.slider("Steps", 5, 15, 10)

        if st.button("Morph", use_container_width=True, key="morph_btn"):
            za = tf.random.stateless_normal([1, LATENT_DIM], seed=[int(seed_a), 0])
            zb = tf.random.stateless_normal([1, LATENT_DIM], seed=[int(seed_b), 0])
            alphas = np.linspace(0, 1, steps, dtype="float32").reshape(-1, 1)
            z = (1 - alphas) * za.numpy() + alphas * zb.numpy()
            morph = gen(tf.constant(z), training=False).numpy()
            labels, confidence = classify_images(morph, get_classifier())
            st.session_state["morph"] = (morph, labels, confidence)

        if "morph" in st.session_state:
            morph, labels, confidence = st.session_state["morph"]
            show_image(st, make_grid(morph, cols=min(len(morph), 8), scale=4))
            st.caption("Reader's guesses: " + "  ".join(str(int(l)) for l in labels))

        st.divider()
        st.markdown("### Ask for a specific digit")
        st.caption(
            "The generator has no controls for which digit it draws, so this tool generates "
            "hundreds of samples and keeps the ones the reader is most sure about."
        )

        f1, f2 = st.columns([1, 2])
        target = f1.selectbox("Digit", list(range(10)), index=7)
        pool = f2.select_slider("Samples to search", [200, 500, 1000, 2000], value=500)

        if st.button("Find digits", use_container_width=True, key="find_btn"):
            with st.spinner("Searching generated samples..."):
                noise = tf.random.normal([pool, LATENT_DIM])
                candidates = gen(noise, training=False).numpy()
                labels, confidence = classify_images(candidates, get_classifier())
                idx = np.where(labels == target)[0]
                idx = idx[np.argsort(-confidence[idx])][:10]
                st.session_state["found"] = (
                    candidates[idx],
                    labels[idx],
                    confidence[idx],
                    target,
                    len(np.where(labels == target)[0]),
                    pool,
                )

        if "found" in st.session_state:
            imgs, lbls, conf, tgt, n_match, n_pool = st.session_state["found"]
            if len(imgs) == 0:
                st.warning(f"No sample was read as {tgt}. Try more samples or train for longer.")
            else:
                display_gallery(
                    imgs,
                    lbls,
                    conf,
                    cols=5,
                    caption=f"{n_match} of {n_pool} samples were read as {tgt}. Showing the most confident.",
                )

# ---------------------------------------------------------
# ANALYTICS
# ---------------------------------------------------------

with tab5:
    st.markdown("## Analytics")

    if "history" not in st.session_state:
        st.info("Train a model in this session to see its loss curves.")
    else:
        history = np.array(st.session_state["history"])

        a1, a2 = st.columns(2)
        a1.metric("Generator loss, last epoch", f"{history[-1, 0]:.4f}")
        a2.metric("Discriminator loss, last epoch", f"{history[-1, 1]:.4f}")

        fig, ax = plt.subplots(figsize=(10, 4.5))
        fig.patch.set_facecolor(INK)
        ax.set_facecolor(PANEL)
        epochs_axis = np.arange(1, len(history) + 1)
        ax.plot(epochs_axis, history[:, 0], label="Generator", color=PEN, marker="o", linewidth=2.2)
        ax.plot(epochs_axis, history[:, 1], label="Discriminator", color=MARKER, marker="s", linewidth=2.2)
        ax.set_xlabel("Epoch", color=MUTED)
        ax.set_ylabel("Loss", color=MUTED)
        ax.tick_params(colors=MUTED)
        ax.grid(True, color=LINE, alpha=0.6)
        for spine in ax.spines.values():
            spine.set_color(LINE)
        legend = ax.legend(facecolor=PANEL_2, edgecolor=LINE)
        for text in legend.get_texts():
            text.set_color(CHALK)
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Loss shows how the two networks competed. It does not measure image quality, "
            "so judge the result by looking at the digits."
        )

# ---------------------------------------------------------
# ABOUT
# ---------------------------------------------------------

with tab6:
    st.markdown("## About this project")

    st.markdown(
        """
        <div class="panel">
            <h3>Synthetic Handwritten Digit Image Generation Using DCGAN</h3>
            <p>Build a deep learning model that learns handwritten digit patterns
            and generates new synthetic images.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Dataset")
        st.write(
            """
            - MNIST, 60,000 training and 10,000 test images
            - 28 × 28 grayscale
            - Ten classes, 0 to 9
            """
        )
        st.markdown("### Technologies")
        st.write(
            """
            - Python, TensorFlow and Keras
            - Deep Convolutional GAN and a CNN reader
            - Streamlit, NumPy, Matplotlib, Pillow
            """
        )
    with c2:
        st.markdown("### Workflow")
        st.markdown(
            """
            1. Load MNIST and scale pixels to the range −1 to 1.
            2. Sample random noise.
            3. The generator turns noise into digits.
            4. The discriminator scores real and generated images.
            5. Both networks improve through adversarial training.
            6. A CNN reads each generated digit.
            """
        )

    st.warning(
        "The reader's guesses are estimates. A high confidence score does not guarantee "
        "that a generated image looks like a clean digit."
    )

# =========================================================
# FOOTER
# =========================================================

st.divider()
st.markdown(
    f"""
<div style="text-align:center; padding:14px 0 24px; color:{MUTED}; font-size:14px;">
    Digit Atelier &nbsp;|&nbsp; Academic project &nbsp;|&nbsp; DCGAN on MNIST
</div>
""",
    unsafe_allow_html=True,
)
