import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import io
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf

# ============================================================
# APP SETTINGS
# ============================================================
st.set_page_config(
    page_title="NEURAL VISION | DCGAN Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

LATENT_DIM = 100
IMAGE_SIZE = 28
BATCH_SIZE = 128
WEIGHTS_PATH = Path("generator.weights.h5")
LEGACY_MODEL_PATH = Path("dcgan_generator.keras")  # Old file is intentionally not loaded.

np.random.seed(42)
tf.random.set_seed(42)

# ============================================================
# VISUAL DESIGN
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root { color-scheme: dark; }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
        background:
          radial-gradient(ellipse at 85% 2%, rgba(87,70,210,.24), transparent 34%),
          radial-gradient(ellipse at 5% 45%, rgba(20,127,180,.12), transparent 33%),
          #080d1b;
        color: #edf2ff;
    }
    [data-testid="stHeader"] { background: rgba(8,13,27,.88); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10182c 0%, #0d1425 100%);
        border-right: 1px solid rgba(137,157,210,.16);
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: #f5f7ff; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: #f5f7ff !important; }
    p, li, label { color: #c2cce3; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1450px; }
    .hero {
        position: relative; overflow: hidden; padding: 42px 42px 38px;
        border-radius: 26px; margin: 4px 0 24px;
        background: linear-gradient(115deg, rgba(36,37,91,.98), rgba(22,48,83,.97) 58%, rgba(16,68,91,.95));
        border: 1px solid rgba(139,154,255,.35);
        box-shadow: 0 24px 70px rgba(0,0,0,.28);
    }
    .hero:after {
        content: '✳'; position: absolute; right: 6%; top: -42px;
        font-size: 240px; line-height: 1; color: rgba(255,255,255,.045);
    }
    .eyebrow {
        display: inline-block; padding: 7px 13px; border-radius: 99px;
        color: #d9d6ff; background: rgba(128,115,255,.16);
        border: 1px solid rgba(180,171,255,.4); font-size: 11px;
        font-weight: 800; letter-spacing: 1.7px;
    }
    .hero h1 {
        font-size: clamp(38px, 5vw, 66px) !important; line-height: 1.02;
        margin: 20px 0 8px !important;
        background: linear-gradient(90deg, #ffffff, #b7b1ff 55%, #80d8ff);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero h2 { font-size: clamp(18px, 2vw, 25px) !important; color: #e0e7ff !important; margin: 0 0 12px !important; }
    .hero p { max-width: 760px; color: #cad5ef; font-size: 15px; line-height: 1.75; margin-bottom: 0; }
    .metric {
        padding: 19px 20px; min-height: 116px; border-radius: 18px;
        background: linear-gradient(145deg, rgba(24,36,65,.96), rgba(15,24,44,.96));
        border: 1px solid rgba(124,148,199,.23);
    }
    .metric-label { color: #92a7d1; font-size: 11px; font-weight: 800; letter-spacing: 1.3px; text-transform: uppercase; }
    .metric-value { color: #fff; font-family: 'Space Grotesk',sans-serif; font-size: 27px; font-weight: 700; margin-top: 8px; }
    .metric-help { color: #8799bd; font-size: 11px; margin-top: 4px; }
    .section-kicker { color: #8ea6e1; text-transform: uppercase; letter-spacing: 1.7px; font-size: 11px; font-weight: 800; }
    .info-panel {
        padding: 21px 23px; border: 1px solid rgba(124,148,199,.22);
        background: rgba(19,29,52,.78); border-radius: 18px; margin: 8px 0 14px;
    }
    .info-panel h3 { margin: 2px 0 8px; }
    .info-panel p { margin-bottom: 0; line-height: 1.65; }
    div.stButton > button, div.stDownloadButton > button {
        border: 1px solid rgba(169,163,255,.48) !important;
        background: linear-gradient(100deg, #6654e8, #287fd5) !important;
        color: white !important; border-radius: 12px !important;
        font-weight: 800 !important; min-height: 45px;
        box-shadow: 0 8px 22px rgba(55,91,205,.18);
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        border-color: #b8d9ff !important; box-shadow: 0 0 22px rgba(104,119,255,.35);
    }
    div[data-baseweb="tab-list"] {
        gap: 8px; background: rgba(17,27,49,.9); padding: 7px;
        border: 1px solid rgba(124,148,199,.2); border-radius: 15px;
    }
    div[data-baseweb="tab"] { border-radius: 10px; }
    div[data-baseweb="tab"] button { color: #afbddc; font-weight: 700; }
    div[data-baseweb="tab"] button[aria-selected="true"] {
        color: white; background: linear-gradient(100deg, #5145bb, #245e9b);
    }
    [data-testid="stMetric"] {
        background: rgba(20,31,55,.85); padding: 14px 16px;
        border: 1px solid rgba(124,148,199,.22); border-radius: 14px;
    }
    [data-testid="stMetricLabel"] { color: #9eb0d4; }
    [data-testid="stMetricValue"] { color: #fff; }
    [data-testid="stImage"] img { border-radius: 12px; }
    .small-note { color: #8ea0c4; font-size: 12px; line-height: 1.6; }
    hr { border-color: rgba(124,148,199,.18); }
    footer, #MainMenu { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# DATA AND MODEL ARCHITECTURE
# ============================================================
@st.cache_resource(show_spinner="Loading MNIST training data...")
def load_mnist_dataset():
    (images, _), (_, _) = tf.keras.datasets.mnist.load_data()
    images = images.astype("float32")
    images = (images - 127.5) / 127.5
    images = images[..., np.newaxis]

    dataset = tf.data.Dataset.from_tensor_slices(images)
    dataset = dataset.shuffle(60000, seed=42, reshuffle_each_iteration=True)
    dataset = dataset.batch(BATCH_SIZE, drop_remainder=True)
    return dataset.prefetch(tf.data.AUTOTUNE)


def build_generator():
    model = tf.keras.Sequential(name="DCGAN_Generator")
    model.add(tf.keras.layers.Input(shape=(LATENT_DIM,), name="latent_input"))
    model.add(tf.keras.layers.Dense(7 * 7 * 256, use_bias=False))
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
    model.add(tf.keras.layers.Reshape((7, 7, 256)))
    model.add(tf.keras.layers.Conv2DTranspose(128, 5, strides=1, padding="same", use_bias=False))
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
    model.add(tf.keras.layers.Conv2DTranspose(64, 5, strides=2, padding="same", use_bias=False))
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
    model.add(tf.keras.layers.Conv2DTranspose(1, 5, strides=2, padding="same", activation="tanh"))
    # Explicitly build the weights before loading/saving them.
    model(tf.zeros((1, LATENT_DIM)), training=False)
    return model


def build_discriminator():
    model = tf.keras.Sequential(name="DCGAN_Discriminator")
    model.add(tf.keras.layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1)))
    model.add(tf.keras.layers.Conv2D(64, 5, strides=2, padding="same"))
    model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
    model.add(tf.keras.layers.Dropout(0.3))
    model.add(tf.keras.layers.Conv2D(128, 5, strides=2, padding="same"))
    model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
    model.add(tf.keras.layers.Dropout(0.3))
    model.add(tf.keras.layers.Flatten())
    model.add(tf.keras.layers.Dense(1))
    return model


@st.cache_resource(show_spinner="Preparing digit recognition model...")
def load_classifier():
    (x_train, y_train), _ = tf.keras.datasets.mnist.load_data()
    x_train = (x_train.astype("float32") / 255.0)[..., np.newaxis]

    classifier = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(10, activation="softmax"),
        ],
        name="MNIST_CNN_Classifier",
    )
    classifier.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    classifier.fit(x_train, y_train, epochs=5, batch_size=128, verbose=0)
    return classifier


def classify_images(images, classifier):
    images_01 = np.clip((images + 1.0) / 2.0, 0.0, 1.0)
    probabilities = classifier.predict(images_01, verbose=0)
    labels = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1) * 100.0
    return labels, confidence, probabilities


def load_saved_generator():
    """Load only the new weights file; intentionally ignore the old .keras file."""
    if not WEIGHTS_PATH.exists():
        return None
    generator = build_generator()
    generator.load_weights(str(WEIGHTS_PATH))
    return generator

# ============================================================
# TRAINING LOOP
# ============================================================
def train_dcgan(epochs, progress, status, preview):
    dataset = load_mnist_dataset()
    generator = build_generator()
    discriminator = build_discriminator()

    bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    gen_optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4, beta_1=0.5)
    disc_optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4, beta_1=0.5)

    @tf.function
    def train_step(real_images):
        noise = tf.random.normal([BATCH_SIZE, LATENT_DIM])
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            fake_images = generator(noise, training=True)
            real_logits = discriminator(real_images, training=True)
            fake_logits = discriminator(fake_images, training=True)

            gen_loss = bce(tf.ones_like(fake_logits), fake_logits)
            real_loss = bce(tf.ones_like(real_logits) * 0.9, real_logits)
            fake_loss = bce(tf.zeros_like(fake_logits), fake_logits)
            disc_loss = real_loss + fake_loss

        gen_grad = gen_tape.gradient(gen_loss, generator.trainable_variables)
        disc_grad = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
        gen_optimizer.apply_gradients(zip(gen_grad, generator.trainable_variables))
        disc_optimizer.apply_gradients(zip(disc_grad, discriminator.trainable_variables))
        return gen_loss, disc_loss

    batches_per_epoch = int(tf.data.experimental.cardinality(dataset).numpy())
    total_steps = epochs * batches_per_epoch
    fixed_noise = tf.random.normal([25, LATENT_DIM])
    history = []
    step = 0

    for epoch in range(epochs):
        gen_losses, disc_losses = [], []
        for batch_number, real_batch in enumerate(dataset):
            gen_loss, disc_loss = train_step(real_batch)
            gen_losses.append(float(gen_loss.numpy()))
            disc_losses.append(float(disc_loss.numpy()))
            step += 1

            if step % 10 == 0 or step == total_steps:
                progress.progress(min(step / total_steps, 1.0))
            if batch_number % 25 == 0 or step == total_steps:
                status.info(
                    f"Epoch {epoch + 1}/{epochs} · Batch {batch_number + 1}/{batches_per_epoch} "
                    f"· {step:,}/{total_steps:,} steps"
                )

        history.append([float(np.mean(gen_losses)), float(np.mean(disc_losses))])
        sample_images = generator(fixed_noise, training=False).numpy()
        preview.image(
            np.clip((sample_images + 1.0) / 2.0, 0.0, 1.0),
            caption=[f"Sample {i + 1}" for i in range(25)],
            clamp=True,
        )

    return generator, discriminator, history, total_steps

# ============================================================
# SESSION INITIALIZATION AND RESTORE
# ============================================================
if "generator" not in st.session_state:
    try:
        restored = load_saved_generator()
        if restored is not None:
            st.session_state.generator = restored
            st.session_state.model_source = "Loaded from generator.weights.h5"
    except Exception as exc:
        st.session_state.model_load_error = str(exc)

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("# 🧠 NEURAL VISION")
    st.caption("GENERATIVE AI · DCGAN LAB")
    st.divider()
    st.markdown("### Training setup")
    epochs = st.slider(
        "Complete training epochs",
        min_value=1,
        max_value=50,
        value=20,
        help="One complete epoch processes the full 60,000-image MNIST training set.",
    )
    st.caption("Each epoch contains approximately 468 batches of 128 images.")
    st.caption(f"Estimated training updates: **{epochs * 468:,}**")
    st.divider()
    st.markdown("### Model details")
    st.write("**Generator:** noise → 28×28 digit")
    st.write("**Discriminator:** real vs. generated")
    st.write("**Classifier:** predicts digit 0–9")
    st.divider()
    st.markdown("### Dataset")
    st.write("MNIST · 60,000 training images")
    st.write("28 × 28 · grayscale · 10 classes")

    if "generator" in st.session_state:
        st.success("Generator ready")
        if st.session_state.get("model_source"):
            st.caption(st.session_state.model_source)
    else:
        st.warning("No compatible trained generator loaded yet")
        if LEGACY_MODEL_PATH.exists():
            st.caption("An older .keras file was found and safely ignored because its weights are incompatible.")

# ============================================================
# HERO AND METRICS
# ============================================================
st.markdown(
    """
    <div class="hero">
      <span class="eyebrow">✦ DEEP LEARNING · GENERATIVE AI</span>
      <h1>NEURAL VISION</h1>
      <h2>Where random noise learns to look like handwriting.</h2>
      <p>Train a Deep Convolutional Generative Adversarial Network on MNIST,
      create synthetic handwritten digits, inspect model predictions and
      explore the training process in one interactive workspace.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
metric_data = [
    ("DATASET", "MNIST", "Handwritten digit collection"),
    ("IMAGE SIZE", "28 × 28", "Grayscale pixels"),
    ("CLASSES", "0 — 9", "Ten digit categories"),
    ("TRAINING UPDATES", f"{st.session_state.get('total_steps', 0):,}", "Completed this session"),
]
for column, (label, value, help_text) in zip([m1, m2, m3, m4], metric_data):
    with column:
        st.markdown(
            f'<div class="metric"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div><div class="metric-help">{help_text}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")
# ============================================================
# MAIN NAVIGATION
# ============================================================
overview_tab, train_tab, gallery_tab, analytics_tab, about_tab = st.tabs(
    ["⌂ Overview", "⚡ Train DCGAN", "✦ Generated Gallery", "◇ Analytics", "ⓘ About"]
)

with overview_tab:
    st.markdown('<div class="section-kicker">Workspace overview</div>', unsafe_allow_html=True)
    st.markdown("## Welcome to your generative AI studio")
    left, right = st.columns(2)
    with left:
        st.markdown(
            '<div class="info-panel"><h3>🧠 Generator</h3>'
            '<p>Receives a 100-dimensional random vector and transforms it into a 28 × 28 synthetic digit.</p></div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            '<div class="info-panel"><h3>🔍 Discriminator</h3>'
            '<p Learns to distinguish real MNIST training images from images produced by the Generator.</p></div>'.replace('<p ', '<p '),
            unsafe_allow_html=True,
        )
    st.markdown("### How the system works")
    st.write("1. MNIST images are normalized to the range −1 to +1.")
    st.write("2. The Generator converts random noise into a synthetic image.")
    st.write("3. The Discriminator evaluates real and generated images.")
    st.write("4. Both networks improve through adversarial training.")
    st.write("5. The gallery displays new samples and a CNN estimates their digit labels.")
    if "generator" in st.session_state:
        st.success("A trained generator is available. Open Generated Gallery to create samples.")
    else:
        st.info("No compatible generator is loaded yet. Open Train DCGAN and start training.")

with train_tab:
    st.markdown('<div class="section-kicker">Model training</div>', unsafe_allow_html=True)
    st.markdown("## Train your DCGAN")
    st.markdown(
        '<div class="info-panel"><h3>Before you start</h3>'
        '<p>Training starts a new model from scratch and processes the complete MNIST training set each epoch. '
        'A longer run generally gives the model more opportunity to learn, but CPU training on a hosted app can be slow.</p></div>',
        unsafe_allow_html=True,
    )
    confirm_training = st.checkbox("I understand this will train a new model and replace the current session model.")
    if st.button("🚀 START TRAINING", type="primary", use_container_width=True, disabled=not confirm_training):
        progress = st.progress(0)
        status = st.empty()
        preview = st.empty()
        started = time.time()
        try:
            generator, discriminator, history, total_steps = train_dcgan(epochs, progress, status, preview)
            generator.save_weights(str(WEIGHTS_PATH))
            st.session_state.generator = generator
            st.session_state.discriminator = discriminator
            st.session_state.history = history
            st.session_state.total_steps = total_steps
            st.session_state.training_seconds = time.time() - started
            st.session_state.model_source = "Trained in this app · weights saved"
            st.session_state.pop("gallery_images", None)
            st.session_state.pop("gallery_labels", None)
            st.session_state.pop("gallery_confidence", None)
            status.success(f"Training complete · {total_steps:,} updates · {st.session_state.training_seconds / 60:.1f} minutes")
            st.balloons()
        except Exception as exc:
            status.error("Training stopped because an error occurred.")
            st.exception(exc)

    if "training_seconds" in st.session_state:
        st.metric("Last training duration", f"{st.session_state.training_seconds / 60:.1f} minutes")
    if "generator" in st.session_state and WEIGHTS_PATH.exists():
        st.download_button(
            "⬇️ DOWNLOAD TRAINED GENERATOR WEIGHTS",
            data=WEIGHTS_PATH.read_bytes(),
            file_name="generator.weights.h5",
            mime="application/octet-stream",
            use_container_width=True,
        )
        st.caption("Download this file and add it beside app.py in your GitHub repository to include the trained model with the deployment.")

with gallery_tab:
    st.markdown('<div class="section-kicker">Synthetic samples</div>', unsafe_allow_html=True)
    st.markdown("## Generated digit gallery")
    st.write("Create new images from fresh random noise using your trained Generator.")
    count = st.select_slider("Number of generated samples", options=[5, 10, 15, 20, 25, 50], value=25)
    if st.button("✨ GENERATE NEW IMAGES", type="primary", use_container_width=True):
        if "generator" not in st.session_state:
            st.warning("Train a DCGAN first. The old incompatible .keras model is not used.")
        else:
            with st.spinner("Generating and classifying images..."):
                noise = tf.random.normal([count, LATENT_DIM])
                generated = st.session_state.generator(noise, training=False).numpy()
                classifier = load_classifier()
                labels, confidence, probabilities = classify_images(generated, classifier)
                st.session_state.gallery_images = generated
                st.session_state.gallery_labels = labels
                st.session_state.gallery_confidence = confidence
                st.session_state.gallery_probabilities = probabilities

    if "gallery_images" in st.session_state:
        images = st.session_state.gallery_images
        labels = st.session_state.get("gallery_labels")
        confidences = st.session_state.get("gallery_confidence")
        st.caption("The label and confidence are predictions from a separate CNN classifier, not ground-truth labels.")
        grid = st.columns(5)
        for index, sample in enumerate(images):
            with grid[index % 5]:
                digit_img = np.clip((sample[:, :, 0] + 1.0) * 127.5, 0, 255).astype("uint8")
                with st.container(border=True):
                    st.image(digit_img, use_container_width=True, clamp=True)
                    if labels is not None:
                        st.markdown(f"**Predicted digit: {int(labels[index])}**")
                    else:
                        st.markdown(f"**Sample {index + 1}**")
                    if confidences is not None:
                        st.caption(f"Classifier confidence: {confidences[index]:.1f}%")

        st.divider()
        output = io.BytesIO()
        np.savez_compressed(
            output,
            images=images,
            predicted_labels=labels if labels is not None else np.array([]),
            confidence=confidences if confidences is not None else np.array([]),
        )
        st.download_button(
            "⬇️ DOWNLOAD GENERATED SAMPLES (.NPZ)",
            data=output.getvalue(),
            file_name="neural_vision_generated_digits.npz",
            mime="application/octet-stream",
            use_container_width=True,
        )

with analytics_tab:
    st.markdown('<div class="section-kicker">Training performance</div>', unsafe_allow_html=True)
    st.markdown("## Model analytics")
    if "history" not in st.session_state:
        st.info("Training analytics will appear here after a training run in this session.")
    else:
        history = np.asarray(st.session_state.history, dtype="float32")
        c1, c2, c3 = st.columns(3)
        c1.metric("Generator loss", f"{history[-1, 0]:.4f}")
        c2.metric("Discriminator loss", f"{history[-1, 1]:.4f}")
        c3.metric("Epochs completed", str(len(history)))
        fig, ax = plt.subplots(figsize=(10, 4.5))
        epoch_axis = np.arange(1, len(history) + 1)
        ax.plot(epoch_axis, history[:, 0], marker="o", linewidth=2, label="Generator loss")
        ax.plot(epoch_axis, history[:, 1], marker="s", linewidth=2, label="Discriminator loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("DCGAN training losses")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("GAN loss values do not directly measure image quality. Review the generated samples as well.")

with about_tab:
    st.markdown('<div class="section-kicker">Project information</div>', unsafe_allow_html=True)
    st.markdown("## About Neural Vision")
    st.markdown(
        '<div class="info-panel"><h3>DCGAN-Based Synthetic Handwritten Digit Image Generation Using Deep Learning</h3>'
        '<p>An academic deep-learning project that trains a Deep Convolutional Generative Adversarial Network '
        'to create synthetic handwritten digit images using the MNIST dataset.</p></div>',
        unsafe_allow_html=True,
    )
    a, b = st.columns(2)
    with a:
        st.markdown("### Dataset")
        st.write("- MNIST handwritten digits")
        st.write("- 60,000 training images")
        st.write("- 10,000 test images")
        st.write("- 28 × 28 grayscale images")
    with b:
        st.markdown("### Technologies")
        st.write("- Python 3.11")
        st.write("- TensorFlow / Keras")
        st.write("- DCGAN and CNN")
        st.write("- Streamlit, NumPy, Matplotlib")
    st.warning("Classifier predictions are estimates. A confident prediction does not guarantee every generated image is a clear or correctly formed digit.")

# ============================================================
# FOOTER
# ============================================================
st.divider()
st.markdown(
    "<div style='text-align:center;padding:14px 0 4px;'>"
    "<div style='font-family:Space Grotesk,sans-serif;font-weight:700;color:#dce6ff;font-size:18px;'>🧠 NEURAL VISION</div>"
    "<div style='color:#8194bb;font-size:12px;margin-top:5px;'>GENERATIVE AI · DEEP LEARNING · MNIST</div>"
    "</div>",
    unsafe_allow_html=True,
)
