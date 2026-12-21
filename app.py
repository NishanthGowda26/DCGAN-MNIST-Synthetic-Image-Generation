import matplotlib.pyplot as plt
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import io
import time
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="NEURAL VISION | AI Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

IMAGE_SIZE = 28
LATENT_DIM = 100
BATCH_SIZE = 128
MODEL_PATH = Path("dcgan_generator.keras")

tf.random.set_seed(42)
np.random.seed(42)

# =========================================================
# PREMIUM UI DESIGN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 80% 0%, #20265b 0%, transparent 35%),
        linear-gradient(135deg, #080b18, #10152b 55%, #090d1b);
    color: #f4f6ff;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111629, #171b35);
    border-right: 1px solid #343b62;
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #ffffff;
}

h1, h2, h3 {
    color: #f7f8ff !important;
    font-weight: 800 !important;
}

p, label, li {
    color: #c2cbe5;
}

.hero {
    padding: 55px 45px;
    border-radius: 25px;
    background: linear-gradient(115deg, #242052, #172d53 70%, #162b49);
    border: 1px solid #46558a;
    box-shadow: 0 15px 50px #00000055;
    margin-bottom: 25px;
}

.hero-tag {
    display: inline-block;
    background: #5142a855;
    border: 1px solid #8173dc;
    border-radius: 30px;
    padding: 8px 17px;
    color: #c7c4ff;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero h1 {
    font-size: clamp(36px, 5vw, 65px);
    margin: 25px 0 12px;
    background: linear-gradient(90deg, #ffffff, #9d9aff, #67c8ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    font-size: 17px;
    line-height: 1.8;
    max-width: 850px;
}

.metric-card {
    background: linear-gradient(145deg, #19223d, #11182d);
    border: 1px solid #35466e;
    border-radius: 18px;
    padding: 23px;
    min-height: 135px;
    box-shadow: 0 8px 25px #00000030;
}

.metric-label {
    color: #94a7d4;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.metric-value {
    color: #ffffff;
    font-size: 29px;
    font-weight: 900;
    margin-top: 12px;
}

.metric-sub {
    color: #93a2c7;
    font-size: 12px;
    margin-top: 7px;
}

.section-card {
    background: #141c32;
    border: 1px solid #303f64;
    border-radius: 20px;
    padding: 25px;
    margin-bottom: 18px;
}

.digit-card {
    background: #151e34;
    border: 1px solid #36466d;
    border-radius: 17px;
    padding: 13px;
    margin-bottom: 15px;
    text-align: center;
}

.digit-card img {
    border-radius: 10px;
}

.digit-number {
    font-size: 22px;
    font-weight: 900;
    color: #ffffff;
    margin-top: 10px;
}

.digit-confidence {
    color: #8da8e8;
    font-size: 12px;
    margin-top: 5px;
}

div.stButton > button {
    background: linear-gradient(100deg, #6555e9, #3187ed);
    color: white;
    border: 0;
    border-radius: 12px;
    padding: 13px 22px;
    font-weight: 800;
    min-height: 45px;
    transition: 0.2s;
}

div.stButton > button:hover {
    border: 1px solid #a7b5ff;
    box-shadow: 0 0 22px #6555e977;
    color: white;
}

.stDownloadButton button {
    border-radius: 12px !important;
}

div[data-baseweb="tab-list"] {
    background: #141c32;
    border: 1px solid #303f64;
    border-radius: 15px;
    padding: 7px;
    gap: 8px;
}

div[data-baseweb="tab"] {
    border-radius: 10px;
}

div[data-baseweb="tab-highlight"] {
    background: #6b61e9;
}

[data-testid="stMetric"] {
    background: #151e34;
    border: 1px solid #35466e;
    border-radius: 15px;
    padding: 17px;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# DATASET
# =========================================================

@st.cache_resource
def load_mnist():

    (x_train, _), (_, _) = tf.keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32")
    x_train = (x_train - 127.5) / 127.5
    x_train = np.expand_dims(x_train, -1)

    dataset = tf.data.Dataset.from_tensor_slices(x_train)

    dataset = dataset.shuffle(
        60000,
        seed=42
    ).batch(BATCH_SIZE, drop_remainder=True)

    return dataset

# =========================================================
# GENERATOR
# =========================================================

def build_generator():

    model = tf.keras.Sequential(name="Generator")

    model.add(tf.keras.layers.Input(shape=(LATENT_DIM,)))

    model.add(tf.keras.layers.Dense(
        7 * 7 * 256,
        use_bias=False
    ))

    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
    model.add(tf.keras.layers.Reshape((7, 7, 256)))

    model.add(tf.keras.layers.Conv2DTranspose(
        128, 5, strides=1, padding="same", use_bias=False
    ))

    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.LeakyReLU(alpha=0.2))

    model.add(tf.keras.layers.Conv2DTranspose(
        64, 5, strides=2, padding="same", use_bias=False
    ))

    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.LeakyReLU(alpha=0.2))

    model.add(tf.keras.layers.Conv2DTranspose(
        1, 5, strides=2, padding="same", activation="tanh"
    ))

    return model

# =========================================================
# DISCRIMINATOR
# =========================================================

def build_discriminator():

    model = tf.keras.Sequential(name="Discriminator")

    model.add(tf.keras.layers.Input(shape=(28, 28, 1)))

    model.add(tf.keras.layers.Conv2D(
        64, 5, strides=2, padding="same"
    ))

    model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
    model.add(tf.keras.layers.Dropout(0.3))

    model.add(tf.keras.layers.Conv2D(
        128, 5, strides=2, padding="same"
    ))

    model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
    model.add(tf.keras.layers.Dropout(0.3))

    model.add(tf.keras.layers.Flatten())
    model.add(tf.keras.layers.Dense(1))

    return model

# =========================================================
# CLASSIFIER
# =========================================================

@st.cache_resource
def load_classifier():

    (x_train, y_train), _ = tf.keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, -1)

    classifier = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax")
    ])

    classifier.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    classifier.fit(
        x_train,
        y_train,
        epochs=3,
        batch_size=128,
        verbose=0
    )

    return classifier

# =========================================================
# CLASSIFICATION
# =========================================================

def classify_images(images, classifier):

    images = np.clip((images + 1) / 2, 0, 1)

    predictions = classifier.predict(
        images,
        verbose=0
    )

    labels = np.argmax(predictions, axis=1)
    confidence = np.max(predictions, axis=1) * 100

    return labels, confidence


# =========================================================
# DISPLAY IMAGE GALLERY
# =========================================================

def display_gallery(images, labels=None, confidence=None):

    st.markdown("### ✨ AI Generated Image Gallery")

    st.caption(
        "Each image is a synthetic handwritten digit created by the DCGAN Generator."
    )

    columns = st.columns(5)

    for i, image in enumerate(images):

        with columns[i % 5]:

            image_array = np.clip(
                (image[:, :, 0] + 1) * 127.5,
                0,
                255
            ).astype("uint8")

            st.markdown(
                '<div class="digit-card">',
                unsafe_allow_html=True
            )

            # Compatible with Streamlit 1.41.1
            st.image(
                image_array,
                use_container_width=True,
                clamp=True
            )

            if labels is not None:

                st.markdown(
                    f'<div class="digit-number">Digit {int(labels[i])}</div>',
                    unsafe_allow_html=True
                )

                if confidence is not None:
                    st.markdown(
                        f'<div class="digit-confidence">Classifier confidence: {confidence[i]:.1f}%</div>',
                        unsafe_allow_html=True
                    )

            else:

                st.markdown(
                    f'<div class="digit-number">Sample {i + 1}</div>',
                    unsafe_allow_html=True
                )

            st.markdown(
                '</div>',
                unsafe_allow_html=True
            )


# =========================================================
# TRAIN DCGAN
# =========================================================

def train_dcgan(epochs, batches, progress, status, preview):

    dataset = load_mnist()

    generator = build_generator()
    discriminator = build_discriminator()

    cross_entropy = tf.keras.losses.BinaryCrossentropy(
        from_logits=True
    )

    gen_optimizer = tf.keras.optimizers.Adam(
        1e-4, beta_1=0.5
    )

    disc_optimizer = tf.keras.optimizers.Adam(
        1e-4, beta_1=0.5
    )

    @tf.function
    def train_step(real_images):

        noise = tf.random.normal([BATCH_SIZE, LATENT_DIM])

        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:

            fake_images = generator(noise, training=True)

            real_output = discriminator(real_images, training=True)
            fake_output = discriminator(fake_images, training=True)

            gen_loss = cross_entropy(
                tf.ones_like(fake_output),
                fake_output
            )

            real_loss = cross_entropy(
                tf.ones_like(real_output),
                real_output
            )

            fake_loss = cross_entropy(
                tf.zeros_like(fake_output),
                fake_output
            )

            disc_loss = real_loss + fake_loss

        gen_gradients = gen_tape.gradient(
            gen_loss,
            generator.trainable_variables
        )

        disc_gradients = disc_tape.gradient(
            disc_loss,
            discriminator.trainable_variables
        )

        gen_optimizer.apply_gradients(
            zip(gen_gradients, generator.trainable_variables)
        )

        disc_optimizer.apply_gradients(
            zip(disc_gradients, discriminator.trainable_variables)
        )

        return gen_loss, disc_loss

    fixed_noise = tf.random.normal([25, LATENT_DIM])

    history = []
    total_steps = epochs * batches
    step = 0

    for epoch in range(epochs):

        gen_losses = []
        disc_losses = []

        for batch_index, real_batch in enumerate(dataset.take(batches)):

            gen_loss, disc_loss = train_step(real_batch)

            gen_losses.append(float(gen_loss.numpy()))
            disc_losses.append(float(disc_loss.numpy()))

            step += 1

            progress.progress(step / total_steps)

            status.info(
                f"Training epoch {epoch + 1}/{epochs} | "
                f"Batch {batch_index + 1}/{batches} | "
                f"Progress {step}/{total_steps}"
            )

        history.append([
            np.mean(gen_losses),
            np.mean(disc_losses)
        ])

        preview_images = generator(
            fixed_noise,
            training=False
        ).numpy()

        preview.image(
            np.clip((preview_images + 1) / 2, 0, 1),
            caption=[f"Sample {i + 1}" for i in range(len(preview_images))],
            clamp=True
        )

    return generator, discriminator, history

# =========================================================
# LOAD EXISTING GENERATOR
# =========================================================

if "generator" not in st.session_state and MODEL_PATH.exists():

    try:
        st.session_state["generator"] = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )
        st.session_state["model_loaded"] = True

    except Exception:
        st.session_state["model_loaded"] = False

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🧠 NEURAL VISION")
    st.caption("DCGAN IMAGE GENERATION STUDIO")

    st.divider()

    st.markdown("### ⚙️ Training Controls")

    epochs = st.slider(
        "Training epochs",
        min_value=1,
        max_value=30,
        value=5
    )

    batches = st.slider(
        "Batches per epoch",
        min_value=10,
        max_value=200,
        value=30,
        step=10
    )

    st.caption(
        f"Total training batches: {epochs * batches:,}"
    )

    st.divider()

    st.markdown("### 🧩 Model Architecture")

    st.write("**Generator**")
    st.caption("Creates synthetic images.")

    st.write("**Discriminator**")
    st.caption("Distinguishes real and generated images.")

    st.write("**CNN Classifier**")
    st.caption("Predicts the generated digit.")

    st.divider()

    st.markdown("### 📊 Dataset Information")
    st.write("Dataset: MNIST")
    st.write("Image size: 28 × 28")
    st.write("Classes: 0–9")
    st.write("Latent dimension: 100")

    if "generator" in st.session_state:
        st.success("Generator is ready.")
    else:
        st.warning("Train or load a generator first.")

# =========================================================
# HERO
# =========================================================

st.markdown("""
<div class="hero">
    <span class="hero-tag">✦ DEEP LEARNING • GENERATIVE AI</span>
    <h1>NEURAL VISION</h1>
    <h2>Synthetic Handwritten Digit Generation</h2>
    <p>
        Discover the power of Deep Convolutional Generative
        Adversarial Networks. Train intelligent neural networks
        and create artificial handwritten digits using the MNIST dataset.
    </p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# TOP METRICS
# =========================================================

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Dataset</div>
        <div class="metric-value">MNIST</div>
        <div class="metric-sub">Handwritten digits</div>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Image size</div>
        <div class="metric-value">28 × 28</div>
        <div class="metric-sub">Grayscale images</div>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Digit classes</div>
        <div class="metric-value">0 – 9</div>
        <div class="metric-sub">Ten digit categories</div>
    </div>
    """, unsafe_allow_html=True)

with m4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Training batches</div>
        <div class="metric-value">{st.session_state.get("total_batches", 0)}</div>
        <div class="metric-sub">Current app session</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# =========================================================
# NAVIGATION
# =========================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "⌂ Overview",
    "⚡ Training Studio",
    "✦ Image Gallery",
    "◇ Analytics",
    "ⓘ About Project"
])

# =========================================================
# OVERVIEW
# =========================================================

with tab1:

    st.markdown("## Welcome to Neural Vision")

    st.markdown("""
    <div class="section-card">
        <h3>🚀 Your Generative AI Workspace</h3>
        <p>
        Neural Vision uses a Deep Convolutional Generative
        Adversarial Network to learn the patterns of handwritten
        digits and create new synthetic images.
        </p>
        <p>
        The Generator creates images while the Discriminator
        learns to identify real and generated samples.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="section-card">
            <h3>🧠 Generator</h3>
            <p>Receives random noise and transforms it into a
            synthetic handwritten digit.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="section-card">
            <h3>🔍 Discriminator</h3>
            <p>Evaluates images and learns to distinguish
            real MNIST digits from generated samples.</p>
        </div>
        """, unsafe_allow_html=True)

    if "generator" in st.session_state:
        st.success("Your trained Generator is ready. Open Image Gallery to generate new digits.")
    else:
        st.info("Open Training Studio to train your first Generator.")

# =========================================================
# TRAINING STUDIO
# =========================================================

with tab2:

    st.markdown("## ⚡ Training Studio")

    st.write(
        "Train the Generator and Discriminator using the MNIST dataset."
    )

    st.warning(
        "Training starts a new GAN from scratch. More batches and epochs "
        "usually take longer. CPU training can be slow."
    )

    if st.button(
        "🚀 START DCGAN TRAINING",
        type="primary",
        use_container_width=True
    ):

        progress = st.progress(0)
        status = st.empty()
        preview = st.empty()

        start_time = time.time()

        try:

            generator, discriminator, history = train_dcgan(
                epochs,
                batches,
                progress,
                status,
                preview
            )

            st.session_state["generator"] = generator
            st.session_state["discriminator"] = discriminator
            st.session_state["history"] = history
            st.session_state["total_batches"] = epochs * batches
            st.session_state["training_time"] = time.time() - start_time

            generator.save(MODEL_PATH)

            status.success(
                f"Training completed in {time.time() - start_time:.1f} seconds!"
            )

            st.balloons()

            with st.spinner("Preparing digit recognition classifier..."):

                classifier = load_classifier()

            st.session_state["classifier"] = classifier

            fixed_noise = tf.random.normal([25, LATENT_DIM])

            samples = generator(
                fixed_noise,
                training=False
            ).numpy()

            labels, confidence = classify_images(
                samples,
                classifier
            )

            st.session_state["gallery_images"] = samples
            st.session_state["gallery_labels"] = labels
            st.session_state["gallery_confidence"] = confidence

            st.success("Generator saved successfully!")

        except Exception as error:
            status.error("Training failed.")
            st.exception(error)

    if "training_time" in st.session_state:
        st.metric(
            "Last training duration",
            f"{st.session_state['training_time']:.1f} seconds"
        )

# =========================================================
# IMAGE GALLERY
# =========================================================

with tab3:

    st.markdown("## ✨ AI Image Gallery")

    st.write(
        "Generate new synthetic handwritten digits from random noise."
    )

    count = st.select_slider(
        "Number of images",
        options=[5, 10, 15, 20, 25, 50],
        value=25
    )

    if st.button(
        "✨ GENERATE NEW DIGITS",
        type="primary",
        use_container_width=True
    ):

        if "generator" not in st.session_state:

            st.warning("Train the DCGAN or load a saved Generator first.")

        else:

            noise = tf.random.normal([count, LATENT_DIM])

            generated = st.session_state["generator"](
                noise,
                training=False
            ).numpy()

            st.session_state["gallery_images"] = generated

            classifier = st.session_state.get("classifier")

            if classifier is None:
                with st.spinner("Preparing digit recognition model..."):
                    classifier = load_classifier()
                    st.session_state["classifier"] = classifier

            labels, confidence = classify_images(
                generated,
                classifier
            )

            st.session_state["gallery_labels"] = labels
            st.session_state["gallery_confidence"] = confidence

    if "gallery_images" in st.session_state:

        display_gallery(
            st.session_state["gallery_images"],
            st.session_state.get("gallery_labels"),
            st.session_state.get("gallery_confidence")
        )

        st.divider()

        images = st.session_state["gallery_images"]

        labels = st.session_state.get("gallery_labels")
        confidence = st.session_state.get("gallery_confidence")

        buffer = io.BytesIO()

        np.savez_compressed(
            buffer,
            images=images,
            predicted_labels=labels,
            confidence=confidence
        )

        st.download_button(
            "⬇️ DOWNLOAD ALL GENERATED IMAGES",
            data=buffer.getvalue(),
            file_name="neural_vision_generated_digits.npz",
            mime="application/octet-stream",
            use_container_width=True
        )

# =========================================================
# ANALYTICS
# =========================================================

with tab4:

    st.markdown("## ◇ Model Analytics")

    if "history" not in st.session_state:

        st.info("Train the model to view training analytics.")

    else:

        history = np.array(st.session_state["history"])

        c1, c2 = st.columns(2)

        with c1:
            st.metric(
                "Generator loss — final epoch",
                f"{history[-1, 0]:.4f}"
            )

        with c2:
            st.metric(
                "Discriminator loss — final epoch",
                f"{history[-1, 1]:.4f}"
            )

        st.markdown("### Training Loss Visualization")

        chart_data = {
            "Generator Loss": history[:, 0],
            "Discriminator Loss": history[:, 1]
        }

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(history[:, 0], label="Generator Loss", marker="o")
        ax.plot(history[:, 1], label="Discriminator Loss", marker="s")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Loss values show how the two networks behaved during training. "
            "GAN loss alone is not a measure of image quality."
        )

# =========================================================
# ABOUT
# =========================================================

with tab5:

    st.markdown("## ⓘ About Neural Vision")

    st.markdown("""
    <div class="section-card">
        <h3>Project Title</h3>
        <p>DCGAN-Based Synthetic Handwritten Digit Image Generation Using Deep Learning</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🎯 Objective")

    st.write(
        "To develop a deep learning model capable of learning "
        "handwritten digit patterns and generating new synthetic images."
    )

    st.markdown("### 🗂️ Dataset — MNIST")

    st.write("""
    - 60,000 training images.
    - 10,000 testing images.
    - 28 × 28 pixel grayscale images.
    - Ten digit classes from 0 to 9.
    """)

    st.markdown("### ⚙️ Technologies")

    st.write("""
    - Python 3.11
    - TensorFlow and Keras
    - Deep Convolutional GAN
    - Convolutional Neural Network
    - Streamlit
    - NumPy and Matplotlib
    """)

    st.markdown("### 🔄 Project Workflow")

    st.markdown("""
    1. Load and preprocess MNIST.
    2. Generate random noise.
    3. Generator creates synthetic digits.
    4. Discriminator evaluates real and fake images.
    5. Both networks learn through adversarial training.
    6. Generate new images.
    7. CNN classifier estimates the generated digit.
    """)

    st.warning(
        "Classifier predictions are estimates. Confidence scores do not "
        "guarantee that every generated image is a recognizable digit."
    )

# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown("""
<div style="text-align:center; padding:25px;">
    <h3>🧠 NEURAL VISION</h3>
    <p style="color:#8292b8;">
    Generative AI • Deep Learning • Synthetic Image Generation
    </p>
    <p style="color:#64749b; font-size:12px;">
    Academic Project | DCGAN | MNIST Dataset
    </p>
</div>
""", unsafe_allow_html=True)
