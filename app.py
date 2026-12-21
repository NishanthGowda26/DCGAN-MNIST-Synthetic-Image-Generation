import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import io
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf

# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="NEURAL VISION | AI Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

IMAGE_SIZE = 28
LATENT_DIM = 100
BATCH_SIZE = 128
MODEL_PATH = Path("dcgan_generator.keras")

tf.random.set_seed(42)
np.random.seed(42)

# =========================================================
# PAGE DESIGN
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
    html, body, [class*="css"] { font-family: Inter, sans-serif; }
    .stApp {
        background: radial-gradient(circle at 80% 0%, #20265b 0%, transparent 35%),
                    linear-gradient(135deg, #080b18, #10152b 55%, #090d1b);
        color: #f4f6ff;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111629, #171b35);
        border-right: 1px solid #343b62;
    }
    h1, h2, h3 { color: #f7f8ff !important; font-weight: 800 !important; }
    p, label, li { color: #c2cbe5; }
    .hero {
        padding: 42px 35px; border-radius: 24px;
        background: linear-gradient(115deg, #242052, #172d53 70%, #162b49);
        border: 1px solid #46558a; margin-bottom: 24px;
    }
    .hero-tag {
        display: inline-block; background: #5142a855; border: 1px solid #8173dc;
        border-radius: 30px; padding: 7px 15px; color: #c7c4ff;
        font-size: 12px; font-weight: 800; letter-spacing: 2px;
    }
    .hero h1 {
        font-size: clamp(36px, 5vw, 62px); margin: 20px 0 10px;
        background: linear-gradient(90deg, #fff, #9d9aff, #67c8ff);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero p { font-size: 16px; line-height: 1.7; max-width: 850px; }
    .metric-card, .section-card, .digit-card {
        background: #151e34; border: 1px solid #35466e;
        border-radius: 17px; padding: 20px; margin-bottom: 14px;
    }
    .metric-label {
        color: #94a7d4; font-size: 12px; font-weight: 700;
        letter-spacing: 1.3px; text-transform: uppercase;
    }
    .metric-value { color: white; font-size: 28px; font-weight: 900; margin-top: 8px; }
    .metric-sub { color: #93a2c7; font-size: 12px; margin-top: 5px; }
    .digit-card { padding: 12px; text-align: center; }
    .digit-number { font-size: 21px; font-weight: 900; color: white; margin-top: 8px; }
    .digit-confidence { color: #8da8e8; font-size: 12px; margin-top: 4px; }
    div.stButton > button {
        background: linear-gradient(100deg, #6555e9, #3187ed);
        color: white; border: 0; border-radius: 12px;
        padding: 12px 20px; font-weight: 800; min-height: 44px;
    }
    footer, #MainMenu { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# DATASET
# =========================================================

@st.cache_resource
def load_mnist_dataset():
    (images, _), (_, _) = tf.keras.datasets.mnist.load_data()
    images = images.astype("float32")
    images = (images - 127.5) / 127.5
    images = np.expand_dims(images, axis=-1)

    dataset = tf.data.Dataset.from_tensor_slices(images)
    dataset = dataset.shuffle(
        buffer_size=60000,
        seed=42,
        reshuffle_each_iteration=True,
    )
    dataset = dataset.batch(BATCH_SIZE, drop_remainder=True)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


# =========================================================
# GENERATOR
# =========================================================

def build_generator():
    model = tf.keras.Sequential(name="Generator")
    model.add(tf.keras.layers.Input(shape=(LATENT_DIM,)))
    model.add(tf.keras.layers.Dense(7 * 7 * 256, use_bias=False))
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
    model.add(tf.keras.layers.Reshape((7, 7, 256)))

    model.add(
        tf.keras.layers.Conv2DTranspose(
            128, kernel_size=5, strides=1, padding="same", use_bias=False
        )
    )
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.LeakyReLU(alpha=0.2))

    model.add(
        tf.keras.layers.Conv2DTranspose(
            64, kernel_size=5, strides=2, padding="same", use_bias=False
        )
    )
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.LeakyReLU(alpha=0.2))

    model.add(
        tf.keras.layers.Conv2DTranspose(
            1, kernel_size=5, strides=2, padding="same", activation="tanh"
        )
    )
    return model


# =========================================================
# DISCRIMINATOR
# =========================================================

def build_discriminator():
    model = tf.keras.Sequential(name="Discriminator")
    model.add(tf.keras.layers.Input(shape=(28, 28, 1)))

    model.add(tf.keras.layers.Conv2D(64, 5, strides=2, padding="same"))
    model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
    model.add(tf.keras.layers.Dropout(0.3))

    model.add(tf.keras.layers.Conv2D(128, 5, strides=2, padding="same"))
    model.add(tf.keras.layers.LeakyReLU(alpha=0.2))
    model.add(tf.keras.layers.Dropout(0.3))

    model.add(tf.keras.layers.Flatten())
    model.add(tf.keras.layers.Dense(1))
    return model


# =========================================================
# MNIST DIGIT CLASSIFIER
# =========================================================

@st.cache_resource
def load_classifier():
    (x_train, y_train), _ = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, axis=-1)

    classifier = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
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
    # Generator output is [-1, 1]; classifier input must be [0, 1].
    images = np.clip((images + 1.0) / 2.0, 0.0, 1.0)
    probabilities = classifier.predict(images, verbose=0)
    labels = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1) * 100.0
    return labels, confidence


# =========================================================
# GALLERY
# =========================================================

def display_gallery(images, labels=None, confidence=None):
    st.markdown("### ✨ AI Generated Image Gallery")
    st.caption(
        "Each image is a synthetic handwritten digit created by the DCGAN Generator."
    )

    columns = st.columns(5)
    for index, image in enumerate(images):
        with columns[index % 5]:
            image_array = np.clip(
                (image[:, :, 0] + 1.0) * 127.5, 0, 255
            ).astype("uint8")

            st.markdown('<div class="digit-card">', unsafe_allow_html=True)
            st.image(image_array, use_container_width=True, clamp=True)

            if labels is not None:
                st.markdown(
                    f'<div class="digit-number">Predicted digit: {int(labels[index])}</div>',
                    unsafe_allow_html=True,
                )
                if confidence is not None:
                    st.markdown(
                        f'<div class="digit-confidence">Classifier confidence: {confidence[index]:.1f}%</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    f'<div class="digit-number">Sample {index + 1}</div>',
                    unsafe_allow_html=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# DCGAN TRAINING
# =========================================================

def train_dcgan(epochs, batches_per_epoch, progress_bar, status_box, preview_box):
    dataset = load_mnist_dataset()
    generator = build_generator()
    discriminator = build_discriminator()

    loss_function = tf.keras.losses.BinaryCrossentropy(from_logits=True)

    generator_optimizer = tf.keras.optimizers.Adam(
        learning_rate=1e-4, beta_1=0.5
    )
    discriminator_optimizer = tf.keras.optimizers.Adam(
        learning_rate=1e-4, beta_1=0.5
    )

    @tf.function
    def train_step(real_images):
        noise = tf.random.normal([BATCH_SIZE, LATENT_DIM])

        with tf.GradientTape() as generator_tape, tf.GradientTape() as discriminator_tape:
            fake_images = generator(noise, training=True)

            real_output = discriminator(real_images, training=True)
            fake_output = discriminator(fake_images, training=True)

            generator_loss = loss_function(
                tf.ones_like(fake_output), fake_output
            )

            # Slight label smoothing can help stabilize discriminator training.
            real_loss = loss_function(
                tf.ones_like(real_output) * 0.9, real_output
            )
            fake_loss = loss_function(
                tf.zeros_like(fake_output), fake_output
            )
            discriminator_loss = real_loss + fake_loss

        generator_gradients = generator_tape.gradient(
            generator_loss, generator.trainable_variables
        )
        discriminator_gradients = discriminator_tape.gradient(
            discriminator_loss, discriminator.trainable_variables
        )

        generator_optimizer.apply_gradients(
            zip(generator_gradients, generator.trainable_variables)
        )
        discriminator_optimizer.apply_gradients(
            zip(discriminator_gradients, discriminator.trainable_variables)
        )

        return generator_loss, discriminator_loss

    fixed_noise = tf.random.normal([25, LATENT_DIM])
    history = []
    total_steps = epochs * batches_per_epoch
    completed_steps = 0

    for epoch in range(epochs):
        generator_losses = []
        discriminator_losses = []

        for batch_index, real_batch in enumerate(dataset.take(batches_per_epoch)):
            generator_loss, discriminator_loss = train_step(real_batch)

            generator_losses.append(float(generator_loss.numpy()))
            discriminator_losses.append(float(discriminator_loss.numpy()))

            completed_steps += 1
            progress_bar.progress(completed_steps / total_steps)
            status_box.info(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Batch {batch_index + 1}/{batches_per_epoch} | "
                f"Step {completed_steps}/{total_steps}"
            )

        history.append(
            [float(np.mean(generator_losses)), float(np.mean(discriminator_losses))]
        )

        preview_images = generator(fixed_noise, training=False).numpy()
        preview_box.image(
            np.clip((preview_images + 1.0) / 2.0, 0.0, 1.0),
            caption=[f"Preview {i + 1}" for i in range(len(preview_images))],
            clamp=True,
        )

    return generator, discriminator, history


# =========================================================
# RESTORE SAVED MODEL
# =========================================================

if "generator" not in st.session_state and MODEL_PATH.exists():
    try:
        st.session_state["generator"] = tf.keras.models.load_model(
            MODEL_PATH, compile=False
        )
        st.session_state["model_loaded"] = True
    except Exception as error:
        st.session_state["model_loaded"] = False
        st.warning(f"Could not load saved generator: {error}")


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
        max_value=100,
        value=30,
        help="More epochs give the GAN more opportunities to learn digit patterns.",
    )
    batches = st.slider(
        "Batches per epoch",
        min_value=10,
        max_value=469,
        value=200,
        step=10,
        help="One full MNIST epoch contains about 468 batches of 128 images.",
    )
    st.caption(f"Total training steps: {epochs * batches:,}")
    st.warning(
        "Training on Streamlit Cloud CPU may take a long time. "
        "For better quality, train longer or train the model in Colab."
    )

    st.divider()
    st.markdown("### 🧩 Model Architecture")
    st.write("**Generator** — creates synthetic images.")
    st.write("**Discriminator** — distinguishes real and generated images.")
    st.write("**CNN Classifier** — predicts the generated digit.")

    st.divider()
    st.markdown("### 📊 Dataset Information")
    st.write("Dataset: MNIST")
    st.write("Image size: 28 × 28")
    st.write("Classes: 0–9")
    st.write("Latent dimension: 100")

    if "generator" in st.session_state:
        st.success("Generator is ready.")
    else:
        st.info("Train or load a generator first.")


# =========================================================
# HEADER
# =========================================================

st.markdown(
    """
    <div class="hero">
        <span class="hero-tag">✦ DEEP LEARNING • GENERATIVE AI</span>
        <h1>NEURAL VISION</h1>
        <h2>Synthetic Handwritten Digit Generation</h2>
        <p>
            Train a Deep Convolutional Generative Adversarial Network
            using MNIST and create new synthetic handwritten digit images.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

metric1, metric2, metric3, metric4 = st.columns(4)

metric_values = [
    ("Dataset", "MNIST", "Handwritten digits"),
    ("Image size", "28 × 28", "Grayscale images"),
    ("Digit classes", "0 – 9", "Ten categories"),
    (
        "Training steps",
        f'{st.session_state.get("total_batches", 0):,}',
        "Completed in this session",
    ),
]

for column, (label, value, subtitle) in zip(
    [metric1, metric2, metric3, metric4], metric_values
):
    with column:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-sub">{subtitle}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# TABS
# =========================================================

overview_tab, training_tab, gallery_tab, analytics_tab, about_tab = st.tabs(
    [
        "⌂ Overview",
        "⚡ Training Studio",
        "✦ Image Gallery",
        "◇ Analytics",
        "ⓘ About Project",
    ]
)


# =========================================================
# OVERVIEW
# =========================================================

with overview_tab:
    st.markdown("## Welcome to Neural Vision")
    st.markdown(
        """
        <div class="section-card">
            <h3>🚀 Your Generative AI Workspace</h3>
            <p>
                Neural Vision uses a Deep Convolutional Generative Adversarial
                Network (DCGAN) to learn patterns in handwritten digits and
                generate new synthetic images.
            </p>
            <p>
                The Generator creates images. The Discriminator learns to
                distinguish real MNIST images from generated samples.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        st.markdown(
            """
            <div class="section-card">
                <h3>🧠 Generator</h3>
                <p>Transforms random noise into a synthetic handwritten digit.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="section-card">
                <h3>🔍 Discriminator</h3>
                <p>Evaluates images and learns to distinguish real and generated samples.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if "generator" in st.session_state:
        st.success("Your Generator is ready. Open Image Gallery to generate digits.")
    else:
        st.info("Open Training Studio to train your Generator.")


# =========================================================
# TRAINING STUDIO
# =========================================================

with training_tab:
    st.markdown("## ⚡ Training Studio")
    st.write("Train the Generator and Discriminator using MNIST.")

    st.warning(
        "Training starts a new model from scratch. The default setting is "
        "30 epochs × 200 batches = 6,000 training steps. This can take a "
        "long time on a CPU."
    )

    if st.button(
        "🚀 START DCGAN TRAINING",
        type="primary",
        use_container_width=True,
    ):
        progress = st.progress(0)
        status = st.empty()
        preview = st.empty()
        start_time = time.time()

        try:
            generator, discriminator, history = train_dcgan(
                epochs, batches, progress, status, preview
            )

            generator.save(MODEL_PATH)

            st.session_state["generator"] = generator
            st.session_state["discriminator"] = discriminator
            st.session_state["history"] = history
            st.session_state["total_batches"] = epochs * batches
            st.session_state["training_time"] = time.time() - start_time

            status.success(
                f"Training completed in {st.session_state['training_time']:.1f} seconds."
            )

            with st.spinner("Preparing the MNIST digit classifier..."):
                classifier = load_classifier()

            st.session_state["classifier"] = classifier

            final_noise = tf.random.normal([25, LATENT_DIM])
            generated = generator(final_noise, training=False).numpy()
            labels, confidence = classify_images(generated, classifier)

            st.session_state["gallery_images"] = generated
            st.session_state["gallery_labels"] = labels
            st.session_state["gallery_confidence"] = confidence

            st.success(f"Generator saved to {MODEL_PATH}.")
            st.balloons()

        except Exception as error:
            status.error("Training failed. See the error details below.")
            st.exception(error)

    if "training_time" in st.session_state:
        st.metric(
            "Last training duration",
            f'{st.session_state["training_time"]:.1f} seconds',
        )


# =========================================================
# IMAGE GALLERY
# =========================================================

with gallery_tab:
    st.markdown("## ✨ AI Image Gallery")
    st.write("Generate new synthetic handwritten digits from random noise.")

    image_count = st.select_slider(
        "Number of images",
        options=[5, 10, 15, 20, 25, 50],
        value=25,
    )

    if st.button(
        "✨ GENERATE NEW DIGITS",
        type="primary",
        use_container_width=True,
    ):
        if "generator" not in st.session_state:
            st.warning("Train the DCGAN or add a trained generator model first.")
        else:
            noise = tf.random.normal([image_count, LATENT_DIM])
            generated = st.session_state["generator"](
                noise, training=False
            ).numpy()

            st.session_state["gallery_images"] = generated

            with st.spinner("Classifying generated images..."):
                classifier = st.session_state.get("classifier")
                if classifier is None:
                    classifier = load_classifier()
                    st.session_state["classifier"] = classifier

                labels, confidence = classify_images(generated, classifier)

            st.session_state["gallery_labels"] = labels
            st.session_state["gallery_confidence"] = confidence

    if "gallery_images" in st.session_state:
        display_gallery(
            st.session_state["gallery_images"],
            st.session_state.get("gallery_labels"),
            st.session_state.get("gallery_confidence"),
        )

        st.divider()
        image_buffer = io.BytesIO()
        np.savez_compressed(
            image_buffer,
            images=st.session_state["gallery_images"],
            predicted_labels=st.session_state.get("gallery_labels"),
            confidence=st.session_state.get("gallery_confidence"),
        )

        st.download_button(
            "⬇️ DOWNLOAD GENERATED IMAGES",
            data=image_buffer.getvalue(),
            file_name="neural_vision_generated_digits.npz",
            mime="application/octet-stream",
            use_container_width=True,
        )


# =========================================================
# ANALYTICS
# =========================================================

with analytics_tab:
    st.markdown("## ◇ Model Analytics")

    if "history" not in st.session_state:
        st.info("Train the model to view training analytics.")
    else:
        training_history = np.asarray(st.session_state["history"], dtype=float)

        left, right = st.columns(2)
        with left:
            st.metric(
                "Generator loss — final epoch",
                f"{training_history[-1, 0]:.4f}",
            )
        with right:
            st.metric(
                "Discriminator loss — final epoch",
                f"{training_history[-1, 1]:.4f}",
            )

        st.markdown("### Training Loss Visualization")
        figure, axis = plt.subplots(figsize=(10, 5))
        epoch_numbers = np.arange(1, len(training_history) + 1)

        axis.plot(
            epoch_numbers,
            training_history[:, 0],
            label="Generator Loss",
            marker="o",
        )
        axis.plot(
            epoch_numbers,
            training_history[:, 1],
            label="Discriminator Loss",
            marker="s",
        )
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Loss")
        axis.set_title("DCGAN Training Loss")
        axis.legend()
        axis.grid(True, alpha=0.3)
        figure.tight_layout()

        st.pyplot(figure)
        plt.close(figure)

        st.caption(
            "GAN loss alone does not measure image quality. Always inspect "
            "the generated samples as well."
        )


# =========================================================
# ABOUT
# =========================================================

with about_tab:
    st.markdown("## ⓘ About Neural Vision")

    st.markdown(
        """
        <div class="section-card">
            <h3>Project Title</h3>
            <p>DCGAN-Based Synthetic Handwritten Digit Image Generation Using Deep Learning</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 🎯 Objective")
    st.write(
        "To develop a deep learning model that learns handwritten digit "
        "patterns and generates new synthetic images."
    )

    st.markdown("### 🗂️ Dataset — MNIST")
    st.write(
        """
        - 60,000 training images.
        - 10,000 testing images.
        - 28 × 28 pixel grayscale images.
        - Ten digit classes from 0 to 9.
        """
    )

    st.markdown("### ⚙️ Technologies")
    st.write(
        """
        - Python 3.11
        - TensorFlow and Keras
        - Deep Convolutional GAN
        - Convolutional Neural Network
        - Streamlit
        - NumPy and Matplotlib
        """
    )

    st.markdown("### 🔄 Project Workflow")
    st.write(
        """
        1. Load and preprocess MNIST.
        2. Generate random noise.
        3. Generator creates synthetic digits.
        4. Discriminator evaluates real and generated images.
        5. Both networks learn through adversarial training.
        6. Generate new synthetic images.
        7. CNN classifier estimates the generated digit.
        """
    )

    st.warning(
        "Classifier predictions are estimates. A high confidence score "
        "does not guarantee that an image is a clear handwritten digit."
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()
st.markdown(
    """
    <div style="text-align:center; padding:22px;">
        <h3>🧠 NEURAL VISION</h3>
        <p style="color:#8292b8;">
            Generative AI • Deep Learning • Synthetic Image Generation
        </p>
        <p style="color:#64749b; font-size:12px;">
            Academic Project | DCGAN | MNIST Dataset
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
