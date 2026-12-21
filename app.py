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
