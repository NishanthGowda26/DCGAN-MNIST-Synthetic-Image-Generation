# DCGAN – Synthetic MNIST Image Generation

A Streamlit application that trains a Deep Convolutional Generative Adversarial Network (DCGAN) on MNIST and generates synthetic handwritten digits.

## Requirements
- Windows 10/11
- Python 3.11 (64-bit)
- Internet connection for the first MNIST download

## Run in VS Code

Open this folder in VS Code, then open Terminal (PowerShell) and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, run this instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The first run downloads MNIST automatically. In the app, choose a small number of epochs and batches for a quick test, then click **Train Model**.

## Notes
- CPU training may take time. Start with 1 epoch and 10–30 batches to verify that training works.
- This app trains the model when you click the button; it does not include pre-trained weights.
- The generator is held in Streamlit session memory during the app session.
