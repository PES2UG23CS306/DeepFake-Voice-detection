# Deepfake Voice Streamlit Demo

Simple UI for your notebook model (`DeepFakeCNN`) using a pretrained checkpoint.

## 1) Setup

```bash
pip install -r requirements.txt
```

## 2) Place checkpoint

Copy your exported checkpoint from notebook output to this folder and name it:

`deepfake_voice_cnn.pth`

Or keep a different filename and enter its path in the app input.

## 3) Run app

```bash
streamlit run app.py
```

## 4) Use

- Click **Load model**
- Upload `.wav` or `.flac`
- Click **Predict**

The app shows:
- Predicted label (Real/Fake)
- Confidence
- Real/Fake class probabilities

## Notes

- Inference uses the same preprocessing and architecture as the notebook.
- Eval metric from your notebook (`EER ~25.99%`) is the realistic reference.
