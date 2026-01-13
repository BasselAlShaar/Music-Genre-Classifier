# music_genre_app.py
import streamlit as st
import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import librosa.display
import tempfile
import os

# -----------------------------
# PARAMETERS
# -----------------------------
N_MELS = 128
MAX_PAD_LEN = 1300
SEGMENT_LENGTH = 30  # seconds per segment
HOP_LENGTH = 15      # overlap
GENRES = [
    "blues","classical","country","disco","hiphop",
    "jazz","metal","pop","reggae","rock"
]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# MODEL DEFINITIONS
# -----------------------------
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)
    def forward(self, x):
        weights = torch.softmax(self.attn(x), dim=1)
        out = (x * weights).sum(dim=1)
        return out

class UltimateMusicNet(nn.Module):
    def __init__(self, n_classes=len(GENRES)):
        super().__init__()

        # CNN layers
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2,2)

        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2,2)

        # ✅ FIXED GRU INPUT SIZE
        self.gru = nn.GRU(
            input_size=41 * 128,   # = 5248
            hidden_size=128,
            batch_first=True,
            bidirectional=True
        )

        self.attention = Attention(256)

        self.fc1 = nn.Linear(256, 256)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, n_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)

        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)

        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(b, t, -1)

        x, _ = self.gru(x)
        x = self.attention(x)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    model = UltimateMusicNet().to(DEVICE)
    model.load_state_dict(torch.load("ultimate_model.pt", map_location=DEVICE))
    model.eval()
    return model

model = load_model()

# -----------------------------
# FEATURE EXTRACTION
# -----------------------------
def extract_features(y, sr):
    # Mel-spectrogram
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    
    # Chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    
    # Spectral Contrast
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

    # Pad / truncate
    def pad_feat(f):
        if f.shape[1] < MAX_PAD_LEN:
            f = np.pad(f, ((0,0),(0, MAX_PAD_LEN - f.shape[1])), mode="constant")
        else:
            f = f[:, :MAX_PAD_LEN]
        return f

    mel_db = pad_feat(mel_db)
    mfcc = pad_feat(mfcc)
    chroma = pad_feat(chroma)
    contrast = pad_feat(contrast)

    # Concatenate features and normalize
    feat = np.concatenate([mel_db, mfcc, chroma, contrast], axis=0)
    feat = (feat - feat.mean()) / (feat.std() + 1e-6)

    tensor = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return tensor, mel_db  # tensor for model, mel_db for plotting

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.title("🎵 Ultimate Music Genre Classifier")
st.write("Upload a **1–5 minute song** and get accurate genre probabilities.")

uploaded_file = st.file_uploader("Upload .wav or .mp3", type=["wav","mp3"])

if uploaded_file:
    st.audio(uploaded_file)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(uploaded_file.read())
        path = tmp.name

    y, sr = librosa.load(path, sr=None, mono=True, duration=300)
    os.remove(path)

    # Normalize audio
    y = librosa.util.normalize(y)

    st.write(f"Audio length: **{len(y)/sr:.2f} seconds**")

    predictions = []
    shown_spec = False

    for start in range(0, len(y), int(HOP_LENGTH*sr)):
        end = start + int(SEGMENT_LENGTH*sr)
        segment = y[start:end]
        if len(segment) < SEGMENT_LENGTH*sr:
            break

        x, mel_for_plot = extract_features(segment, sr)
        x = x.to(DEVICE)

        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
            predictions.append(probs.cpu().numpy()[0])

        # Show first segment spectrogram
        if not shown_spec:
            fig, ax = plt.subplots(figsize=(10,4))
            img = librosa.display.specshow(mel_for_plot, sr=sr, x_axis="time", y_axis="mel", ax=ax)
            plt.colorbar(img, ax=ax)
            ax.set_title("Mel-Spectrogram (First Segment)")
            st.pyplot(fig)
            plt.close(fig)
            shown_spec = True

    if len(predictions) == 0:
        st.error("Audio too short for analysis.")
        st.stop()

    final_pred = np.mean(predictions, axis=0)

    st.subheader("🎯 Genre Probabilities")
    for g, p in zip(GENRES, final_pred):
        st.write(f"**{g}**: {p*100:.2f}%")

    fig, ax = plt.subplots(figsize=(10,5))
    ax.bar(GENRES, final_pred*100, color="skyblue")
    ax.set_ylim(0,100)
    ax.set_ylabel("Probability (%)")
    plt.xticks(rotation=45)
    st.pyplot(fig)
    plt.close(fig)

    st.success(f"Processed {len(predictions)} segments successfully!")
