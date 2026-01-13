# ultimate_music_genre_train.py

import os
import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# -----------------------------
# 1️⃣ Parameters
# -----------------------------
DATASET_PATH = "data/genres_original"
GENRES = ["blues","classical","country","disco","hiphop",
          "jazz","metal","pop","reggae","rock"]

SAMPLE_RATE = 22050
DURATION = 30              # seconds per segment
N_MELS = 128
MAX_PAD_LEN = 1300          # width of spectrogram
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# -----------------------------
# 2️⃣ Feature Extraction
# -----------------------------
def extract_features(file_path, sr=SAMPLE_RATE, duration=DURATION, n_mels=N_MELS, max_pad_len=MAX_PAD_LEN):
    try:
        y, sr = librosa.load(file_path, sr=sr, duration=duration, mono=True)
        y = librosa.util.normalize(y)

        # Mel-spectrogram
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
        mel_db = librosa.power_to_db(mel, ref=np.max)

        # MFCC
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        
        # Chroma
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        
        # Spectral contrast
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        
        # Concatenate features vertically
        features = np.vstack([mel_db, mfcc, chroma, contrast])
        
        # Pad or truncate
        if features.shape[1] < max_pad_len:
            pad_width = max_pad_len - features.shape[1]
            features = np.pad(features, ((0,0),(0,pad_width)), mode="constant")
        else:
            features = features[:, :max_pad_len]

        # Normalize
        features = (features - features.mean()) / (features.std() + 1e-6)
        
        return features.astype(np.float32)
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None

# -----------------------------
# 3️⃣ Dataset Class
# -----------------------------
class MusicDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X).unsqueeze(1)  # add channel dim
        self.y = torch.tensor(y).long()
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# -----------------------------
# 4️⃣ Load Dataset
# -----------------------------
X_list, y_list = [], []

print("Loading dataset...")
for idx, genre in enumerate(GENRES):
    folder = os.path.join(DATASET_PATH, genre)
    if not os.path.exists(folder):
        print(f"Warning: {folder} not found. Skipping...")
        continue
    for file in os.listdir(folder):
        if file.endswith(".wav") or file.endswith(".mp3"):
            features = extract_features(os.path.join(folder, file))
            if features is not None:
                X_list.append(features)
                y_list.append(idx)

X = np.stack(X_list)
y = np.array(y_list)
print(f"Dataset loaded. X shape: {X.shape}, y shape: {y.shape}")

# -----------------------------
# 5️⃣ Train/Validation Split
# -----------------------------
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
train_dataset = MusicDataset(X_train, y_train)
val_dataset = MusicDataset(X_val, y_val)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Train samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")

# -----------------------------
# 6️⃣ Attention Layer
# -----------------------------
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)
    def forward(self, x):
        # x: (batch, seq_len, hidden_dim)
        weights = torch.softmax(self.attn(x), dim=1)  # (batch, seq_len, 1)
        out = (x * weights).sum(dim=1)
        return out

# -----------------------------
# 7️⃣ Ultimate Model
# -----------------------------
class UltimateMusicNet(nn.Module):
    def __init__(self, n_classes=len(GENRES), n_channels=1):
        super().__init__()
        self.conv1 = nn.Conv2d(n_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2,2)
        
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2,2)
        
        # RNN input size
        self.rnn_input_size = ((N_MELS + 20 + 12 + 7) // 4) * 128  # 128 + 20 MFCC + 12 chroma + 7 contrast
        
        self.gru = nn.GRU(input_size=self.rnn_input_size, hidden_size=128, bidirectional=True, batch_first=True)
        self.attention = Attention(128*2)
        
        self.fc1 = nn.Linear(128*2, 256)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, n_classes)
        
    def forward(self, x):
        # x: (batch, 1, features, time)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        
        b, c, f, t = x.shape
        x = x.permute(0,3,1,2).contiguous().view(b, t, -1)
        
        x, _ = self.gru(x)
        x = self.attention(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

model = UltimateMusicNet().to(DEVICE)
print(model)

# -----------------------------
# 8️⃣ Training Loop
# -----------------------------
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

best_val_loss = float('inf')

for epoch in range(1, EPOCHS+1):
    # ---- Training ----
    model.train()
    train_loss = 0.0
    correct = 0
    total = 0
    for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]"):
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
    train_loss /= total
    train_acc = correct / total * 100
    
    # ---- Validation ----
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * inputs.size(0)
            _, preds = outputs.max(1)
            val_correct += preds.eq(labels).sum().item()
            val_total += labels.size(0)
    val_loss /= val_total
    val_acc = val_correct / val_total * 100
    
    print(f"Epoch {epoch}/{EPOCHS} | Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
    
    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "ultimate_model.pt")
        print("🔥 Saved new best model!")

print("Training finished. Best model saved as ultimate_model.pt")
