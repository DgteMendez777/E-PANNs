#!/usr/bin/env python3
"""
Script de diagnóstico para verificar que el modelo cargado predice correctamente.
"""
import torch
import librosa
import numpy as np
from pathlib import Path

# Copiar las clases del notebook
import torch.nn as nn
import torch.nn.functional as F
import timm

class EPANNs(nn.Module):
    def __init__(self, backbone_name: str = 'efficientnet_b0', pretrained: bool = False, num_classes: int = 4, embed_size: int = 512):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool='')
        feat_dim = self.backbone.num_features
        self.attention = nn.Sequential(
            nn.Conv1d(feat_dim, feat_dim // 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(feat_dim // 2, 1, kernel_size=1),
            nn.Softmax(dim=-1),
        )
        self.fc = nn.Sequential(
            nn.Linear(feat_dim, embed_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(embed_size, num_classes),
        )

    def forward(self, x):
        B, C, H, T = x.shape
        if C == 1:
            x = x.repeat(1, 3, 1, 1)
        feats = self.backbone.forward_features(x)
        pooled = F.adaptive_avg_pool2d(feats, (1, feats.shape[-1]))
        pooled = pooled.squeeze(2)
        attn_weights = self.attention(pooled)
        weighted = (pooled * attn_weights).sum(dim=-1)
        out = self.fc(weighted)
        return out


def audio_to_mel(audio: np.ndarray, sample_rate: int = 44100, n_mels: int = 128, n_fft: int = 2048, hop_length: int = 512) -> np.ndarray:
    """EXACTAMENTE como en SirenDataset del notebook."""
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    # NORMALIZACIÓN PER-SAMPLE (igual que notebook)
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-9)
    return log_mel.astype(np.float32)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    CLASSES = ['ambulance', 'firetruck', 'police', 'traffic']
    
    print("="*70)
    print("DIAGNÓSTICO DEL MODELO")
    print("="*70)
    
    # Cargar modelo
    checkpoint = Path('outputs/model_history.pt')
    if not checkpoint.exists():
        print(f"❌ No se encuentra {checkpoint}")
        return
    
    model = EPANNs(pretrained=False, num_classes=4)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device)
    model.eval()
    print(f"✅ Modelo cargado desde {checkpoint}")
    print()
    
    # Probar con archivos reales del dataset
    dataset_root = Path('DATASET')
    test_files = []
    for class_name in CLASSES:
        class_folder = dataset_root / class_name
        if class_folder.exists():
            wav_files = list(class_folder.glob('*.wav'))
            if wav_files:
                test_files.append((wav_files[0], class_name))  # Primer archivo de cada clase
    
    if not test_files:
        print("❌ No se encontraron archivos de prueba en DATASET/")
        return
    
    print(f"Probando con {len(test_files)} archivos (uno por clase):\n")
    
    correct = 0
    for wav_path, true_class in test_files:
        # Cargar audio (primeros 5 segundos)
        y, sr = librosa.load(str(wav_path), sr=44100, mono=True, duration=5.0)
        
        # Pad si es necesario
        target_samples = int(44100 * 5.0)
        if len(y) < target_samples:
            y = np.pad(y, (0, target_samples - len(y)), mode='constant')
        elif len(y) > target_samples:
            y = y[:target_samples]
        
        # Convertir a mel (EXACTO como notebook)
        mel = audio_to_mel(y, sample_rate=44100)
        mel_t = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(device)
        
        # Predecir
        with torch.no_grad():
            out = model(mel_t)
            probs = torch.softmax(out, dim=1).squeeze(0).cpu().numpy()
            pred_idx = probs.argmax()
            pred_class = CLASSES[pred_idx]
        
        # Mostrar resultado
        is_correct = pred_class == true_class
        correct += int(is_correct)
        status = "✅" if is_correct else "❌"
        
        print(f"{status} {wav_path.name[:30]:30s}")
        print(f"   True: {true_class:12s} | Pred: {pred_class:12s} (conf: {probs[pred_idx]*100:.1f}%)")
        print(f"   Probabilidades: ", end='')
        for i, c in enumerate(CLASSES):
            print(f"{c}={probs[i]*100:.1f}% ", end='')
        print("\n")
    
    print("="*70)
    print(f"Resultado: {correct}/{len(test_files)} correctos ({correct/len(test_files)*100:.1f}%)")
    print("="*70)
    
    if correct == len(test_files):
        print("✅ El modelo funciona PERFECTAMENTE con archivos del dataset")
        print("   El problema está en cómo el demo captura/preprocesa el audio del micrófono")
    else:
        print("⚠️  El modelo NO está prediciendo bien archivos del dataset")
        print("   Puede haber un problema con la carga del checkpoint o los parámetros")


if __name__ == '__main__':
    main()
