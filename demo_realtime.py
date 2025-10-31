import sys
import os
import time
from pathlib import Path

# Intentar importar dependencias de terceros y mostrar un mensaje claro si faltan
missing_deps = []
try:
    import numpy as np
except Exception:
    missing_deps.append('numpy')
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    missing_deps.append('torch')
try:
    import librosa
except Exception:
    missing_deps.append('librosa')
try:
    import sounddevice as sd
except Exception:
    missing_deps.append('sounddevice')
try:
    import timm
except Exception:
    missing_deps.append('timm')

if missing_deps:
    print('\n❌ Faltan dependencias necesarias:', ', '.join(missing_deps))
    print('   Instálalas con:')
    print('     pip install -r requirements.txt')
    print('   O instala paquetes faltantes individualmente, por ejemplo: pip install torch timm librosa sounddevice')
    sys.exit(1)


# Reusar la definición del modelo desde el módulo de entrenamiento para garantizar compatibilidad
try:
    from src.model import EPANNs
except Exception:
    # Si la importación por paquete falla, intentar importar desde el archivo local
    # Esto permite ejecutar el demo si `src` no es tratado como paquete por el intérprete.
    import importlib.util
    spec = importlib.util.spec_from_file_location('src.model', Path('src') / 'model.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    EPANNs = mod.EPANNs


def audio_to_mel(audio: np.ndarray, sample_rate: int = 44100, n_mels: int = 128, n_fft: int = 2048, hop_length: int = 512) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    # normalizar
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-9)
    return log_mel.astype(np.float32)


def load_model(checkpoint_path: str, device: torch.device, num_classes: int = 4):
    """Carga el modelo desde checkpoint.

    Intentaremos varias variantes de backbone (b0..b4) hasta encontrar una
    que sea compatible con el `state_dict` del checkpoint. Si ninguna
    coincide exactamente, cargamos con strict=False en la última opción
    y avisamos al usuario.
    """
    ck = torch.load(checkpoint_path, map_location=device)

    # Candidate backbones (ordered by likelihood). Ajusta si sabes cuál se usó.
    candidates = ['efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2', 'efficientnet_b3', 'efficientnet_b4']

    last_exc = None
    for backbone in candidates:
        try:
            print(f"Trying backbone: {backbone}")
            model = EPANNs(backbone_name=backbone, pretrained=False, num_classes=num_classes)
            model.load_state_dict(ck)
            model.to(device)
            model.eval()
            print(f"Loaded checkpoint with backbone {backbone} (strict match).")
            return model
        except Exception as e:
            last_exc = e
            # try next backbone

    # If we reach here, no strict match found. Try loading with default backbone but strict=False
    print('⚠️ No se encontró coincidencia exacta para el checkpoint en backbones probados.')
    print('   Intentando cargar con strict=False usando el backbone por defecto (efficientnet_b0).')
    model = EPANNs(pretrained=False, num_classes=num_classes)
    model.load_state_dict(ck, strict=False)
    model.to(device)
    model.eval()
    print('⚠️ Cargado con strict=False; algunas capas pueden no coincidir (las no coincidientes quedarán inicializadas aleatoriamente).')
    return model


def predict(model, audio: np.ndarray, device: torch.device, classes: list, sample_rate: int = 44100):
    """Realiza predicción sobre un segmento de audio."""
    mel = audio_to_mel(audio, sample_rate=sample_rate)
    mel_t = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, n_mels, T)
    with torch.no_grad():
        out = model(mel_t)
        probs = torch.softmax(out, dim=1).squeeze(0).cpu().numpy()
        pred_idx = probs.argmax()
    return classes[pred_idx], probs


def compute_rms_energy(audio: np.ndarray) -> float:
    return np.sqrt(np.mean(audio**2))


def main():
    # Configuración (DEBE coincidir EXACTAMENTE con el entrenamiento del notebook)
    SAMPLE_RATE = 44100
    DURATION = 5.0  # CRÍTICO: debe ser 5.0s (igual que en entrenamiento)
    ENERGY_THRESHOLD = 0.015  # Umbral de energía para considerar sonido válido
    CLASSES = ['ambulance', 'firetruck', 'police', 'traffic']
    
    # Detectar dispositivo
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Dispositivo: {device}")
    
    # Buscar checkpoint (prioridad: model_history entrenado completo)
    checkpoint = None
    for ck_name in ['outputs/model_history.pt', 'outputs/best_model_smoke.pt']:
        if Path(ck_name).exists():
            checkpoint = ck_name
            break
    
    if checkpoint is None:
        print("❌ Error: No se encontró ningún checkpoint en outputs/")
        print("   Ejecuta primero el notebook para entrenar el modelo.")
        sys.exit(1)
    
    print(f"📦 Cargando modelo desde: {checkpoint}")
    model = load_model(checkpoint, device, num_classes=len(CLASSES))
    print("✅ Modelo cargado exitosamente")
    print()
    print("🎤 Iniciando captura de audio en tiempo real MEJORADA...")
    print(f"   Captura cada: {DURATION}s")
    print(f"   Sample rate: {SAMPLE_RATE} Hz")
    print(f"   Clases: {', '.join(CLASSES)}")
    print()
    print("💡 Tips para mejores resultados:")
    print("   1. Reproduce el audio del celular con VOLUMEN ALTO")
    print("   2. Coloca el celular MUY CERCA del micrófono")
    print("   3. Minimiza ruido ambiente")
    print("   4. Usa audios claros de sirenas (no videos con música/voz)")
    print()
    print("   Presiona Ctrl+C para detener")
    print("-" * 70)
    
    # Historial de predicciones para suavizado
    prediction_history = []
    history_size = 2
    
    try:
        iteration = 0
        while True:
            iteration += 1
            
            # Capturar segmento de 5 segundos (EXACTO como entrenamiento)
            audio = sd.rec(int(SAMPLE_RATE * DURATION), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
            sd.wait()
            audio = audio.flatten()
            
            # Calcular energía del audio capturado
            energy = compute_rms_energy(audio)
            energy_db = 20 * np.log10(energy + 1e-10)
            
            # Mostrar nivel de audio
            energy_bar = "█" * max(1, int((energy_db + 40) / 2))  # Escala visual
            print(f"\n[{iteration:03d}] 🎵 Nivel: [{energy_db:+5.1f} dB] {energy_bar}", end='')
            
            # Solo predecir si hay energía suficiente (hay sonido real)
            if energy < ENERGY_THRESHOLD:
                print(" ⚠️  Silencio/ruido bajo — esperando sonido...", flush=True)
                time.sleep(0.5)
                continue
            
            # Predecir usando el audio de 5 segundos completo
            pred_class, probs = predict(model, audio, device, CLASSES, SAMPLE_RATE)
            
            # Agregar a historial para suavizado
            prediction_history.append((pred_class, probs))
            if len(prediction_history) > history_size:
                prediction_history.pop(0)
            
            # Calcular predicción promediada
            avg_probs = np.mean([p for _, p in prediction_history], axis=0)
            avg_pred_idx = avg_probs.argmax()
            avg_pred_class = CLASSES[avg_pred_idx]
            
            # Mostrar resultado con indicador de confianza
            confidence = avg_probs[avg_pred_idx] * 100
            confidence_emoji = "🟢" if confidence > 50 else "🟡" if confidence > 30 else "🔴"
            
            print(f"\n      {confidence_emoji} Predicción: {avg_pred_class.upper()} (confianza: {confidence:.1f}%)")
            
            # Mostrar barras de probabilidades promediadas
            print("      📊 Probabilidades suavizadas:")
            for i, c in enumerate(CLASSES):
                bar = "█" * int(avg_probs[i] * 40)
                marker = " ◄◄◄" if i == avg_pred_idx else ""
                print(f"         {c:12s} [{avg_probs[i]*100:5.1f}%] {bar}{marker}")
            
            # Pausa breve antes de la siguiente captura
            time.sleep(0.5)
            
    except KeyboardInterrupt:
        print("\n\n👋 Demo finalizada. ¡Gracias!")
        sys.exit(0)


if __name__ == '__main__':
    main()
