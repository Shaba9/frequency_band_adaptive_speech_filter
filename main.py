import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, istft
import matplotlib.pyplot as plt
import os

# =====================================
# Configuration (TUNED FOR RESTAURANT)
# =====================================
INPUT_FILE = "sp28_restaurant_sn10.wav"
OUTPUT_FILE = "outputs/output_enhanced.wav"

NOISE_DURATION_SEC = 0.5
NFFT = 1024
HOP = 256

TARGET_RMS_DB = -10    # Volume of audio output
EPS = 1e-10

os.makedirs("outputs", exist_ok=True)

# =====================================
# Utility functions
# =====================================
def rms_normalize(x, target_db):
    rms = np.sqrt(np.mean(x**2))
    target_rms = 10 ** (target_db / 20)
    return x * (target_rms / (rms + EPS))

def soft_compressor(x, threshold=0.3, ratio=4):
    """
    Simple speech compressor
    """
    y = np.copy(x)
    over = np.abs(x) > threshold
    y[over] = np.sign(x[over]) * (
        threshold + (np.abs(x[over]) - threshold) / ratio
    )
    return y

# =====================================
# Load audio
# =====================================
fs, signal = wavfile.read(INPUT_FILE)

if signal.ndim > 1:
    signal = signal[:, 0]

signal = signal.astype(np.float32)
signal /= np.max(np.abs(signal) + EPS)

# =====================================
# STFT
# =====================================
f, t, Zxx = stft(
    signal,
    fs=fs,
    nperseg=NFFT,
    noverlap=NFFT - HOP,
    boundary=None
)

mag = np.abs(Zxx)
phase = np.angle(Zxx)
power = mag**2

# =====================================
# Noise estimation
# =====================================
num_noise_frames = max(1, int(NOISE_DURATION_SEC * fs / HOP))
noise_power = np.mean(power[:, :num_noise_frames], axis=1, keepdims=True)

# =====================================
# Posterior SNR
# =====================================
snr_post = power / (noise_power + EPS)

# =====================================
# Over-subtracted Wiener gain (KEY TUNING)
# =====================================
alpha = 1.5   # stronger noise suppression
beta = 0.6    # preserve speech presence

gain = (snr_post / (snr_post + alpha)) ** beta
gain = np.clip(gain, 0.02, 1.0)

# =====================================
# Frequency-dependent suppression (restaurant-specific)
# =====================================
for i, freq in enumerate(f):
    if freq < 300:
        gain[i, :] *= 0.05    # kill rumble
    elif freq < 500:
        gain[i, :] *= 0.4
    elif freq > 3500:
        gain[i, :] *= 0.6

# =====================================
# Temporal smoothing (VERY important)
# =====================================
for i in range(1, gain.shape[1]):
    gain[:, i] = 0.8 * gain[:, i-1] + 0.2 * gain[:, i]

# =====================================
# Apply enhancement
# =====================================
Zxx_enhanced = gain * mag * np.exp(1j * phase)

# =====================================
# ISTFT
# =====================================
_, enhanced = istft(
    Zxx_enhanced,
    fs=fs,
    nperseg=NFFT,
    noverlap=NFFT - HOP,
    boundary=None
)

enhanced = enhanced[:len(signal)]

# =====================================
# Loudness recovery (THIS FIXES LOW VOLUME)
# =====================================
enhanced = rms_normalize(enhanced, TARGET_RMS_DB)
enhanced = soft_compressor(enhanced, threshold=0.15, ratio=3)

# Final peak safety
enhanced /= np.max(np.abs(enhanced) + EPS)

# =====================================
# Save
# =====================================
wavfile.write(
    OUTPUT_FILE,
    fs,
    enhanced.astype(np.float32)
)

print("✅ Restaurant-tuned enhancement complete")
print("➡ Output is now significantly louder and clearer")
print(f"Saved as: {OUTPUT_FILE}")

# =====================================
# Save spectrograms (RESTORED)
# =====================================

plt.figure(figsize=(10, 4))
plt.specgram(signal, Fs=fs, NFFT=1024, noverlap=512, cmap="inferno")
plt.title("Input Noisy Signal Spectrogram")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.colorbar(label="Intensity (dB)")
plt.tight_layout()
plt.savefig("outputs/noisy_spectrogram.png")
plt.close()

plt.figure(figsize=(10, 4))
plt.specgram(enhanced, Fs=fs, NFFT=1024, noverlap=512, cmap="inferno")
plt.title("Enhanced Speech Spectrogram")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.colorbar(label="Intensity (dB)")
plt.tight_layout()
plt.savefig("outputs/enhanced_spectrogram.png")
plt.close()

print("📊 Spectrograms saved to outputs/")