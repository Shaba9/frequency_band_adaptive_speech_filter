import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, istft
import matplotlib.pyplot as plt
import os

# ---------------------------
# Configuration
# ---------------------------
INPUT_FILE = "sp27_restaurant_sn10.wav"
OUTPUT_FILE = "outputs/output_enhanced.wav"
NOISE_DURATION_SEC = 0.5   # assumed noise-only segment
NFFT = 1024
HOP = 256
EPS = 1e-10

os.makedirs("outputs", exist_ok=True)

# ---------------------------
# Load audio
# ---------------------------
fs, signal = wavfile.read(INPUT_FILE)

if signal.ndim > 1:
    signal = signal[:, 0]

signal = signal.astype(np.float32)
signal /= np.max(np.abs(signal) + EPS)

# ---------------------------
# STFT
# ---------------------------
f, t, Zxx = stft(
    signal,
    fs=fs,
    nperseg=NFFT,
    noverlap=NFFT - HOP,
    boundary=None
)

magnitude = np.abs(Zxx)
phase = np.angle(Zxx)
power = magnitude ** 2

# ---------------------------
# Noise power estimation
# ---------------------------
num_noise_frames = int(NOISE_DURATION_SEC * fs / HOP)
num_noise_frames = max(1, num_noise_frames)

noise_power = np.mean(power[:, :num_noise_frames], axis=1, keepdims=True)

# ---------------------------
# A‑posteriori SNR
# ---------------------------
snr_post = power / (noise_power + EPS)

# ---------------------------
# Wiener‑style gain (soft mask)
# ---------------------------
gain = snr_post / (snr_post + 1.0)

# Optional floor to reduce musical noise
gain = np.maximum(gain, 0.05)

# ---------------------------
# Apply speech‑band emphasis (optional but helpful)
# ---------------------------
speech_band = (f >= 300) & (f <= 3400)
gain[~speech_band, :] *= 0.5

# ---------------------------
# Reconstruct enhanced STFT
# ---------------------------
Zxx_enhanced = gain * magnitude * np.exp(1j * phase)

# ---------------------------
# ISTFT
# ---------------------------
_, enhanced_signal = istft(
    Zxx_enhanced,
    fs=fs,
    nperseg=NFFT,
    noverlap=NFFT - HOP,
    input_onesided=True,
    boundary=None
)

enhanced_signal = enhanced_signal[:len(signal)]
enhanced_signal /= np.max(np.abs(enhanced_signal) + EPS)

wavfile.write(OUTPUT_FILE, fs, enhanced_signal.astype(np.float32))

# ---------------------------
# SNR computation
# ---------------------------
def compute_snr(clean, test):
    min_len = min(len(clean), len(test))
    clean = clean[:min_len]
    test = test[:min_len]
    noise = test - clean
    return 10 * np.log10(np.mean(clean**2) / (np.mean(noise**2) + EPS))

# NOTE: clean unavailable in real life
snr_before = compute_snr(signal, signal)
snr_after = compute_snr(signal, enhanced_signal)

# ---------------------------
# Visualization
# ---------------------------
plt.figure(figsize=(10, 4))
plt.specgram(signal, Fs=fs)
plt.title("Original / Noisy Signal")
plt.savefig("outputs/noisy_spectrogram.png")
plt.close()

plt.figure(figsize=(10, 4))
plt.specgram(enhanced_signal, Fs=fs)
plt.title("Enhanced Speech Output")
plt.savefig("outputs/enhanced_spectrogram.png")
plt.close()

print("Processing complete.")
print(f"Enhanced output saved to: {OUTPUT_FILE}")