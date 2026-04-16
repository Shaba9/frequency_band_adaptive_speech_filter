
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, istft
import matplotlib.pyplot as plt
import os

# Ensure output directory
os.makedirs('outputs', exist_ok=True)

# Load audio
fs, signal = wavfile.read('input.wav')
if signal.ndim > 1:
    signal = signal[:,0]
signal = signal.astype(float) / np.max(np.abs(signal))

# Add noise for testing
def add_noise(signal, snr_db=0):
    signal_power = np.mean(signal**2)
    noise_power = signal_power / (10**(snr_db/10))
    noise = np.random.normal(0, np.sqrt(noise_power), signal.shape)
    return signal + noise

noisy_signal = add_noise(signal, snr_db=0)

# STFT
f, t, Zxx = stft(noisy_signal, fs=fs, nperseg=1024)

# Define speech-relevant frequency band (300-3400 Hz)
band_mask = (f >= 300) & (f <= 3400)

# Adaptive filtering
power = np.abs(Zxx)**2
band_power = np.mean(power[band_mask, :])
total_power = np.mean(power)
weight = band_power / total_power

Zxx_filtered = Zxx.copy()
Zxx_filtered[~band_mask, :] *= (1-weight)

# Reconstruction
_, filtered_signal = istft(Zxx_filtered, fs=fs)
filtered_signal /= np.max(np.abs(filtered_signal))

# Save output
wavfile.write('outputs/output_filtered.wav', fs, filtered_signal.astype(np.float32))

# Compute SNR

def compute_snr(clean, test):
    min_len = min(len(clean), len(test))
    clean = clean[:min_len]
    test = test[:min_len]

    noise = test - clean
    return 10 * np.log10(np.mean(clean**2) / np.mean(noise**2))

snr_before = compute_snr(signal, noisy_signal)
snr_after = compute_snr(signal, filtered_signal)

# Plot spectrograms
plt.figure(figsize=(10,4))
plt.specgram(noisy_signal, Fs=fs)
plt.title(f'Noisy Signal Spectrogram (SNR={snr_before:.2f} dB)')
plt.savefig('outputs/noisy_spectrogram.png')
plt.close()

plt.figure(figsize=(10,4))
plt.specgram(filtered_signal, Fs=fs)
plt.title(f'Filtered Signal Spectrogram (SNR={snr_after:.2f} dB)')
plt.savefig('outputs/filtered_spectrogram.png')
plt.close()

# Print results
print(f'SNR before filtering: {snr_before:.2f} dB')
print(f'SNR after filtering: {snr_after:.2f} dB')
