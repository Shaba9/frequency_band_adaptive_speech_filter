
# Frequency-Band Adaptive Speech Filter Simulator

This project simulates cochlear-like frequency band processing and adaptive filtering to improve speech clarity in noisy environments.

## Features
- Frequency-band decomposition using FFT
- Adaptive band weighting based on SNR
- Signal reconstruction
- Quantitative metrics (SNR improvement)
- Visualizations (spectrograms, band energy)

## Requirements
- Python 3.9+
- numpy
- scipy
- matplotlib

## Usage
Place a WAV file named `input.wav` in the project directory and run:

```bash
python main.py
```

Outputs:
- `output_filtered.wav`
- Plots saved in `outputs/`
