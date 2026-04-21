# Basic libraries
import numpy as np
import pandas as pd

# Visualization libraries
import matplotlib.pyplot as plt
import seaborn as sns

# FFT analysis libraries
from scipy.fft import fft, fftfreq

def analyze_sample_fft(time_array, flow_signal, sample_name, sampling_rate=1.0, detrend=False):

    # Remove DC component (detrend) if requested
    if detrend:
        flow_signal_detrended = flow_signal - np.mean(flow_signal)
    else:
        flow_signal_detrended = flow_signal.copy()
    
    # Calculate sampling parameters
    N = len(flow_signal_detrended)
    dt = 1.0 / sampling_rate
    
    # Calculate FFT
    fft_result = fft(flow_signal_detrended)
    freqs = fftfreq(N, dt)
    
    # Get magnitude spectrum (keep only positive frequencies)
    positive_freq_mask = freqs > 0
    freqs_positive = freqs[positive_freq_mask]
    magnitude_spectrum = np.abs(fft_result[positive_freq_mask])
    
    # Find fundamental frequency
    low_freq_mask = (freqs_positive >= 0.005) & (freqs_positive <= 0.5)
    low_freq_range = freqs_positive[low_freq_mask]
    low_freq_magnitudes = magnitude_spectrum[low_freq_mask]
    
    # Find the peak (fundamental frequency)
    fundamental_idx = np.argmax(low_freq_magnitudes)
    fundamental_freq = low_freq_range[fundamental_idx]
    fundamental_magnitude = low_freq_magnitudes[fundamental_idx]
    
    # Function to find harmonic peak near target frequency
    def find_harmonic_peak(target_freq, search_window=None):
        if search_window is None:
            search_window = max(0.002, fundamental_freq * 0.2)
            
        freq_mask = (freqs_positive >= target_freq - search_window) & (freqs_positive <= target_freq + search_window)
        
        masked_freqs = freqs_positive[freq_mask]
        masked_magnitudes = magnitude_spectrum[freq_mask]
        
        peak_idx = np.argmax(masked_magnitudes)
        return masked_freqs[peak_idx], masked_magnitudes[peak_idx]
    
    # Extract harmonics (1st through 10th)
    harmonics = {}
    harmonic_numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    
    for harmonic_num in harmonic_numbers:
        if harmonic_num == 1:
            actual_freq = fundamental_freq
            magnitude = fundamental_magnitude
        else:
            target_freq = harmonic_num * fundamental_freq
            actual_freq, magnitude = find_harmonic_peak(target_freq)
        
        harmonics[f'H{harmonic_num}'] = {
            'harmonic_number': harmonic_num,
            'target_frequency': harmonic_num * fundamental_freq,
            'actual_frequency': actual_freq,
            'magnitude': magnitude,
            'magnitude_ratio': magnitude / fundamental_magnitude if fundamental_magnitude > 0 else 0
        }
    
    # Calculate total harmonic distortion
    total_harmonic_distortion = 0
    if harmonics['H1']['magnitude'] > 0:
        harmonics_sum = sum(harmonics[h]['magnitude']**2 for h in ['H2', 'H3', 'H4', 'H5', 'H6', 'H7', 'H8', 'H9', 'H10'] if harmonics[h]['magnitude'] > 0)
        total_harmonic_distortion = np.sqrt(harmonics_sum) / harmonics['H1']['magnitude']
    
    return {
        'sample_name': sample_name,
        'fundamental_frequency': fundamental_freq,
        'fundamental_magnitude': fundamental_magnitude,
        'total_harmonic_distortion': total_harmonic_distortion,
        'harmonics': harmonics,
        'fft_freqs': freqs_positive,
        'fft_magnitude': magnitude_spectrum
    }