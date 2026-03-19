"""
Helper functions for processing 4-roller peristaltic pump flow rate signals
to determine liquid viscosity via FFT analysis.
"""

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter
from scipy.fft import fft, fftfreq
import matplotlib.pyplot as plt


def data_input_cleaning(data, median_kernel_size=3, smooth_window_size=5):
    """
    Step 1: Data Input & Cleaning
    
    Parameters:
    -----------
    data : array_like
        300-point time-series flow rate signal (1 Hz sampling)
    median_kernel_size : int, default=3
        Kernel size for median filter to remove outliers
    smooth_window_size : int, default=5
        Window size for moving average smoothing
        
    Returns:
    --------
    dict : Dictionary containing:
        - 'cleaned_data': Data after median filter
        - 'smoothed_data': Smoothed copy for anchor search
    """
    # Apply median filter to remove random sensor spikes
    cleaned_data = median_filter(data, size=median_kernel_size)
    
    # Create smoothed copy using moving average for anchor search
    # Using uniform filter for 5-point moving average
    smoothed_data = np.convolve(cleaned_data, np.ones(smooth_window_size)/smooth_window_size, mode='same')
    
    return {
        'cleaned_data': cleaned_data,
        'smoothed_data': smoothed_data
    }


def robust_alignment_detrending(data, smoothed_data):
    """
    Step 2: Robust Alignment & Detrending
    
    Parameters:
    -----------
    data : array_like
        Original cleaned data
    smoothed_data : array_like
        Smoothed copy for peak finding
        
    Returns:
    --------
    dict : Dictionary containing:
        - 'normalized_data': Data divided by its mean
        - 'detrended_data': Normalized data minus 1.0
        - 'aligned_data': Peak-centered data via circular shift
        - 'peak_index': Index of maximum value in smoothed data
    """
    # Normalization: divide by mean
    normalized_data = data / np.mean(data)
    
    # Detrend: subtract 1.0 so signal oscillates around zero
    detrended_data = normalized_data - 1.0
    
    # Peak-centering: find max in smoothed copy and circular shift
    peak_index = np.argmax(smoothed_data)
    aligned_data = np.roll(detrended_data, -peak_index)
    
    return {
        'normalized_data': normalized_data,
        'detrended_data': detrended_data,
        'aligned_data': aligned_data,
        'peak_index': peak_index
    }


def signal_transformation_fft(aligned_data, target_length=512):
    """
    Step 3: Signal Transformation (FFT)
    
    Parameters:
    -----------
    aligned_data : array_like
        300-point aligned signal
    target_length : int, default=512
        Target length for zero-padding
        
    Returns:
    --------
    dict : Dictionary containing:
        - 'windowed_signal': Hann-windowed signal
        - 'padded_signal': Zero-padded signal
        - 'magnitude_spectrum': Magnitude spectrum from FFT
        - 'frequencies': Frequency bins (positive only)
    """
    # Apply Hann window
    hann_window = np.hanning(len(aligned_data))
    windowed_signal = aligned_data * hann_window
    
    # Zero-padding to target length
    padded_signal = np.zeros(target_length)
    padded_signal[:len(windowed_signal)] = windowed_signal
    
    # Compute FFT
    fft_result = fft(padded_signal)
    magnitude_spectrum = np.abs(fft_result)
    
    # Calculate frequency bins and keep only positive frequencies
    freq_bins = fftfreq(target_length, d=1.0)  # d=1.0 for 1 Hz sampling
    
    # Keep only positive frequencies (first half)
    n_positive = target_length // 2
    positive_frequencies = freq_bins[:n_positive]
    positive_magnitudes = magnitude_spectrum[:n_positive]
    
    return {
        'windowed_signal': windowed_signal,
        'padded_signal': padded_signal,
        'magnitude_spectrum': positive_magnitudes,
        'frequencies': positive_frequencies
    }


def harmonic_extraction(frequencies, magnitudes, f1_range=(0.060, 0.074), window_width=0.01):
    """
    Step 4: Harmonic Extraction (Search Windows)
    
    Parameters:
    -----------
    frequencies : array_like
        Positive frequency bins
    magnitudes : array_like
        Magnitude spectrum (positive frequencies only)
    f1_range : tuple, default=(0.060, 0.074)
        Frequency range to search for fundamental frequency
    window_width : float, default=0.01
        Search window width (±) for harmonics in Hz
        
    Returns:
    --------
    dict : Dictionary containing:
        - 'f1_actual': Actual fundamental frequency
        - 'M1': Magnitude of fundamental
        - 'f3_actual': Actual 3rd harmonic frequency
        - 'M3': Magnitude of 3rd harmonic
        - 'f5_actual': Actual 5th harmonic frequency
        - 'M5': Magnitude of 5th harmonic
        - 'f1_index': Index of fundamental peak
        - 'f3_index': Index of 3rd harmonic peak
        - 'f5_index': Index of 5th harmonic peak
    """
    
    # Find fundamental frequency (f1) in specified range
    f1_mask = (frequencies >= f1_range[0]) & (frequencies <= f1_range[1])
    f1_search_magnitudes = magnitudes[f1_mask]
    f1_search_frequencies = frequencies[f1_mask]
    
    if len(f1_search_magnitudes) == 0:
        raise ValueError(f"No frequencies found in range {f1_range}")
    
    # Find peak in fundamental range
    f1_peak_idx_local = np.argmax(f1_search_magnitudes)
    f1_actual = f1_search_frequencies[f1_peak_idx_local]
    M1 = f1_search_magnitudes[f1_peak_idx_local]
    f1_index = np.where(frequencies == f1_actual)[0][0]
    
    # Find 3rd harmonic around 3 * f1_actual
    f3_expected = 3 * f1_actual
    f3_mask = (frequencies >= f3_expected - window_width) & (frequencies <= f3_expected + window_width)
    f3_search_magnitudes = magnitudes[f3_mask]
    f3_search_frequencies = frequencies[f3_mask]
    
    if len(f3_search_magnitudes) > 0:
        f3_peak_idx_local = np.argmax(f3_search_magnitudes)
        f3_actual = f3_search_frequencies[f3_peak_idx_local]
        M3 = f3_search_magnitudes[f3_peak_idx_local]
        f3_index = np.where(frequencies == f3_actual)[0][0]
    else:
        f3_actual = f3_expected
        M3 = 0
        f3_index = None
    
    # Find 5th harmonic around 5 * f1_actual
    f5_expected = 5 * f1_actual
    f5_mask = (frequencies >= f5_expected - window_width) & (frequencies <= f5_expected + window_width)
    f5_search_magnitudes = magnitudes[f5_mask]
    f5_search_frequencies = frequencies[f5_mask]
    
    if len(f5_search_magnitudes) > 0:
        f5_peak_idx_local = np.argmax(f5_search_magnitudes)
        f5_actual = f5_search_frequencies[f5_peak_idx_local]
        M5 = f5_search_magnitudes[f5_peak_idx_local]
        f5_index = np.where(frequencies == f5_actual)[0][0]
    else:
        f5_actual = f5_expected
        M5 = 0
        f5_index = None
    
    return {
        'f1_actual': f1_actual,
        'M1': M1,
        'f3_actual': f3_actual,
        'M3': M3,
        'f5_actual': f5_actual,
        'M5': M5,
        'f1_index': f1_index,
        'f3_index': f3_index,
        'f5_index': f5_index
    }


def complete_fft_analysis(raw_data):
    """
    Complete pipeline for FFT analysis of peristaltic pump flow rate signal.
    
    Parameters:
    -----------
    raw_data : array_like
        300-point time-series flow rate signal (1 Hz sampling)
        
    Returns:
    --------
    dict : Dictionary containing all analysis results
    """
    print("Step 1: Data Input & Cleaning...")
    cleaning_results = data_input_cleaning(raw_data)
    
    print("Step 2: Robust Alignment & Detrending...")
    alignment_results = robust_alignment_detrending(
        cleaning_results['cleaned_data'], 
        cleaning_results['smoothed_data']
    )
    
    print("Step 3: Signal Transformation (FFT)...")
    fft_results = signal_transformation_fft(alignment_results['aligned_data'])
    
    print("Step 4: Harmonic Extraction...")
    harmonic_results = harmonic_extraction(
        fft_results['frequencies'], 
        fft_results['magnitude_spectrum']
    )
    
    # Compile all results
    results = {
        'cleaning': cleaning_results,
        'alignment': alignment_results,
        'fft': fft_results,
        'harmonics': harmonic_results
    }
    
    return results


def plot_analysis_results(raw_data, results, figsize=(15, 12)):
    """
    Plot comprehensive analysis results.
    
    Parameters:
    -----------
    raw_data : array_like
        Original raw data
    results : dict
        Results from complete_fft_analysis
    figsize : tuple
        Figure size for plots
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    fig.suptitle('Peristaltic Pump FFT Analysis Results', fontsize=16)
    
    # Plot 1: Raw vs Cleaned Data
    axes[0, 0].plot(raw_data, 'b-', alpha=0.7, label='Raw Data')
    axes[0, 0].plot(results['cleaning']['cleaned_data'], 'r-', label='Cleaned Data')
    axes[0, 0].plot(results['cleaning']['smoothed_data'], 'g--', label='Smoothed Data')
    axes[0, 0].set_title('Step 1: Data Cleaning')
    axes[0, 0].set_xlabel('Sample Index')
    axes[0, 0].set_ylabel('Flow Rate')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Plot 2: Alignment Process
    axes[0, 1].plot(results['alignment']['detrended_data'], 'b-', alpha=0.7, label='Detrended')
    axes[0, 1].plot(results['alignment']['aligned_data'], 'r-', label='Aligned')
    axes[0, 1].axvline(results['alignment']['peak_index'], color='g', linestyle='--', label=f"Peak at {results['alignment']['peak_index']}")
    axes[0, 1].set_title('Step 2: Alignment & Detrending')
    axes[0, 1].set_xlabel('Sample Index')
    axes[0, 1].set_ylabel('Normalized Flow Rate')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Plot 3: Windowed Signal
    axes[0, 2].plot(results['alignment']['aligned_data'], 'b-', alpha=0.7, label='Aligned')
    axes[0, 2].plot(results['fft']['windowed_signal'], 'r-', label='Hann Windowed')
    axes[0, 2].set_title('Step 3: Windowing')
    axes[0, 2].set_xlabel('Sample Index')
    axes[0, 2].set_ylabel('Amplitude')
    axes[0, 2].legend()
    axes[0, 2].grid(True)
    
    # Plot 4: Full FFT Spectrum
    axes[1, 0].plot(results['fft']['frequencies'], results['fft']['magnitude_spectrum'])
    axes[1, 0].set_title('FFT Magnitude Spectrum')
    axes[1, 0].set_xlabel('Frequency (Hz)')
    axes[1, 0].set_ylabel('Magnitude')
    axes[1, 0].grid(True)
    axes[1, 0].set_xlim(0, 0.5)  # Focus on low frequencies
    
    # Plot 5: Harmonic Details
    f1 = results['harmonics']['f1_actual']
    f3 = results['harmonics']['f3_actual']
    f5 = results['harmonics']['f5_actual']
    M1 = results['harmonics']['M1']
    M3 = results['harmonics']['M3']
    M5 = results['harmonics']['M5']
    
    axes[1, 1].plot(results['fft']['frequencies'], results['fft']['magnitude_spectrum'], 'b-', alpha=0.7)
    axes[1, 1].plot(f1, M1, 'ro', markersize=8, label=f'f1 = {f1:.4f} Hz')
    axes[1, 1].plot(f3, M3, 'go', markersize=8, label=f'f3 = {f3:.4f} Hz')
    axes[1, 1].plot(f5, M5, 'mo', markersize=8, label=f'f5 = {f5:.4f} Hz')
    axes[1, 1].set_title('Step 4: Identified Harmonics')
    axes[1, 1].set_xlabel('Frequency (Hz)')
    axes[1, 1].set_ylabel('Magnitude')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    axes[1, 1].set_xlim(0, 0.4)  # Focus on harmonic region
    
    # Plot 6: Summary Table
    axes[1, 2].axis('off')
    summary_text = f"""
    Analysis Summary:
    
    Fundamental Frequency:
    f1 = {f1:.6f} Hz
    M1 = {M1:.2f}
    
    3rd Harmonic:
    f3 = {f3:.6f} Hz
    M3 = {M3:.2f}
    
    5th Harmonic:
    f5 = {f5:.6f} Hz
    M5 = {M5:.2f}
    
    Harmonic Ratios:
    M3/M1 = {M3/M1:.3f}
    M5/M1 = {M5/M1:.3f}
    """
    axes[1, 2].text(0.1, 0.9, summary_text, transform=axes[1, 2].transAxes, 
                   fontsize=11, verticalalignment='top', fontfamily='monospace')
    
    plt.tight_layout()
    return fig