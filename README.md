# Physics-Informed Viscosity Prediction Using FFT Analysis (PEPV_FFT)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/) [![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT) [![Status](https://img.shields.io/badge/Status-Active-success)](#)

A sophisticated physics-informed machine learning system for real-time viscosity prediction of unknown liquids using fast Fourier transform (FFT) analysis of peristaltic pump flow signals. This project represents cutting-edge research in automated liquid characterization for self-driving laboratories and drug discovery applications.

![Physics Informed AI Model](Image/Peristaltic_pump_Physic_informed_AI_Model.png)

---

## 🔬 Project Overview

### Concept
This system combines advanced peristaltic pump technology with AI-powered signal analysis to predict liquid viscosities in real-time without direct sampling. The approach leverages the physics-informed relationship between flow patterns and fluid viscosity through harmonic analysis of pump-generated flow signals.

### Key Innovation
- **Physics-Informed ML**: Uses harmonic frequencies and amplitudes from FFT analysis as features for viscosity prediction
- **Real-Time Analysis**: Processes flow signals in real-time during pumping operations
- **Non-Invasive Measurement**: Predicts viscosity without interrupting the liquid handling process
- **Self-Driving Lab Integration**: Designed for automated laboratory workflows

![FFT Analysis](Image/FFT_Analysis.png)

---

## 🏗️ System Architecture

The PEPV_FFT system consists of three main components working in synergy:

### 1. Custom Peristaltic Pump System
- **Repository**: [mahdi-rstgr/Persitaltic_Pump](https://github.com/mahdi-rstgr/Persitaltic_Pump)
- **Hardware**: Arduino Uno with CNC shield controlling 4x NEMA 17 stepper motors
- **Design**: Novel geared peristaltic mechanism with planetary gear assembly
- **Key Features**:
  - Increased torque capacity for high-viscosity liquids (1-60,000 cP)
  - Consistent roller compression across viscosity range
  - Multi-channel operation with precise flow control
  - 3D-printable mechanical components with parametric CAD generation

![Peristaltic Pump Exploded View](Image/Peristaltic_pump_exploded_view.png)

### 2. FlowRate Sensor System
- **Repository**: [mahdi-rstgr/Flowrate_sensor](https://github.com/mahdi-rstgr/Flowrate_sensor)
- **Hardware**: ESP8266-based multi-sensor monitoring system
- **Sensors**: Up to 4x SLF3X flow sensors with I2C multiplexing
- **Key Features**:
  - Real-time flow monitoring at 20 Hz sampling rate
  - Web-based dashboard with live visualization
  - Automatic data recording and CSV export
  - Memory management with storage optimization

### 3. Physics-Informed AI Analysis Engine
- **Implementation**: Jupyter notebooks with comprehensive FFT analysis
- **Signal Processing**: Advanced harmonic decomposition with up to 10 harmonics
- **Machine Learning**: Viscosity prediction models using harmonic features
- **Key Features**:
  - Corrected FFT analysis with adaptive frequency detection
  - Both odd and even harmonic analysis for improved accuracy
  - Detrending capabilities and signal validation
  - Comprehensive correlation analysis

![UI Interface](Image/UI_PEPV.png)

---

## 📊 Technical Specifications

### Measurement Capabilities
| Parameter | Range | Accuracy |
|-----------|-------|----------|
| **Viscosity Range** | 1 - 60,000 cP | Physics-informed ML prediction |
| **Flow Rate Detection** | Sensor dependent | ±2% (typical SLF3X) |
| **Sampling Rate** | 20 Hz | Real-time continuous |
| **Harmonics Analyzed** | H1 - H10 | Fundamental + 9 harmonics |
| **Frequency Resolution** | 0.001 Hz | Adaptive window detection |

### System Performance
- **Real-Time Processing**: < 1s analysis time per sample
- **Data Storage**: Automatic CSV export with timestamp precision
- **Network Connectivity**: WiFi-enabled remote monitoring
- **Prediction Accuracy**: Validated against known viscosity standards

---

## 🚀 Quick Start Guide

### Hardware Setup
1. **Assemble Peristaltic Pump**:
   ```bash
   git clone https://github.com/mahdi-rstgr/Persitaltic_Pump.git
   # Follow hardware assembly guide
   # Upload Arduino firmware from Software/PumpControlSystem/
   ```

2. **Configure Flow Sensor**:
   ```bash
   git clone https://github.com/mahdi-rstgr/Flowrate_sensor.git
   # Configure WiFi settings in ESP8266 code
   # Upload to ESP8266 and connect flow sensors
   ```

### Software Installation
1. **Clone This Repository**:
   ```bash
   git clone https://github.com/mahdi-rstgr/PEPV_FFT.git
   cd PEPV_FFT
   ```

2. **Install Dependencies**:
   ```bash
   pip install pandas numpy matplotlib scipy seaborn jupyter
   ```

3. **Run Analysis Notebooks**:
   ```bash
   jupyter notebook data_analysis_fft_v7.ipynb
   ```

---

## 📁 Project Structure

```
PEPV_FFT/
├── Data/                          # Dataset and results
│   ├── silicone_samples_v2.csv   # Clean dataset (633 samples)
│   ├── harmonic_viscosity_analysis_v7_results.csv # Analysis results
│   └── *.csv                     # Additional datasets
├── Image/                         # Documentation images
│   ├── FFT_Analysis.png          # FFT visualization
│   ├── UI_PEPV.png               # User interface
│   ├── Peristaltic_pump_exploded_view.png
│   └── Peristaltic_pump_Physic_informed_AI_Model.png
├── data_analysis_fft_v7.ipynb    # Main FFT analysis (latest)
├── harmonic_ml_v2.ipynb          # Machine learning implementation
├── harmonic_ml.ipynb             # ML model development
└── README.md                     # This file
```

---

## 🔬 Scientific Methodology

### Signal Processing Pipeline

1. **Data Acquisition**:
   - Continuous flow monitoring during pump operation
   - 20 Hz sampling with 0.5s recording intervals
   - Multi-sensor data collection for validation

2. **FFT Analysis** (`data_analysis_fft_v7.ipynb`):
   ```python
   def analyze_sample_fft(time_array, flow_signal, sample_name, sampling_rate=2.0):
       # Comprehensive FFT analysis with harmonic extraction
       # Returns fundamental frequency and harmonics H1-H10
       # Includes time-domain reconstruction and validation
   ```

3. **Feature Extraction**:
   - **Fundamental Frequency**: Primary pump oscillation
   - **Harmonic Magnitudes**: H1-H10 amplitude analysis
   - **Harmonic Ratios**: Relative harmonic content
   - **Total Harmonic Distortion**: Signal quality metric
   - **Phase Analysis**: Time-domain characteristics

4. **Physics-Informed Modeling**:
   - Correlates harmonic content with fluid viscosity
   - Accounts for pump mechanics and flow physics
   - Validates against known viscosity standards

### Key Findings

From analysis of 633 samples across viscosity range 1-60,000 cP:

- **Strong Correlations**: Multiple harmonic features show significant correlation with viscosity
- **Frequency Dependence**: Fundamental frequency inversely related to viscosity
- **Harmonic Content**: Even and odd harmonics provide complementary information
- **Prediction Accuracy**: Physics-informed features enable robust viscosity estimation

![FFT Analysis Results](Image/FFT_Analysis2.png)

---

## 🔧 Hardware Components

### 1. Peristaltic Pump Assembly
- **Controller**: Arduino Uno with CNC shield
- **Motors**: 4x NEMA 17 stepper motors
- **Drivers**: DRV8825 stepper drivers
- **Mechanical System**: 3D-printed planetary gear assembly
- **Power**: 12V, 1.5A supply

### 2. Flow Sensor Network
- **Controller**: ESP8266 development board
- **Sensors**: Up to 4x SLF3X flow sensors (Sensirion)
- **Multiplexer**: TCA9548A I2C multiplexer
- **Connectivity**: WiFi with web-based interface

### 3. Integration Interface
- **Communication**: Serial USB (pump) + WiFi (sensors)
- **Synchronization**: Software-based timing coordination
- **Data Fusion**: Real-time signal correlation

---

## 📈 Analysis Results

### Dataset Information
- **Source**: `Data/silicone_samples_v2.csv` (Clean dataset)
- **Samples**: 633 measurements
- **Duration**: 316 seconds per sample
- **Sampling Rate**: 2 Hz (0.5s intervals)
- **Viscosity Range**: 1-60,000 cP

### FFT Analysis Performance
- **Success Rate**: 100% (clean dataset)
- **Harmonic Detection**: H1-H10 comprehensive analysis
- **Frequency Range**: 0.005-0.5 Hz (pump operation range)
- **Signal Quality**: Automated validation and error handling

### Machine Learning Results
Detailed viscosity prediction models available in:
- `harmonic_ml_v2.ipynb`: Advanced ML implementation
- `harmonic_ml.ipynb`: Model development and validation

---

## 🎯 Applications

### Self-Driving Laboratory Integration
- **Automated Liquid Characterization**: Real-time viscosity determination
- **Quality Control**: Continuous monitoring of fluid properties
- **Process Optimization**: Adaptive pumping based on viscosity feedback
- **Data Logging**: Comprehensive experimental documentation

### Research Applications
- **Pharmaceutical Development**: Drug formulation characterization
- **Materials Science**: Polymer and composite fluid analysis
- **Chemical Processing**: Real-time rheological monitoring
- **Biomedical Research**: Biological fluid characterization

---

## 🚀 Future Development

### Planned Enhancements
- **Extended Viscosity Range**: Validation for extreme viscosities
- **Temperature Compensation**: Multi-parameter fluid characterization
- **Cloud Integration**: Remote monitoring and data analytics
- **Edge AI Implementation**: On-device machine learning inference

### Research Directions
- **Multi-Modal Sensing**: Integration of pressure and temperature sensors
- **Advanced ML Models**: Deep learning for complex fluid behaviors
- **Real-Time Feedback Control**: Closed-loop viscosity-based pumping
- **Standardization**: Development of calibration protocols

---

## 👥 Development Team

**Lead Researcher**: Dr. Mahdi Rastegardoost
- **Institution**: Acceleration Consortium - Formulation, University of Toronto
- **Research Focus**: Self-driving laboratories for drug discovery and formulation
- **GitHub**: [mahdi-rstgr](https://github.com/mahdi-rstgr)

### Repository Links
- **Peristaltic Pump**: [mahdi-rstgr/Persitaltic_Pump](https://github.com/mahdi-rstgr/Persitaltic_Pump)
- **Flow Sensor System**: [mahdi-rstgr/Flowrate_sensor](https://github.com/mahdi-rstgr/Flowrate_sensor)
- **PEPV_FFT Analysis**: [mahdi-rstgr/PEPV_FFT](https://github.com/mahdi-rstgr/PEPV_FFT)

---

## 🏢 Institutional Support

**Acceleration Consortium - Formulation**  
University of Toronto  
https://acceleration.utoronto.ca/

*Mission: Developing self-driving laboratories for accelerated drug discovery and formulation development through AI-powered automation and characterization.*

---

## 📚 Citation

If you use this work in your research, please cite:

```bibtex
@misc{rastegardoost2024pepv,
  title={Physics-Informed Viscosity Prediction Using FFT Analysis of Peristaltic Flow Signals},
  author={Rastegardoost, Mahdi},
  year={2024},
  institution={Acceleration Consortium, University of Toronto},
  url={https://github.com/mahdi-rstgr/PEPV_FFT}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

### Development Guidelines
- Follow PEP 8 coding standards for Python
- Include comprehensive documentation for new features
- Add test coverage for algorithmic components
- Update README.md with interface changes

---

## 📞 Contact

For questions, collaborations, or technical support:

- **GitHub Issues**: [Create an issue](https://github.com/mahdi-rstgr/PEPV_FFT/issues)
- **Email**: [Contact via institution](https://acceleration.utoronto.ca/)
- **Research Gate**: [Dr. Mahdi Rastegardoost](https://www.researchgate.net/)

---

*This project represents innovative research in automated liquid characterization for next-generation laboratory automation and drug discovery applications.*