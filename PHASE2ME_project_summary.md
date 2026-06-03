# Solar Energetic Particle (SEP) Event Prediction Project
## Master's CSE Final Year Project Summary

---

## 🎓 Student Profile
- **Program:** Master of CSE
- **Focus Area:** Deep Learning for Real-Time Problems
- **Domain:** Space Science + Computer Vision/Multimodal Learning
- **Goal:** International research paper publication
- **Requirement:** Unique/rare topic with minimal existing publications

---

## 🎯 Project Overview

### **Project Title:**
"Multimodal Fusion Network for Early Detection of Solar Energetic Particle Events using Magnetogram and EUV Images"

### **Primary Objective:**
Develop a novel deep learning architecture that fuses NASA's SDO magnetogram data with EUV (Extreme Ultraviolet) solar images to predict Solar Energetic Particle (SEP) events 2-6 hours before they impact Earth.

### **Real-World Impact:**
- Protect astronauts in space missions
- Safeguard satellites (prevent millions in damages)
- Prevent GPS/communication disruptions
- Protect power grids from geomagnetic storms

---

## 🔬 Problem Definition

### **What are SEP Events?**
Solar explosions that release extremely fast-moving particles (near light speed) that cause:
- Radiation hazards to astronauts
- Satellite damage
- Communication disruptions
- Power grid failures

### **Timeline of Solar Events:**
1. **Light/Radiation** - arrives in 8 minutes
2. **Energetic Particles (SEP)** - arrives in 20 mins - 2 hours ⚠️ DANGEROUS
3. **Solar Wind/Plasma** - arrives in 1-3 days

### **Prediction Challenge:**
Current models: 60-70% accuracy
Goal: Improve prediction 2-6 hours in advance

---

## 📊 Data Sources (All Free & Open Access)

### **1. SEP Event Catalog:**
- **NASA DONKI** (Database of Notifications, Knowledge, Information)
  - Direct download, no registration
  - SEP event timestamps (2010-2024)
  - 400+ events across solar cycles
  - URL: https://kauai.ccmc.gsfc.nasa.gov/DONKI/

### **2. Magnetogram Images:**
- **SDO/HMI** (Solar Dynamics Observatory / Helioseismic Magnetic Imager)
  - Shows magnetic field on Sun's surface
  - Resolution: 4096×4096 pixels
  - Access: NASA Helioviewer API
  - Data format: FITS files
  - 10+ years of continuous data (2010-present)

### **3. EUV Images:**
- **SDO/AIA** (Atmospheric Imaging Assembly)
  - Shows Sun's corona in ultraviolet
  - Multiple wavelengths: 94Å, 131Å, 171Å, 193Å, 211Å, 304Å
  - Captures solar flares and coronal mass ejections
  - Same access as magnetograms

### **4. Python Library for Data Access:**
- **SunPy** - Solar physics data analysis toolkit
- Automated download scripts
- FITS file processing utilities

---

## 🧠 Technical Approach

### **Why Multimodal?**

**Single Modality Limitations:**
- **Magnetogram only:** Shows WHERE explosion might happen, not WHEN/HOW BIG
- **EUV only:** Shows explosion happening, but TOO LATE

**Multimodal Fusion Advantage:**
- Magnetogram: Pre-explosion stress patterns (early warning signs)
- EUV: Visual confirmation of eruption
- **Together:** Better prediction of particle intensity and arrival time

### **Input Data Structure:**

```
Timeline before SEP event:
├── T-6 hours: Magnetogram sequence (12 images, 30-min intervals)
├── T-6 hours: EUV sequence (12 images, 30-min intervals)
├── T-0 hours: SEP event occurs
└── Goal: Predict at T-6 to T-2 hours

Labels:
- Class 0: No SEP event in next 6 hours
- Class 1: SEP event will occur in next 6 hours
```

---

## 🏗️ Proposed Architecture (Novel Contributions)

### **Innovation Areas:**

#### **Option 1: Cross-Modal Attention Fusion**
```
Two Encoders:
├── CNN/ViT for Magnetogram features
└── CNN/ViT for EUV features

Novel Fusion Module:
├── Cross-attention mechanism
├── Learn which magnetic patterns + EUV patterns together indicate SEP
└── Attention weights show model interpretability

Output:
├── SEP occurrence probability
└── Event intensity prediction
```

#### **Option 2: Temporal Sequence Modeling**
```
├── Process 6-hour sequences (not single snapshots)
├── Use LSTM/Transformer for temporal patterns
├── Capture evolution of magnetic field complexity
└── Track flare development over time
```

#### **Option 3: Physics-Informed Neural Network**
```
├── Add solar physics constraints to loss function
├── Magnetic reconnection equations
├── Plasma energy calculations
└── Guide model with domain knowledge
```

---

## 📚 Literature Review - Key Papers

### **Most Relevant (2024):**
**Hosseinzadeh et al. - "Toward Enhanced Prediction of High-Impact SEP Events"**
- Journal: Space Weather (Wiley)
- Method: Multimodal time series fusion (NOT images)
- Results: 85% SEP detection, 92% no-SEP detection
- **Gap:** Used X-ray time series, NOT magnetogram + EUV image fusion

### **Recent (2025):**
**Abdelkawy et al. - "Forecasting SEP Using Multi-Source Data"**
- Journal: Scientific Reports (Nature)
- Method: Random Forest with flare/CME/radio data
- Results: POD 0.85, FAR 0.30, TSS 0.78
- **Gap:** No image-based deep learning

### **NASA Current Work (2024):**
**NASA Ames - "Forecasting Space Weather Using ML"**
- Using SoHO and SDO data
- Training on Pleiades supercomputer
- Datasets will be made publicly available
- **Gap:** Approach not yet published

### **LSTM Approach (2023):**
**Nedal et al. - "Forecasting SEP with Bi-directional LSTM"**
- Method: Temporal flux prediction
- Shows importance of sequence modeling

---

## 🎯 Research Gap & Unique Contribution

### **What's Missing in Current Research:**
1. ❌ No magnetogram + EUV image fusion for SEP prediction
2. ❌ Limited spatial-temporal modeling (mostly single timestamps)
3. ❌ No cross-modal attention mechanisms
4. ❌ Most use traditional ML (RF, SVM) not deep learning

### **Your Unique Contribution:**
1. ✅ First multimodal image fusion (magnetogram + EUV) for SEP
2. ✅ Spatiotemporal sequences (6-12 hours before event)
3. ✅ Novel cross-modal attention architecture
4. ✅ Deep learning approach with interpretability
5. ✅ Early prediction capability (2-6 hours advance)

---

## 📈 Performance Targets

### **Benchmark Metrics (Based on Literature):**
- **Probability of Detection (POD):** > 0.85
- **False Alarm Rate (FAR):** < 0.30
- **True Skill Statistic (TSS):** > 0.75
- **Heidke Skill Score (HSS):** > 0.70

### **Target Improvement:**
- 5-10% improvement over single-modality baselines
- Justify multimodal fusion advantage

---

## 💻 Technical Resources

### **Available Compute:**
- Google Colab (free T4 GPU, 12-16GB RAM)
- Local: 8GB RAM, i7 11th gen, 256GB storage (preprocessing only)
- Strategy: Use Colab for training, local for data exploration

### **Memory Management Strategy:**
- Work with image patches (512×512 or 256×256)
- Temporal sequences: 6-12 frames maximum
- Batch size: 4-8 depending on architecture
- Mixed precision training (FP16)

### **Development Tools:**
- **Python Libraries:** PyTorch, SunPy, Astropy, NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Experiment Tracking:** Weights & Biases, TensorBoard

---

## 🗓️ Project Timeline (8-12 Months)

### **Phase 1: Literature & Data (Weeks 1-4)**
- Week 1-2: Read top 5-6 papers thoroughly
- Week 3: Download NASA DONKI SEP catalog
- Week 4: Download sample magnetogram + EUV data (10-20 events)

### **Phase 2: Data Pipeline (Weeks 5-8)**
- Week 5-6: Preprocess FITS files, alignment, normalization
- Week 7: Create training/validation/test splits
- Week 8: Data augmentation strategies

### **Phase 3: Baseline Models (Weeks 9-12)**
- Week 9-10: Implement single-modality CNN (magnetogram only)
- Week 11-12: Implement single-modality CNN (EUV only)
- Establish baseline performance

### **Phase 4: Novel Architecture (Weeks 13-20)**
- Week 13-15: Design multimodal fusion architecture
- Week 16-18: Implement cross-attention mechanism
- Week 19-20: Hyperparameter tuning

### **Phase 5: Experiments & Analysis (Weeks 21-24)**
- Week 21-22: Ablation studies (which components help?)
- Week 23: Visualization and interpretability analysis
- Week 24: Compare with state-of-the-art

### **Phase 6: Paper Writing (Weeks 25-32)**
- Week 25-27: Draft paper sections
- Week 28-29: Create figures, tables, results
- Week 30-31: Revisions and refinement
- Week 32: Submit to target venue

---

## 🎓 Publication Strategy

### **Tier 1 Targets (Ambitious):**
1. **Nature Astronomy** - Top-tier, if results exceptional
2. **Space Weather (AGU)** - Standard venue for SEP research
3. **Astrophysical Journal** - Respected in solar physics community

### **Tier 2 Targets (Realistic):**
1. **IEEE TGRS** (Transactions on Geoscience and Remote Sensing)
2. **Advances in Space Research** - Elsevier
3. **Solar Physics** - Springer

### **Conference Options:**
1. **IEEE IGARSS** (International Geoscience and Remote Sensing)
2. **NeurIPS/ICML Workshops** (ML for Physical Sciences)
3. **CVPR/ICCV Workshops** (Earth Vision, AI for Space)

---

## 🔑 Key Success Factors

### **Technical:**
1. Strong baseline implementation first
2. Ablation studies to prove each component's value
3. Visualization of learned attention patterns
4. Comparison with physics-based models

### **Scientific:**
1. Collaborate with solar physics experts if possible
2. Validate predictions on recent 2024-2025 events
3. Discuss failure cases honestly
4. Address class imbalance (SEP events are rare)

### **Publication:**
1. Clear problem motivation (why multimodal?)
2. Novel architecture with theoretical justification
3. Comprehensive experiments
4. Released code and models for reproducibility

---

## 📋 Next Steps Checklist

### **Immediate Actions:**
- [ ] Read Hosseinzadeh et al. (2024) paper in detail
- [ ] Register for NASA DONKI access
- [ ] Install SunPy library and test basic data download
- [ ] Download 5-10 sample SEP events with corresponding images
- [ ] Create project GitHub repository

### **Week 1 Deliverables:**
- [ ] Literature review document (15-20 papers)
- [ ] Data download script working
- [ ] Project proposal document (2-3 pages)
- [ ] Architecture diagram (first draft)

---

## 🌟 Why This Project is Publication-Worthy

1. **Novelty:** First multimodal image fusion for SEP prediction
2. **Impact:** Critical for space weather forecasting (NASA priority)
3. **Feasibility:** Open data, manageable compute requirements
4. **Timeliness:** JWST/Artemis missions increase demand for space weather prediction
5. **Contribution:** Novel architecture + comprehensive benchmarking

---

## 📞 Resources & References

### **Data Access:**
- NASA DONKI: https://kauai.ccmc.gsfc.nasa.gov/DONKI/
- NASA Helioviewer: https://helioviewer.org/
- Virtual Solar Observatory: https://sdac.virtualsolar.org/

### **Python Libraries:**
- SunPy: https://sunpy.org/
- Astropy: https://www.astropy.org/
- PyTorch: https://pytorch.org/

### **Communities:**
- SunPy Discourse: https://community.openastronomy.org/c/sunpy/
- Space Weather Reddit: r/spaceweather
- NASA Heliophysics Forum

---

## 💡 Important Notes

- **Uniqueness:** Very few papers (5-10 globally) use multimodal deep learning for SEP prediction
- **Data Quality:** NASA data is well-documented with extensive tutorials
- **Compute:** Colab free tier is sufficient for this project
- **Timeline:** Realistic completion in 8-12 months for Master's thesis
- **Support:** Active SunPy community for technical questions

---

**Last Updated:** November 16, 2025
**Project Status:** Initial Planning Phase
**Target Completion:** 8-12 months from start date

---

## 🚀 Vision Statement

*"To develop a state-of-the-art multimodal deep learning system that advances space weather forecasting capabilities, protecting space assets and enabling safer human space exploration through early and accurate prediction of solar energetic particle events."*

---

**END OF PROJECT SUMMARY**

*Save this document and share it in future conversations to maintain project continuity.*