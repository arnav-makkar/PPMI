# 🎯 Final Classical ML Pipeline for Parkinson's Disease Detection

## 📊 **Results Summary**
- **Best Accuracy**: **74.14%** (Stacking & Voting Ensembles)
- **Target**: 85% accuracy
- **Gap**: 10.86% to reach target
- **Status**: Classical ML performance ceiling reached

## 🚀 **Quick Start**

### **Installation**
```bash
pip install -r requirements.txt
```

### **Run Final Pipeline**
```bash
python final_classical_pipeline.py
```

## 📁 **File Structure**

### **Core Files**
- `final_classical_pipeline.py` - Main pipeline implementation
- `slice_specific_roi_extractor.py` - ROI coordinate system
- `enhanced_dataset.csv` - Processed dataset (772 patients)

### **Documentation**
- `FINAL_CLASSICAL_ML_REPORT.md` - Comprehensive results report
- `COORDINATE_SYSTEM_EXPLANATION.md` - ROI coordinate documentation
- `README.md` - This file

## 🔬 **Key Features**

### **1. Slice-Specific ROI Coordinates**
- Anatomically correct coordinates for each slice (29-59)
- Based on MNI brain atlas and medical literature
- Dynamic positioning based on anatomical prominence

### **2. Advanced Feature Engineering**
- 4,433 slice-specific features with anatomical weighting
- Asymmetry features for bilateral ROIs
- Statistical features (mean, std, max, min) per slice

### **3. Model Stacking & Ensembles**
- 7-model ensemble with stacking and voting
- Advanced regularization for all models
- 5-fold cross-validation for robust evaluation

### **4. Feature Selection**
- Multi-stage feature selection pipeline
- 97% feature reduction (4,433 → 150 features)
- Mutual information and model-based selection

## 📈 **Performance**

| Metric | Stacking Ensemble | Voting Ensemble |
|--------|------------------|-----------------|
| **Test Accuracy** | **74.14%** | **74.14%** |
| **5-Fold CV** | 71.67% ± 3.59% | 71.85% ± 4.25% |
| **F1-Score** | 75.00% | 74.58% |
| **Overfitting Gap** | 24.57% | 23.27% |

## 🏆 **Top Models**

| Rank | Model | Accuracy | Overfitting |
|------|-------|----------|-------------|
| 1 | GradientBoosting | 74.14% | 25.31% |
| 2 | CatBoost | 73.28% | 25.61% |
| 3 | LightGBM | 72.84% | 26.78% |
| 4 | RandomForest | 71.55% | 12.71% |
| 5 | ExtraTrees | 70.69% | 6.53% |

## 🛡️ **Overfitting Prevention**

### **Techniques Implemented:**
- ✅ Tree depth limiting (`max_depth=5-7`)
- ✅ Sample requirements (`min_samples_split=12`)
- ✅ Feature subsampling (`max_features='sqrt'`)
- ✅ Bootstrap sampling (`bootstrap=True`)
- ✅ L1/L2 regularization (`reg_alpha=0.2`, `reg_lambda=2.0`)
- ✅ Learning rate control (`learning_rate=0.05`)
- ✅ Feature selection (97% reduction)
- ✅ Cross-validation (5-fold stratified)

## 🎯 **Next Steps for 85%+ Accuracy**

### **Deep Learning Approach:**
1. **CNN with 3D convolutions** for volumetric data
2. **ResNet architecture** for medical imaging
3. **Transfer learning** from pre-trained models
4. **Data augmentation** for larger effective dataset

### **Advanced Preprocessing:**
1. **Skull stripping** and brain extraction
2. **Bias field correction**
3. **Motion correction** and artifact removal
4. **Normalization** and intensity standardization

## 📊 **Methodology**

### **Data Processing:**
- **Dataset**: 772 patients (386 Control, 386 PD)
- **Split**: 50-50 train-test split
- **Scaling**: RobustScaler (outlier-resistant)
- **Features**: 4,433 → 150 features (97% reduction)

### **Model Architecture:**
- **Base Models**: 8 different algorithms
- **Ensemble**: Stacking + Voting classifiers
- **Meta-Learner**: LogisticRegression with regularization
- **Evaluation**: 5-fold stratified cross-validation

## 🔍 **Key Innovations**

1. **Slice-Specific ROIs**: Anatomically correct coordinates
2. **Anatomical Weighting**: Feature weighting by prominence
3. **Advanced Asymmetry**: Multiple asymmetry measures
4. **Multi-Stage Selection**: Comprehensive feature reduction
5. **Regularized Ensembles**: Advanced overfitting prevention

## 📞 **Support**

For detailed analysis and methodology, see:
- `FINAL_CLASSICAL_ML_REPORT.md` - Comprehensive report
- `COORDINATE_SYSTEM_EXPLANATION.md` - ROI coordinate details

## ✅ **Status**

- ✅ **Classical ML Pipeline**: Completed and optimized
- ✅ **Performance**: 74.14% accuracy achieved
- ✅ **Documentation**: Comprehensive reports generated
- 🚀 **Next Phase**: Deep learning for 85%+ accuracy

**The classical ML pipeline has reached its performance ceiling. Deep learning approaches are necessary to achieve the 85%+ accuracy target.**