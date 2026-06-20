# Skin Disease Classification — Dermatology Multi-Class Prediction
**Project Ref:** DataMites AI Capstone 04  
**Domain:** Clinical ML · Multi-Class Classification · Dermatology  
**Dataset:** UCI Dermatology Dataset  
**Models:** Logistic Regression · Random Forest · Support Vector Classifier (SVC)

---

## Project Summary

Built a multi-class skin disease classifier on 366 patient records covering 6 dermatological conditions. The model uses 34 clinical and histopathological features to classify patients into one of six disease classes. **Support Vector Classifier (SVC)** achieved the highest accuracy of 97%, recommended for clinical decision support.

---

## Results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
|-------|----------|----------------|--------------|----------------|
| **Support Vector Classifier** | **97%** | **0.97** | **0.97** | **0.97** |
| Logistic Regression | 96% | 0.96 | 0.96 | 0.96 |
| Random Forest | 96% | 0.95 | 0.96 | 0.95 |

> **Best Model: SVC** — highest macro-averaged performance across all 6 disease classes; perfect recall for Classes 1, 3, 4, 5, and 6.

---

## Disease Classes

| Class | Condition |
|-------|-----------|
| 1 | Psoriasis |
| 2 | Seborrheic Dermatitis |
| 3 | Lichen Planus |
| 4 | Pityriasis Rosea |
| 5 | Chronic Dermatitis |
| 6 | Pityriasis Rubra Pilaris |

### Class Distribution

| Class | Count | Proportion |
|-------|-------|------------|
| 1 (Psoriasis) | 112 | 30.6% |
| 3 (Lichen Planus) | 72 | 19.7% |
| 2 (Seborrheic Dermatitis) | 61 | 16.7% |
| 5 (Chronic Dermatitis) | 52 | 14.2% |
| 4 (Pityriasis Rosea) | 49 | 13.4% |
| 6 (Pityriasis Rubra Pilaris) | 20 | 5.5% |

---

## Dataset

- **Source:** UCI Machine Learning Repository — Dermatology Dataset
- **File:** `dataset_35_dermatology (1).csv`
- **Records:** 366 patients
- **Features:** 34 (12 clinical + 22 histopathological + Age)
- **Target:** `class` (1–6, six skin disease categories)
- **Missing Values:** 8 missing in `Age` column (encoded as `?`) — converted with `pd.to_numeric(errors='coerce')` + median imputation
- **No other missing values**

---

## Feature Types

### Clinical Features (observable without biopsy)
`erythema`, `scaling`, `definite_borders`, `itching`, `koebner_phenomenon`, `polygonal_papules`, `follicular_papules`, `oral_mucosal_involvement`, `knee_and_elbow_involvement`, `scalp_involvement`, `family_history`

### Histopathological Features (from skin biopsy)
`melanin_incontinence`, `eosinophils_in_the_infiltrate`, `PNL_infiltrate`, `fibrosis_of_the_papillary_dermis`, `exocytosis`, `acanthosis`, `hyperkeratosis`, `parakeratosis`, `clubbing_of_the_rete_ridges`, `elongation_of_the_rete_ridges`, `thinning_of_the_suprapapillary_epidermis`, `spongiform_pustule`, `munro_microabcess`, `focal_hypergranulosis`, `disappearance_of_the_granular_layer`, `vacuolisation_and_damage_of_basal_layer`, `spongiosis`, `saw-tooth_appearance_of_retes`, `follicular_horn_plug`, `perifollicular_parakeratosis`, `inflammatory_monoluclear_inflitrate`, `band-like_infiltrate`

---

## Pipeline

```
Raw CSV (366 rows × 35 cols, including 'Age' as object with '?')
     ↓
Fix 'Age' column
  • pd.to_numeric(errors='coerce') → '?' becomes NaN
  • Impute 8 NaN values with median (35.0)
     ↓
EDA
  • Class distribution (count plot, 6 classes)
  • Histograms for all 34 features
  • Box plots — outlier detection
  • Correlation heatmap (20×18 figure, annot=False for readability)
     ↓
Preprocessing
  • Separate X (34 features) and y (class)
  • Train/Test Split: 80/20 = 292 train / 74 test (stratified by class)
  • StandardScaler → fit on train, transform both sets
     ↓
Model Training: Logistic Regression · Random Forest · SVC
     ↓
Evaluation: classification_report + confusion matrix heatmap per model
     ↓
Best Model: SVC
Feature Importance: Random Forest (top 10 features)
     ↓
Clinical Suggestions → Top features mapped to actionable recommendations
```

---

## Feature Importance (Random Forest)

| Rank | Feature | Importance Score |
|------|---------|-----------------|
| 1 | `clubbing_of_the_rete_ridges` | 0.0990 |
| 2 | `fibrosis_of_the_papillary_dermis` | 0.0766 |
| 3 | `thinning_of_the_suprapapillary_epidermis` | 0.0702 |
| 4 | `koebner_phenomenon` | 0.0639 |
| 5 | `spongiosis` | 0.0596 |
| 6 | `elongation_of_the_rete_ridges` | 0.0541 |
| 7 | `PNL_infiltrate` | 0.0414 |
| 8 | `vacuolisation_and_damage_of_basal_layer` | 0.0411 |
| 9 | `band-like_infiltrate` | 0.0394 |
| 10 | `focal_hypergranulosis` | 0.0385 |

---

## Clinical Suggestions for Dermatologists

1. **Prioritize histopathological examination** — 8 of the top 10 features require biopsy; histology is non-negotiable for accurate differential diagnosis
2. **Clubbing of rete ridges is the #1 discriminator** — pathologists should specifically report this finding; it helps differentiate psoriasis from lichen planus
3. **Koebner phenomenon (clinical)** — ask every patient about new lesions appearing at trauma sites; this is the only top-10 feature assessable at bedside
4. **Spongiosis distinguishes eczema from psoriasis** — prominent spongiosis typically indicates seborrheic dermatitis or chronic dermatitis rather than psoriasis
5. **Band-like infiltrate = lichen planus signature** — when pathologists report this pattern, lichen planus should be the primary diagnosis
6. **Deploy SVC as a second-opinion tool** — input the 12 clinical features available before biopsy to shortlist differential diagnoses, reducing time to diagnosis

---

## Challenges & Solutions

| Challenge | Solution |
|-----------|----------|
| `Age` column loaded as `object` due to `?` characters | `pd.to_numeric(errors='coerce')` + median imputation |
| 34 features → overcrowded histograms | Grid layout: 5 columns × 7 rows in one figure |
| `FutureWarning` from `sns.countplot` palette without hue | Added `hue='class'` + `legend=False` parameters |
| 6-class problem with class 6 having only 20 samples | Stratified split preserved proportions; SVC still achieved 100% recall on class 6 |
| Correlation heatmap unreadable with 35×35 grid | `annot=False`, `figsize=(20,18)`, rotated labels |

---

## Technologies

`Python` · `Pandas` · `scikit-learn` · `Matplotlib` · `Seaborn` · `NumPy`

---

## Files

| File | Description |
|------|-------------|
| `skin_disorder_capstone_04.ipynb` | Full pipeline notebook |

---

*Project completed as part of the DataMites Certified AI Expert Programme.*  
*Author: Reema Hussain Mohamed Sulthan · PharmD · AI Expert (IABAC)*
