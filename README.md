# Medical Transcription Classification  
A multi-class text classification project for predicting **medical speciality** from clinical transcriptions.
This projects evaluate different ML, DL approaches like, **MLP**, **Random Forest**, **SVM**

---

##  Problem Description
The dataset contains medical transcriptions labeled with 22 different medical speciality classes such as:
 - Cardiovascular / Pulmonary'
 - Neurology
 - Urology
 - General Medicine
 - Surgery
 - SOAP / Chart / Progress Notes
 - Radiology
 - Psychiatry / Psychology
 - Pediatrics - Neonatal
 - Pain Management
 - Orthopedic
 - Ophthalmology
 - Office Notes
 - Obstetrics / Gynecology
 - Neurosurgery
 - Nephrology
 - Hematology - Oncology
 - Gastroenterology
 - ENT - Otolaryngology
 - Emergency Room Reports
 - Discharge Summary
 - Consult - History and Phy.
The goal is to predict one of this labels based on *transcription* feature. But another problem is deal with imbalanced data and preventing models to become biased.

## Packages Used

  This project uses the following Python packages:

    **torch** – for building neural networks, model training, and tensor operations
  
    **scikit-learn (sklearn)** – for traditional ML models, evaluation metrics, and preprocessing
  
    **numpy** – for numerical computations and array manipulation
    
    **pandas** – for data loading, cleaning, and analysis
    
    **matplotlib & seaborn** – for data visualization and exploratory analysis

## Results
As mentioned before in this project we use 3 different models, **MLP(Multi-Layer Perceptron)**, **Random Forest**, **SVM** algorithms. For **MLP** and **Random Forest** models we used pretrained RoBERTa embeddings, while for **SVM** TF-IDF vectorizer without any embeedings. Bellow, results of the models which we observed during the experiment

| Model | Input Features | Accuracy | Notes |
|-------|----------------|----------|--------|
| **Random Forest** | RoBERTa embeddings | **71%** | Best performing model |
| **MLP (Neural Network)** | RoBERTa embeddings | **69%** | Strong nonlinear classifier |
| **Linear SVM** | TF-IDF vectorizer | ~20% | Underfits, cannot model complexity |
