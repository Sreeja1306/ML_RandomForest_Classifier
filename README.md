# 🚢 Random Forest Classification — Titanic Survival Prediction

## Setup
1. Download `train.csv` from:
   https://www.kaggle.com/datasets/yasserh/titanic-dataset
2. Place it inside the `data/` folder as `data/train.csv`
3. Install dependencies:
   pip install -r requirements.txt
4. Run the app:
   streamlit run app.py

## Folder Structure
RandomForest_Classification_Titanic/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── train.csv          ← Place Kaggle file here
├── models/
│   ├── RF_Classifier.pkl
│   ├── le_sex.pkl
│   ├── le_embarked.pkl
│   └── metadata.pkl
├── notebooks/
│   └── RandomForest_Classification.ipynb
└── static/
    └── styles.css
