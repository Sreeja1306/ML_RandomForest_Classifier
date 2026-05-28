import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle

# ------------------------------------------------
# Page Configuration
# ------------------------------------------------
st.set_page_config(
    page_title="Titanic Survival Prediction",
    layout="wide"
)

# ------------------------------------------------
# Load CSS
# ------------------------------------------------
with open("static/styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ------------------------------------------------
# Load Model & Encoders
# ------------------------------------------------
model      = pickle.load(open("models/RF_Classifier.pkl",  "rb"))
le_sex     = pickle.load(open("models/le_sex.pkl",         "rb"))
le_emb     = pickle.load(open("models/le_embarked.pkl",    "rb"))
metadata   = pickle.load(open("models/metadata.pkl",       "rb"))

# ------------------------------------------------
# Title
# ------------------------------------------------
st.markdown(
    "<h1 class='main-title'>Titanic Survival Prediction App</h1>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='info-box'>
    Predict whether a Titanic passenger <b>Survived</b> or <b>Did Not Survive</b>
    using Random Forest Classification 
    </div>
    """,
    unsafe_allow_html=True
)

# ------------------------------------------------
# Sidebar
# ------------------------------------------------
st.sidebar.header("⚙️ Model Information")
bp = metadata['best_params']
st.sidebar.success("Algorithm      : Random Forest Classifier")
st.sidebar.success(f"n_estimators   : {bp.get('n_estimators', 100)}")
st.sidebar.success(f"max_depth      : {bp.get('max_depth', 6)}")
st.sidebar.success(f"min_samples    : {bp.get('min_samples_split', 2)}")
st.sidebar.success("Tuning         : GridSearchCV (cv=5)")
st.sidebar.success("Dataset        : Titanic (Kaggle)")

# ------------------------------------------------
# Input Mode Tabs
# ------------------------------------------------
tab1, tab2 = st.tabs([" Manual Input", "Batch CSV Prediction"])

with tab1:
    st.subheader(" Enter Passenger Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        pclass   = st.selectbox("Passenger Class (Pclass)", [1, 2, 3],
                                help="1=First, 2=Second, 3=Third")
        sex      = st.selectbox("Sex", ["male", "female"])
        age      = st.slider("Age", 1, 80, 28)

    with col2:
        sibsp    = st.number_input("Siblings / Spouses Aboard (SibSp)", 0, 8, 0)
        parch    = st.number_input("Parents / Children Aboard (Parch)", 0, 6, 0)
        fare     = st.number_input("Ticket Fare ($)", 0.0, 600.0, 32.0, step=0.5)

    with col3:
        embarked = st.selectbox("Port of Embarkation",
                                ["S", "C", "Q"],
                                format_func=lambda x: {"S":"Southampton","C":"Cherbourg","Q":"Queenstown"}[x])

    if st.button(" Predict Survival"):
        sex_enc = le_sex.transform([sex])[0]
        emb_enc = le_emb.transform([embarked])[0]

        input_data = np.array([[pclass, sex_enc, age, sibsp, parch, fare, emb_enc]])
        prediction = model.predict(input_data)[0]
        proba      = model.predict_proba(input_data)[0]

        if prediction == 1:
            result  = " Survived"
            message = " This passenger would likely have survived!"
        else:
            result  = " Did Not Survive"
            message = " This passenger would likely not have survived."

        confidence = proba[prediction] * 100

        st.markdown(
            f"""
            <div class='prediction-box'>
                {result}
                <br><br>
                <span>{message}</span>
                <br><br>
                Prediction Confidence : {confidence:.2f}%
            </div>
            """,
            unsafe_allow_html=True
        )

        # Probability bars
        fig, ax = plt.subplots(figsize=(5, 3))
        bars = ax.barh(["Did Not Survive", "Survived"], proba * 100,
                       color=["#e74c3c", "#2ecc71"])
        ax.set_xlabel("Probability (%)")
        ax.set_title("Class Probabilities")
        ax.set_xlim(0, 100)
        for bar, val in zip(bars, proba * 100):
            ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", fontsize=11)
        plt.tight_layout()
        st.pyplot(fig)

with tab2:
    st.subheader(" Batch Prediction from CSV")
    st.info(
        "Upload a CSV with columns: **Pclass, Sex, Age, SibSp, Parch, Fare, Embarked**\n\n"
        "Missing Age/Fare will be filled with median. Missing Embarked → 'S'."
    )
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        batch_df = pd.read_csv(uploaded)

        batch_df['Age']      = batch_df['Age'].fillna(batch_df['Age'].median())
        batch_df['Fare']     = batch_df['Fare'].fillna(batch_df['Fare'].median())
        batch_df['Embarked'] = batch_df['Embarked'].fillna('S')
        batch_df['Sex_enc']      = le_sex.transform(batch_df['Sex'])
        batch_df['Embarked_enc'] = le_emb.transform(batch_df['Embarked'])

        features = ['Pclass','Sex_enc','Age','SibSp','Parch','Fare','Embarked_enc']
        preds    = model.predict(batch_df[features])
        probas   = model.predict_proba(batch_df[features])

        batch_df['Predicted_Survival']   = preds
        batch_df['Survival_Label']       = batch_df['Predicted_Survival'].map({1:'Survived', 0:'Did Not Survive'})
        batch_df['Survived_Probability'] = (probas[:, 1] * 100).round(2)

        st.success(f"Predictions completed for {len(batch_df)} passengers!")
        st.dataframe(batch_df[['Pclass','Sex','Age','Fare','Embarked',
                                'Survival_Label','Survived_Probability']].head(20))

        csv_out = batch_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Predictions CSV", csv_out,
                           "titanic_predictions.csv", "text/csv")

# ------------------------------------------------
# Feature Reference
# ------------------------------------------------
st.markdown("---")
st.subheader(" Feature Reference")

col_a, col_b = st.columns(2)
with col_a:
    with st.expander("Pclass — Passenger Class"):
        st.write("1 = First Class (Upper), 2 = Second Class (Middle), 3 = Third Class (Lower)")
    with st.expander("Sex"):
        st.write("male / female")
    with st.expander("Age"):
        st.write("Age of the passenger in years. Missing values imputed with median.")
    with st.expander("SibSp — Siblings/Spouses"):
        st.write("Number of siblings or spouses aboard the Titanic.")

with col_b:
    with st.expander("Parch — Parents/Children"):
        st.write("Number of parents or children aboard the Titanic.")
    with st.expander("Fare"):
        st.write("Passenger fare paid in British pounds.")
    with st.expander("Embarked — Port of Embarkation"):
        st.write("S = Southampton | C = Cherbourg | Q = Queenstown")

# ------------------------------------------------
# Footer
# ------------------------------------------------
st.markdown(
    """
    <hr>
    <center>
    <h4> Built using Streamlit, Scikit-Learn & GridSearchCV </h4>
    </center>
    """,
    unsafe_allow_html=True
)
