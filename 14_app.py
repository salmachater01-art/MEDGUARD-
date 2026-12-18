
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==========================================
# 1. CONFIGURATION DE LA PAGE
# ==========================================

st.set_page_config(
    page_title="MEDGUARD",
    page_icon="🏥",
    layout="wide"
)

# ==========================================
# STYLE CSS - DESIGN MEDGUARD
# ==========================================

st.markdown("""
<style>

/* Background general */
[data-testid="stAppViewContainer"] {
    background-color: #E8F1F7;
}

/* Header */
[data-testid="stHeader"] {
    background-color: #E8F1F7;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Main title */
h1 {
    color: #123B52 !important;
    font-weight: 800 !important;
}

/* Section titles */
h2, h3 {
    color: #174D63 !important;
    font-weight: 700 !important;
}

/* Text */
p, label {
    color: #344B5E;
}

/* Form container */
[data-testid="stForm"] {
    background-color: #FFFFFF;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #D5E3EC;
    box-shadow: 0 4px 15px rgba(18, 59, 82, 0.06);
}

/* Input fields */
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"] {
    background-color: #F3F7FA;
    border-radius: 8px;
}

/* Buttons */
.stFormSubmitButton button {
    background-color: #087E8B;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: bold;
}

/* Button hover */
.stFormSubmitButton button:hover {
    background-color: #066570;
    color: white;
}

/* Divider */
hr {
    border-color: #D5E3EC;
}

/* Footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. CHARGEMENT DU MODELE AJUSTE
# ==========================================

# ==============================
# 2. CHARGEMENT DU MODELE AJUSTE
# ==============================

@st.cache_resource
def load_model():
    return joblib.load("svm_deployment_bundle.pkl")

bundle = load_model()

model = bundle["model"]
scaler = bundle["scaler"]
encoder = bundle["encoder"]
numeric_columns = bundle["numeric_columns"]
feature_names = bundle["feature_names"]

THRESHOLD = -0.1

feature_columns = [
    "age_years",
    "sex",
    "comorbidity_count",
    "diabetes_history",
    "cardiac_history",
    "respiratory_history",
    "monitoring_duration_min",
    "heart_rate_mean",
    "heart_rate_change",
    "respiratory_rate_mean",
    "respiratory_rate_change",
    "systolic_bp_mean",
    "systolic_bp_change",
    "spo2_mean",
    "spo2_change",
    "temperature_mean",
    "temperature_change",
    "gcs_mean",
    "gcs_change"
]


# ==========================================
# 3. TITRE DE L'APPLICATION
# ==========================================

st.title("🏥 MEDGUARD")
st.subheader("Système intelligent de classification du niveau d'urgence")

st.write(
    "Veuillez saisir les informations du patient "
    "et ses paramètres de surveillance."
)

st.divider()

# ==========================================
# 4. FORMULAIRE DE SAISIE
# ==========================================

with st.form("patient_form"):

    # --------------------------------------
    # GROUPE 1 : INFORMATIONS GENERALES
    # --------------------------------------

    st.header("1. Informations générales")

    col1, col2, col3 = st.columns(3)

    with col1:
        age_years = st.number_input(
            "Âge (années)",
            min_value=0,
            max_value=120,
            value=45
        )

    with col2:
        sex = st.selectbox(
            "Sexe",
            ["F", "M"]
        )

    with col3:
        comorbidity_count = st.number_input(
            "Nombre de comorbidités",
            min_value=0,
            value=0
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        diabetes_history = st.selectbox(
            "Antécédents de diabète",
            [0, 1],
            format_func=lambda x: "Non" if x == 0 else "Oui"
        )

    with col2:
        cardiac_history = st.selectbox(
            "Antécédents cardiaques",
            [0, 1],
            format_func=lambda x: "Non" if x == 0 else "Oui"
        )

    with col3:
        respiratory_history = st.selectbox(
            "Antécédents respiratoires",
            [0, 1],
            format_func=lambda x: "Non" if x == 0 else "Oui"
        )

    st.divider()

    # --------------------------------------
    # GROUPE 2 : SURVEILLANCE
    # --------------------------------------

    st.header("2. Informations de surveillance")

    monitoring_duration_min = st.number_input(
        "Durée de surveillance (minutes)",
        min_value=0,
        value=30
    )

    st.divider()

    # --------------------------------------
    # GROUPE 3 : PARAMETRES VITAUX
    # --------------------------------------

    st.header("3. Paramètres vitaux")

    col1, col2 = st.columns(2)

    with col1:
        heart_rate_mean = st.number_input(
            "Fréquence cardiaque moyenne (bpm)",
            value=85.0
        )

        heart_rate_change = st.number_input(
            "Variation de la fréquence cardiaque",
            value=0.0
        )

        respiratory_rate_mean = st.number_input(
            "Fréquence respiratoire moyenne",
            value=18.0
        )

        respiratory_rate_change = st.number_input(
            "Variation de la fréquence respiratoire",
            value=0.0
        )

        systolic_bp_mean = st.number_input(
            "Pression artérielle systolique moyenne",
            value=120.0
        )

        systolic_bp_change = st.number_input(
            "Variation de la pression artérielle systolique",
            value=0.0
        )

    with col2:
        spo2_mean = st.number_input(
            "SpO2 moyenne (%)",
            value=98.0
        )

        spo2_change = st.number_input(
            "Variation de la SpO2",
            value=0.0
        )

        temperature_mean = st.number_input(
            "Température moyenne (°C)",
            value=37.0
        )

        temperature_change = st.number_input(
            "Variation de la température",
            value=0.0
        )

    st.divider()

    # --------------------------------------
    # GROUPE 4 : ETAT NEUROLOGIQUE
    # --------------------------------------

    st.header("4. État neurologique")

    col1, col2 = st.columns(2)

    with col1:
        gcs_mean = st.number_input(
            "GCS moyen",
            min_value=3.0,
            max_value=15.0,
            value=15.0
        )

    with col2:
        gcs_change = st.number_input(
            "Variation du GCS",
            value=0.0
        )

    st.divider()

    # --------------------------------------
    # BOUTON DE PREDICTION
    # --------------------------------------

    submitted = st.form_submit_button(
        "🔍 Prédire le niveau d'urgence",
        use_container_width=True
    )

# ==========================================
# 5. PREDICTION AVEC THRESHOLD -0.1
# ==========================================

if submitted:

    patient_data = {
        "age_years": age_years,
        "sex": sex,
        "comorbidity_count": comorbidity_count,
        "diabetes_history": diabetes_history,
        "cardiac_history": cardiac_history,
        "respiratory_history": respiratory_history,
        "monitoring_duration_min": monitoring_duration_min,
        "heart_rate_mean": heart_rate_mean,
        "heart_rate_change": heart_rate_change,
        "respiratory_rate_mean": respiratory_rate_mean,
        "respiratory_rate_change": respiratory_rate_change,
        "systolic_bp_mean": systolic_bp_mean,
        "systolic_bp_change": systolic_bp_change,
        "spo2_mean": spo2_mean,
        "spo2_change": spo2_change,
        "temperature_mean": temperature_mean,
        "temperature_change": temperature_change,
        "gcs_mean": gcs_mean,
        "gcs_change": gcs_change
    }

    try:
        X_input = pd.DataFrame(
            [patient_data],
            columns=feature_columns
        )

        # Score du modele ajuste
        score = model.decision_function(X_input)[0]

        # Application du threshold
        prediction = int(score >= THRESHOLD)

        st.divider()
        st.header("Résultat de la prédiction")

        if prediction == 1:
            st.error("🚨 Classification : URGENT")
        else:
            st.success("✅ Classification : NON URGENT")

        st.write(f"Score du modèle : {score:.4f}")
        st.write(f"Threshold utilisé : {THRESHOLD}")

        st.warning(
            "Résultat expérimental basé sur un modèle "
            "entraîné avec des données synthétiques. "
            "Cette application ne constitue pas un outil "
            "de diagnostic ou de décision médicale."
        )

    except Exception as e:
        st.error(f"Erreur pendant la prédiction : {e}")
# ==========================================
# 6. PIED DE PAGE
# ==========================================

st.divider()

st.caption(
    "MEDGUARD - Projet académique de Machine Learning"
)
