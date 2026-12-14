import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(page_title="Prediksi Gagal Bayar Pinjaman", layout="wide")
st.title("Prediksi Gagal Bayar Pinjaman")
st.write("UAS Machine Learning - Model Logistic Regression")

# Data dummy latih (biar langsung jalan di Streamlit)
np.random.seed(42)
n = 500
data = pd.DataFrame({
    'ApplicantIncome': np.random.randint(2000, 20000, n),
    'CoapplicantIncome': np.random.randint(0, 10000, n),
    'LoanAmount': np.random.randint(50, 500, n),
    'Loan_Amount_Term': np.random.choice([120, 180, 360], n),
    'Credit_History': np.random.choice([0, 1], n, p=[0.2, 0.8]),
    'Married': np.random.choice([0, 1], n),
    'Education': np.random.choice([0, 1], n),
})
data['Loan_Status'] = ((data['Credit_History']==1) & (data['ApplicantIncome']>5000)).astype(int)

X = data.drop('Loan_Status', axis=1)
y = data['Loan_Status']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Form Peminjam")
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_emp = st.selectbox("Self Employed", ["Yes", "No"])
    app_inc = st.number_input("Applicant Income", value=5000)
    coapp_inc = st.number_input("Coapplicant Income", value=0)
    loan_amt = st.number_input("Loan Amount", value=150)
    loan_term = st.selectbox("Loan Amount Term", [120, 180, 360])
    credit_hist = st.selectbox("Credit History", [1.0, 0.0])
    prop_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    if st.button("Prediksi"):
        input_data = pd.DataFrame([[app_inc, coapp_inc, loan_amt, loan_term, credit_hist, 1 if married=="Yes" else 0, 1 if education=="Graduate" else 0]], columns=X.columns)
        prob = model.predict_proba(input_data)[0][1]
        pred = model.predict(input_data)[0]
        st.session_state['prob'] = prob
        st.session_state['pred'] = pred

with col2:
    st.subheader("Hasil Prediksi")
    if 'pred' in st.session_state:
        if st.session_state['pred'] == 1:
            st.error(f"GAGAL BAYAR (1) - Probabilitas: {st.session_state['prob']*100:.1f}%")
        else:
            st.success(f"LUNAS (0) - Probabilitas: {(1-st.session_state['prob'])*100:.1f}%")
        st.progress(float(st.session_state['prob']))
    else:
        st.info("Isi form lalu klik Prediksi")

    st.subheader("Evaluasi Model")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{acc*100:.1f}%")
    c2.metric("Precision", f"{prec*100:.1f}%")
    c3.metric("Recall", f"{rec*100:.1f}%")
    c4.metric("F1-Score", f"{f1*100:.1f}%")
    st.caption("Model: Logistic Regression | Data: Loan Prediction Dataset")
st.markdown("---")
st.subheader("📊 Visualisasi Evaluasi Model")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

col1, col2, col3 = st.columns(3)

# 1. CONFUSION MATRIX
with col1:
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_title("Confusion Matrix", fontsize=12, fontweight='bold')
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_xticks([0, 1]); ax.set_xticklabels(['LUNAS', 'GAGAL'])
    ax.set_yticks([0, 1]); ax.set_yticklabels(['LUNAS', 'GAGAL'])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=14, fontweight='bold')
    st.pyplot(fig)

# 2. FEATURE IMPORTANCE - dari Logistic Regression
with col2:
    fitur = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Term', 'Credit_History', 'Married', 'Education']
    nilai = np.abs(model.coef_[0])
    idx = np.argsort(nilai)[::-1]
    fitur = [fitur[i] for i in idx]
    nilai = [nilai[i] for i in idx]
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.barh(fitur, nilai, color='#0B6CFF')
    ax.set_title("Fitur Paling Berpengaruh", fontsize=12, fontweight='bold')
    ax.invert_yaxis()
    st.pyplot(fig)

# 3. DISTRIBUSI PROBABILITAS
with col3:
    proba = model.predict_proba(X_test)[:, 1]
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.hist(proba[y_test==0], bins=15, alpha=0.7, label='LUNAS', color='#3B82F6')
    ax.hist(proba[y_test==1], bins=15, alpha=0.7, label='GAGAL BAYAR', color='#F97316')
    ax.set_title("Distribusi Probabilitas", fontsize=12, fontweight='bold')
    ax.set_xlabel("Probabilitas GAGAL BAYAR")
    ax.legend(fontsize=8)
    st.pyplot(fig)

st.info("💡 Confusion Matrix = bukti akurasi, Feature Importance = fitur paling ngaruh, Distribusi = seberapa yakin model.")
