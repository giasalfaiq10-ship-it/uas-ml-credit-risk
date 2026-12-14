import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Prediksi Risiko Kredit", layout="wide")
st.title("📊 Prediksi Risiko Kredit - UAS Machine Learning")
st.write("Dataset asli: 12.220 total data (9.776 Train 80% + 2.444 Test 20%)")

@st.cache_data
def load_data():
    train = pd.read_csv("credit_risk_train_80.csv")
    test = pd.read_csv("credit_risk_test_20.csv")
    return train, test

df_train, df_test = load_data()

st.subheader("1. Gambaran Dataset")
c1, c2, c3 = st.columns(3)
c1.metric("Data Training (80%)", f"{len(df_train):,}")
c2.metric("Data Testing (20%)", f"{len(df_test):,}")
c3.metric("Total Data", f"{len(df_train)+len(df_test):,}")
st.dataframe(df_train.head(10))

cat_cols = ['person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file']
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df_train[col] = le.fit_transform(df_train[col].astype(str))
    # test: samakan dengan train, kalau ada nilai baru ganti ke kelas pertama
    df_test[col] = df_test[col].astype(str).apply(lambda x: x if x in list(le.classes_) else le.classes_[0])
    df_test[col] = le.transform(df_test[col])
    le_dict[col] = le

X_train = df_train.drop('loan_status', axis=1)
y_train = df_train['loan_status']
X_test = df_test.drop('loan_status', axis=1)
y_test = df_test['loan_status']

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

st.subheader("2. Evaluasi Model (Diuji di Data Test 20% Asli)")
st.metric("Akurasi Model", f"{acc:.2%}")
st.text(classification_report(y_test, y_pred))

col_a, col_b = st.columns(2)
with col_a:
    st.write("**Confusion Matrix**")
    fig, ax = plt.subplots()
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('Prediksi'); ax.set_ylabel('Asli')
    st.pyplot(fig)
with col_b:
    st.write("**Fitur Paling Berpengaruh**")
    imp = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=True)
    fig2, ax2 = plt.subplots()
    imp.plot(kind='barh', ax=ax2)
    st.pyplot(fig2)

st.subheader("3. Coba Prediksi Nasabah Baru")
c1, c2, c3 = st.columns(3)
with c1:
    age = st.number_input("Umur", 18, 90, 30)
    income = st.number_input("Pendapatan / Tahun", 0, 1000000, 50000)
    home = st.selectbox("Kepemilikan Rumah", ['MORTGAGE','OWN','RENT','OTHER'])
    emp = st.number_input("Lama Bekerja (tahun)", 0.0, 60.0, 5.0)
with c2:
    intent = st.selectbox("Tujuan Pinjaman", ['DEBTCONSOLIDATION','EDUCATION','HOMEIMPROVEMENT','MEDICAL','PERSONAL','VENTURE'])
    grade = st.selectbox("Grade Pinjaman", ['A','B','C','D','E','F','G'])
    amnt = st.number_input("Jumlah Pinjaman", 500, 40000, 10000)
    rate = st.number_input("Suku Bunga (%)", 5.0, 25.0, 11.0)
with c3:
    percent = st.number_input("Loan Percent Income", 0.0, 1.0, 0.2)
    default = st.selectbox("Pernah Gagal Bayar Sebelumnya?", ['Y', 'N'])
    cred_hist = st.number_input("Panjang Riwayat Kredit (tahun)", 2, 30, 5)

if st.button("Prediksi"):
    input_data = pd.DataFrame([[age, income, home, emp, intent, grade, amnt, rate, percent, default, cred_hist]],
        columns=['person_age','person_income','person_home_ownership','person_emp_length','loan_intent','loan_grade','loan_amnt','loan_int_rate','loan_percent_income','cb_person_default_on_file','cb_person_cred_hist_length'])
    for col, le in le_dict.items():
        input_data[col] = le.transform(input_data[col].astype(str))
    input_data = input_data[X_train.columns]
    pred = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0]
    if pred == 1:
        st.error(f"⚠️ GAGAL BAYAR - Probabilitas Gagal: {proba[1]:.2%}")
    else:
        st.success(f"✅ LUNAS - Probabilitas Lunas: {proba[0]:.2%}")
    
