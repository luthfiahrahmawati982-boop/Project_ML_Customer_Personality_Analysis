import streamlit as st
import pandas as pd
import joblib

# Load model pipeline yang sudah dilatih
model = joblib.load('best_campaign_model.pkl')

st.set_page_config(page_title="Prediksi Respons Kampanye Pelanggan", layout="centered")
st.title("📊 Prediksi Respons Kampanye Pemasaran")
st.write("Masukkan profil dan riwayat transaksi pelanggan untuk memprediksi apakah pelanggan akan merespons kampanye terbaru.")

st.subheader("1. Profil Demografi")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Usia Pelanggan", min_value=18, max_value=99, value=35)
    education = st.selectbox("Pendidikan", ["Graduation", "PhD", "Master", "2n Cycle", "Basic"])
    marital = st.selectbox("Status Pernikahan", ["Married", "Together", "Single", "Divorced", "Widow"])

with col2:
    income = st.number_input("Pendapatan Tahunan ($)", min_value=0, max_value=200000, value=50000, step=1000)
    kidhome = st.number_input("Jumlah Anak Kecil di Rumah", min_value=0, max_value=5, value=0)
    teenhome = st.number_input("Jumlah Remaja di Rumah", min_value=0, max_value=5, value=0)

st.subheader("2. Riwayat Belanja & Aktivitas (2 Tahun Terakhir)")
col3, col4 = st.columns(2)

with col3:
    recency = st.slider("Hari Sejak Pembelian Terakhir (Recency)", 0, 100, 30)
    tenure = st.number_input("Lama Bergabung (Hari)", min_value=0, max_value=5000, value=500)
    mnt_wines = st.number_input("Belanja Wine ($)", min_value=0, value=200)
    mnt_meat = st.number_input("Belanja Daging ($)", min_value=0, value=150)

with col4:
    num_web = st.number_input("Pembelian via Web", min_value=0, value=4)
    num_store = st.number_input("Pembelian di Toko", min_value=0, value=5)
    num_catalog = st.number_input("Pembelian via Katalog", min_value=0, value=2)
    web_visits = st.number_input("Kunjungan Web / Bulan", min_value=0, value=5)

st.subheader("3. Riwayat Kampanye Sebelumnya")
c1, c2, c3, c4, c5 = st.columns(5)
cmp1 = c1.checkbox("Cmp 1")
cmp2 = c2.checkbox("Cmp 2")
cmp3 = c3.checkbox("Cmp 3")
cmp4 = c4.checkbox("Cmp 4")
cmp5 = c5.checkbox("Cmp 5")

if st.button("Prediksi Respons Pelanggan", type="primary"):
    # Susun input sesuai dengan kolom saat training
    total_spending = mnt_wines + mnt_meat + 50 # ditambah estimasi kategori lain
    input_data = pd.DataFrame([{
        'Year_Birth': 2026 - age,
        'Education': education,
        'Marital_Status': marital,
        'Income': income,
        'Kidhome': kidhome,
        'Teenhome': teenhome,
        'Recency': recency,
        'MntWines': mnt_wines,
        'MntFruits': 20,
        'MntMeatProducts': mnt_meat,
        'MntFishProducts': 20,
        'MntSweetProducts': 10,
        'MntGoldProds': 30,
        'NumDealsPurchases': 2,
        'NumWebPurchases': num_web,
        'NumCatalogPurchases': num_catalog,
        'NumStorePurchases': num_store,
        'NumWebVisitsMonth': web_visits,
        'AcceptedCmp3': int(cmp3),
        'AcceptedCmp4': int(cmp4),
        'AcceptedCmp5': int(cmp5),
        'AcceptedCmp1': int(cmp1),
        'AcceptedCmp2': int(cmp2),
        'Complain': 0,
        'Customer_Tenure_Days': tenure,
        'Age': age,
        'Total_Spending': total_spending,
        'Total_Children': kidhome + teenhome
    }])

    pred = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0][1]

    st.divider()
    if pred == 1:
        st.success(f"✅ **POTENSIAL MERESPONS** (Probabilitas: {proba*100:.1f}%)")
        st.write("Rekomendasi: Prioritaskan pelanggan ini untuk penawaran kampanye berikutnya.")
    else:
        st.warning(f"❌ **KEMUNGKINAN TIDAK MERESPONS** (Probabilitas: {proba*100:.1f}%)")
        st.write("Rekomendasi: Tidak perlu menjadi prioritas utama pengiriman promo berbiaya tinggi.")
