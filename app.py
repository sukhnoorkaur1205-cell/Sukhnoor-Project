import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# -------------------- PAGE CONFIG -------------------------
st.set_page_config(page_title="🚗 Car Price Prediction System", page_icon="🚙", layout="wide")

# -------------------- HEADER IMAGE -------------------------

col1, col2, col3 = st.columns([1,3,1])
with col1:
    st.write("")
with col2:
    st.image("car.jpeg", width=300)
with col3:
    st.write("")

st.caption("Drive Smart, Predict Smarter 🚗💡")
st.markdown("<h1 style='text-align:center; color:#1A73E8;'>Car Price Analysis + Machine Learning Prediction</h1>", unsafe_allow_html=True)
st.write("---")

# -------------------- LOAD DATA -------------------------
try:
    df = pd.read_csv("Cars_Data.csv")
except:
    st.error("❌ Could not load Cars_Data.csv — Please place file in same folder.")
    st.stop()

# -------------------- NAVIGATION -------------------------
menu = st.sidebar.radio("📌 Navigation", ["🏠 Home", "📊 Visualizations", "📈 Model Results", "🎯 Predict Price"])

# -------------------- HOME SECTION -------------------------
if menu == "🏠 Home":
    st.subheader("✨ Dataset Overview")
    st.dataframe(df.head())
    st.write(f"**Rows:** {df.shape[0]}  |  **Columns:** {df.shape[1]}")
    st.success("Dataset Loaded Successfully ✔")
    st.write("---")

# -------------------- DATA CLEANING -------------------------
df.dropna(subset=['mileage', 'engine', 'max_power', 'seats'], inplace=True)

df['mileage'] = df['mileage'].str.replace(" kmpl", "").str.replace(" km/kg", "")
df['mileage'] = pd.to_numeric(df['mileage'], errors='coerce')

df['engine'] = pd.to_numeric(df['engine'].str.replace(" CC", ""), errors='coerce')
df['max_power'] = pd.to_numeric(df['max_power'].str.replace(" bhp", ""), errors='coerce')

df.dropna(subset=['mileage', 'engine', 'max_power'], inplace=True)
df.drop(["name", "torque"], axis=1, inplace=True)

le = LabelEncoder()
for col in ['fuel', 'seller_type', 'transmission', 'owner']:
    df[col] = le.fit_transform(df[col])

# -------------------- VISUALIZATION PAGE -------------------------
if menu == "📊 Visualizations":
    st.header("📊 Exploratory Data Analysis & Visualizations")

    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Selling Price Distribution")
        fig = plt.figure()
        sns.histplot(df["selling_price"], kde=True, color="royalblue")
        st.pyplot(fig)

    with col2:
        st.write("### Transmission Types Count")
        fig = plt.figure()
        sns.countplot(x="transmission", data=df, palette="Set2")
        st.pyplot(fig)

    st.write("### Correlation Heatmap")
    fig = plt.figure(figsize=(10,6))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
    st.pyplot(fig)

    st.write("### Selling Price vs Manufacturing Year")
    fig = plt.figure()
    sns.scatterplot(x="year", y="selling_price", data=df)
    st.pyplot(fig)

# -------------------- MODEL RESULTS -------------------------
elif menu == "📈 Model Results":
    st.header("📈 Machine Learning Regression Model Comparison")

    X = df.drop("selling_price", axis=1)
    y = df["selling_price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        results.append([name, r2_score(y_test, predictions), mean_squared_error(y_test, predictions)])

    results_df = pd.DataFrame(results, columns=["Model", "R2 Score", "MSE"])
    st.dataframe(results_df, use_container_width=True)

    st.write("### Model Comparison Chart")
    fig = plt.figure(figsize=(8,5))
    results_df.set_index("Model")[["R2 Score"]].plot(kind="bar", colormap="viridis")
    st.pyplot(fig)

    st.success("Model Evaluation Complete 🎉")

# -------------------- PRICE PREDICTION -------------------------
elif menu == "🎯 Predict Price":
    st.header("🎯 Predict Car Selling Price")

    col1, col2 = st.columns(2)

    with col1:
        year = st.number_input("Car Manufacturing Year", min_value=1990, max_value=2025)
        km_driven = st.number_input("Kilometers Driven")
        seats = st.number_input("Number of Seats", min_value=2, max_value=10)

    with col2:
        mileage = st.number_input("Mileage (kmpl)")
        engine = st.number_input("Engine CC")
        max_power = st.number_input("Max Power (bhp)")

    fuel = st.selectbox("Fuel Type", [0,1,2,3])
    seller_type = st.selectbox("Seller Type", [0,1,2])
    transmission = st.selectbox("Transmission", [0,1])
    owner = st.selectbox("Owner Category", [0,1,2,3])

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    X = df.drop("selling_price", axis=1)
    y = df["selling_price"]
    model.fit(X, y)

    if st.button("Predict Price 💰"):
        input_data = np.array([[year, km_driven, mileage, engine, max_power, seats,
                                fuel, seller_type, transmission, owner]])
        predicted_price = model.predict(input_data)
        st.success(f"Estimated Selling Price: ₹ {round(predicted_price[0], 2)}")

# -------------------- FOOTER -------------------------
st.write("---")
st.markdown("<h4 style='text-align:center;'>Made with ❤️ + Machine Learning</h4>", unsafe_allow_html=True)
