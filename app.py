# ==========================================
# IMPORT LIBRARIES
# ==========================================

import streamlit as st
import sqlite3
import pandas as pd
import joblib
import base64  # Added for rendering background image

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Dataset Analysis Dashboard",
    layout="wide"
)

# ==========================================
# BACKGROUND IMAGE SETUP
# ==========================================

def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

try:
    # Converting dog.jpg to base64
    bin_str = get_base64_of_bin_file('agri.jpg')
    background_css = f"""
    <style>
    .stApp {{
        background-image: url("data:image/png;base64,{bin_str}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}
    /* Optional: Adding a light glassmorphism tint to clear readability issues over the image */
    [data-testid="stHeader"], [data-testid="stSidebar"] {{
        background-color: rgba(255, 255, 255, 0.15) !important;
        backdrop-filter: blur(10px);
    }}
    </style>
    """
    st.markdown(background_css, unsafe_allow_html=True)
except FileNotFoundError:
    # Fallback if image path is different during runtime
    pass

# ==========================================
# DATABASE CONNECTION
# ==========================================

conn = sqlite3.connect(
    "users.db",
    check_same_thread=False
)

c = conn.cursor()

c.execute("""
CREATE TABLE IF NOT EXISTS users(
    username TEXT PRIMARY KEY,
    password TEXT
)
""")

conn.commit()

# ==========================================
# DATABASE FUNCTIONS
# ==========================================

def register(username, password):
    c.execute(
        "INSERT INTO users VALUES (?, ?)",
        (username, password)
    )
    conn.commit()


def login(username, password):
    c.execute(
        "SELECT * FROM users WHERE username=? AND password=?",
        (username, password)
    )
    return c.fetchone()

# ==========================================
# SESSION STATE
# ==========================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

if "data" not in st.session_state:
    st.session_state.data = None

# ==========================================
# TITLE
# ==========================================

st.title("📊 Dataset Analysis Dashboard")

# ==========================================
# LOGIN / REGISTER
# ==========================================

if not st.session_state.logged_in:

    menu = st.sidebar.selectbox(
        "Menu",
        ["Register", "Login"]
    )

    # -------------------------
    # REGISTER
    # -------------------------

    if menu == "Register":

        username = st.text_input("Username")

        password = st.text_input(
            "Password",
            type="password"
        )

        if st.button("Register"):

            try:

                register(
                    username,
                    password
                )

                st.success(
                    "Registration Successful"
                )

            except sqlite3.IntegrityError:

                st.error(
                    "Username already exists"
                )

    # -------------------------
    # LOGIN
    # -------------------------

    else:

        username = st.text_input("Username")

        password = st.text_input(
            "Password",
            type="password"
        )

        if st.button("Login"):

            if login(
                username,
                password
            ):

                st.session_state.logged_in = True
                st.session_state.username = username

                st.rerun()

            else:

                st.error(
                    "Invalid Username or Password"
                )

# ==========================================
# AFTER LOGIN
# ==========================================

else:

    st.sidebar.success(
        f"Welcome {st.session_state.username}"
    )

    page = st.sidebar.radio(
        "Dashboard",
        [
            "🏠 Home",
            "📂 Upload Dataset",
            "📋 Dataset Information",
            "🧹 Data Cleaning",
            "🔤 Label Encoding",
            "🌾 Season Details",
            "🤖 Model Prediction",
            "🚪 Logout"
        ]
    )

    # ==========================================
    # HOME
    # ==========================================

    if page == "🏠 Home":

        st.header("🏠 Home")

        st.write("""
        Welcome to the Dataset Analysis Dashboard.

        This project provides:

        ✅ Dataset Upload

        ✅ Dataset Information

        ✅ Data Cleaning

        ✅ Label Encoding

        ✅ Season Prediction using XGBoost

        ✅ User Defined Prediction

        """)

    # ==========================================
    # UPLOAD DATASET
    # ==========================================

    elif page == "📂 Upload Dataset":

        uploaded_file = st.file_uploader(
            "Upload CSV File",
            type=["csv"]
        )

        if uploaded_file is not None:

            df = pd.read_csv(uploaded_file)

            st.session_state.data = df

            st.success("Dataset Uploaded Successfully")

            st.dataframe(df)

    # ==========================================
    # DATASET INFORMATION
    # ==========================================

    elif page == "📋 Dataset Information":

        if st.session_state.data is None:

            st.warning("Please upload dataset first.")

        else:

            df = st.session_state.data

            st.subheader("First 5 Rows")
            st.dataframe(df.head())

            st.subheader("Last 5 Rows")
            st.dataframe(df.tail())

            st.subheader("Dataset Shape")
            st.write(df.shape)

            st.subheader("Column Names")
            st.write(df.columns.tolist())

            st.subheader("Data Types")
            st.write(df.dtypes)

            st.subheader("Statistical Summary")
            st.write(df.describe())

    # ==========================================
    # DATA CLEANING
    # ==========================================

    elif page == "🧹 Data Cleaning":

        if st.session_state.data is None:

            st.warning("Please upload dataset first.")

        else:

            df = st.session_state.data

            st.subheader("Missing Values")

            st.write(df.isnull().sum())

            st.subheader("Duplicate Rows")

            st.write(df.duplicated().sum())

            if st.button("Remove Missing Values"):

                df = df.ffill()

                st.session_state.data = df

                st.success("Missing Values Removed")

                st.dataframe(df)

            if st.button("Remove Duplicate Rows"):

                df = df.drop_duplicates()

                st.session_state.data = df

                st.success("Duplicate Rows Removed")

                st.dataframe(df)

    # ==========================================
    # LABEL ENCODING
    # ==========================================

    elif page == "🔤 Label Encoding":

        if st.session_state.data is None:

            st.warning("Please upload dataset first.")

        else:

            df = st.session_state.data.copy()

            for col in df.columns:

                if df[col].dtype == "object":

                    encoder = LabelEncoder()

                    df[col] = encoder.fit_transform(
                        df[col].astype(str)
                    )

            st.success("Label Encoding Completed")

            st.dataframe(df)

    # ==========================================
    # SEASON DETAILS (EXPANDED INSIGHTS)
    # ==========================================

    elif page == "🌾 Season Details":

        st.header("🌾 Deep Dive: Agricultural Season Insights")
        st.write("Indian agriculture pattern analysis models depend highly on specific environmental and geographical features mapped down below:")

        # Detailed Season Information Table
        season_data = {
            "Season Name": ["Kharif", "Rabi", "Zaid (Summer)"],
            "Months Range": ["June – October (Monsoon onset)", "November – April (Winter onset)", "March – June (Dry season)"],
            "Major Crops In Dataset": ["Coconut, Rice, Sugarcane, Maize", "Wheat, Mustard, Barley, Gram", "Watermelon, Cucumber, Pulses"],
            "Rainfall Range Requirement": ["High Rainfall (Generally > 1500mm)", "Moderate to Low (Residual moisture + winter showers)", "Very Minimal Rainfall (Needs artificial systems)"]
        }
        df_season = pd.DataFrame(season_data)
        st.table(df_season)

        # Dataset Mapped Technical Insights
        st.subheader("📊 Dataset Feature-Wise Relationship Mapping")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **1. Soil Type & Suitability**
            * **Alluvial & Black Soil:** Highly visible in both *Kharif* and *Rabi* logs due to high moisture retention.
            * **Sandy/Red Soil:** Mostly correlates with low-moisture cycles or localized micro-climates.
            
            **2. Temperature & Humidity Thresholds**
            * *Kharif* predictions show stable moderate temperatures combined with peak humidity levels ($>55\%$).
            * *Rabi* and *Zaid* show drastic temperature fluctuations but significantly lower ambient humidity.
            """)
            
        with col2:
            st.markdown("""
            **3. Irrigation Dependency**
            * **Drip/Sprinkler Systems:** Frequently recorded under *Zaid* or dry *Rabi* seasons to optimize water supply.
            * **Rain-fed Operations:** Almost exclusively matches heavy monsoon *Kharif* timelines.
            
            **4. Yield & Price Elasticity Matrix**
            * High area allocations usually occur in *Kharif* crops (e.g., Rice/Coconut), making yield calculations highly sensitive to rainfall shifts.
            """)

        st.info("💡 Hint: These detailed target variables help the XGBoost Booster tree structure make cleaner leaf segment split decisions during evaluation loops.")

# ==========================================
# MODEL PREDICTION
# ==========================================

    elif page == "🤖 Model Prediction":

        if st.session_state.data is None:

            st.warning("Please upload dataset first.")

        else:

            model_file = st.file_uploader(
                "Upload season_prediction_model.pkl",
                type=["pkl"]
            )

            if model_file is not None:

                model = joblib.load(model_file)

                df = st.session_state.data.copy()

                # -----------------------------
                # Label Encoding
                # -----------------------------

                encoders = {}

                for col in df.columns:

                    if df[col].dtype == "object":

                        le = LabelEncoder()

                        df[col] = le.fit_transform(
                            df[col].astype(str)
                        )

                        encoders[col] = le

                # -----------------------------
                # Target Column
                # -----------------------------

                if "Season" in df.columns:

                    y = df["Season"]

                    X = df.drop(columns=["Season"])

                else:

                    y = None

                    X = df.copy()

                # -----------------------------
                # Match Training Features
                # -----------------------------

                try:

                    model_columns = model.get_booster().feature_names

                    # Remove target column if present
                    model_columns = [c for c in model_columns if c != 'Season']

                    X = X.reindex(
                        columns=model_columns,
                        fill_value=0
                    )

                except:

                    st.error("Unable to read model features.")

                # -----------------------------
                # Predict Dataset
                # -----------------------------

                if st.button("Predict Dataset"):

                    prediction = model.predict(X)

                    st.subheader("Prediction")

                    st.write(prediction)

                    if y is not None:

                        try:

                            acc = accuracy_score(
                                y,
                                prediction
                            )

                            st.metric(
                                "Accuracy",
                                f"{acc*100:.2f}%"
                            )

                        except:

                            pass

                # -----------------------------
                # User Input
                # -----------------------------

                st.markdown("---")

                st.subheader("User Input Prediction")

                user = {}

                for col in model_columns:

                    if col in st.session_state.data.columns:

                        if pd.api.types.is_numeric_dtype(
                            st.session_state.data[col]
                        ):

                            user[col] = st.number_input(
                                col,
                                value=float(
                                    st.session_state.data[col].iloc[0]
                                )
                            )

                        else:

                            values = list(
                                st.session_state.data[col]
                                .astype(str)
                                .unique()
                            )

                            user[col] = st.selectbox(
                                col,
                                values
                            )

                    else:

                        user[col] = 0

                if st.button("Predict User Input"):

                    input_df = pd.DataFrame([user])

                    for col in input_df.columns:

                        if col in encoders:

                            input_df[col] = encoders[col].transform(
                                input_df[col].astype(str)
                            )

                    input_df = input_df.reindex(
                        columns=model_columns,
                        fill_value=0
                    )

                    pred = model.predict(input_df)

                    st.success(
                        f"Predicted Season : {pred[0]}"
                    )

    # ==========================================
    # LOGOUT
    # ==========================================

    elif page == "🚪 Logout":

        st.session_state.logged_in = False

        st.session_state.username = ""

        st.session_state.data = None

        st.success("Logged Out Successfully")

        st.rerun()