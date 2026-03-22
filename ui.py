import streamlit as st
import numpy as np
import pickle

# Page config
st.set_page_config(
    page_title="Breast Cancer Predictor",
    page_icon="🧬",
    layout="wide"
)

# Load model
model = pickle.load(open('model.pkl', 'rb'))
columns = pickle.load(open('columns.pkl', 'rb'))

# Custom CSS (Clean + Professional UI)
st.markdown("""
<style>
body {
    background-color: #f4f6f9;
}
.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #2c3e50;
}
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #7f8c8d;
    margin-bottom: 30px;
}
.stButton>button {
    background-color: #3498db;
    color: white;
    font-size: 18px;
    border-radius: 10px;
    height: 3em;
    width: 100%;
}
.stButton>button:hover {
    background-color: #2980b9;
}
.result-box {
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    font-size: 22px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# Title Section
st.markdown('<div class="title">🧬 Breast Cancer Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-based detection of malignant or benign tumors</div>', unsafe_allow_html=True)

# Add Image Banner
st.image(
    "https://images.unsplash.com/photo-1581594693702-fbdc51b2763b",
    use_container_width=True
)

# Sidebar
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3774/3774299.png", width=120)
st.sidebar.title("About Project")
st.sidebar.write("""
This project uses Machine Learning to predict breast cancer.
- Model: Logistic Regression  
- Input: 30 medical features  
- Output: Cancer / No Cancer  
""")

# Input Section
st.markdown("## 🔍 Enter Patient Details")

col1, col2, col3 = st.columns(3)
input_data = []

for i, col in enumerate(columns):
    if i % 3 == 0:
        val = col1.number_input(col, min_value=0.0, format="%.5f")
    elif i % 3 == 1:
        val = col2.number_input(col, min_value=0.0, format="%.5f")
    else:
        val = col3.number_input(col, min_value=0.0, format="%.5f")
    
    input_data.append(val)

st.markdown("<br>", unsafe_allow_html=True)

# Prediction Button
if st.button("🔮 Predict Result"):
    input_array = np.array(input_data).reshape(1, -1)

    prediction = model.predict(input_array)

    st.markdown("<br>", unsafe_allow_html=True)

    if prediction[0] == 1:
        st.markdown(
            '<div class="result-box" style="background-color:#ffcccc;color:#c0392b;">⚠️ Malignant Tumor Detected</div>',
            unsafe_allow_html=True
        )
        st.progress(90)
    else:
        st.markdown(
            '<div class="result-box" style="background-color:#ccffcc;color:#27ae60;">✅ Benign Tumor (No Cancer)</div>',
            unsafe_allow_html=True
        )
        st.progress(30)

# Footer
st.markdown("---")
st.markdown("👩‍💻 Developed with Streamlit | AI ML Project")