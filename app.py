import streamlit as st
from ultralytics import YOLO
from PIL import Image

st.set_page_config(page_title="Deteksi Male & Female", layout="centered")
st.title("Deteksi Male & Female (YOLOv8)")

@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.5, 0.05)

uploaded_file = st.file_uploader("Pilih gambar untuk dites", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    results = model.predict(image, conf=conf_threshold)

    # Konversi hasil plot dari BGR ke RGB agar warna tampil normal di web
    res_plotted = results[0].plot()[:, :, ::-1]
    st.image(res_plotted, caption="Hasil Deteksi", use_container_width=True)

    # Hitung jumlah masing-masing kelas
    boxes = results[0].boxes
    names = model.names
    counts = {"male": 0, "female": 0}
    for cls_id in boxes.cls:
        label = names[int(cls_id)]
        if label in counts:
            counts[label] += 1

    col1, col2 = st.columns(2)
    col1.metric("Male", counts["male"])
    col2.metric("Female", counts["female"])