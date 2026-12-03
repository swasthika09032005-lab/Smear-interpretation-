import streamlit as st
from PIL import Image
import numpy as np, cv2, json
from pathlib import Path
st.set_page_config(page_title="HemaSmart AI", page_icon="🩸", layout="wide")
st.title("🩸 HemaSmart AI")
st.subheader("Hematology smear image-learning prototype")
st.warning("Educational prototype only. A smear image alone cannot diagnose iron-deficiency anemia, sickle cell disease, thrombocytopenia or another condition. Not for patient care.")
MODEL=Path("models/hematology_detector.pt")
@st.cache_resource
def load_model():
    if not MODEL.exists(): return None
    from ultralytics import YOLO
    return YOLO(str(MODEL))
def stats(im):
    a=np.array(im.convert("RGB")); g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    return a.shape[1],a.shape[0],round(float(g.mean()),1),round(float(g.std()),1)
kind=st.sidebar.selectbox("Image category",["Peripheral blood smear","WBC teaching image","Platelet teaching image","Bone marrow smear","Reticulocyte image"])
conf=st.sidebar.slider("Detection confidence",0.1,0.9,0.35,0.05)
f=st.file_uploader("Upload de-identified teaching smear image",type=["png","jpg","jpeg","tif","tiff","bmp"])
if f:
    try:
        im=Image.open(f).convert("RGB"); w,h,b,c=stats(im)
        x,y=st.columns(2)
        with x: st.image(im,caption="Uploaded image",use_container_width=True)
        with y: st.write({"width_px":w,"height_px":h,"mean_brightness":b,"contrast_estimate":c}); st.caption("Technical image statistics only; not clinical image-quality assessment.")
        model=load_model()
        if model is None:
            st.error("Upload works, but automatic cell detection is not enabled: a trained model is not included. Train and validate a model using the separate Model Training package, then place it at models/hematology_detector.pt.")
        elif st.button("Analyse image",type="primary"):
            with st.spinner("Running research model..."):
                result=model.predict(np.array(im),conf=conf,verbose=False)[0]
            names=result.names; detections=[]
            if result.boxes is not None:
                for box in result.boxes:
                    i=int(box.cls.item()); detections.append({"label":str(names[i]),"confidence":round(float(box.conf.item()),3),"box_xyxy":[round(float(v),1) for v in box.xyxy[0].tolist()]})
            st.image(cv2.cvtColor(result.plot(),cv2.COLOR_BGR2RGB),caption="Candidate model detections",use_container_width=True)
            st.dataframe(detections,use_container_width=True)
            st.download_button("Download detections JSON",json.dumps({"image_category":kind,"detections":detections,"status":"Research/education only; not diagnosis"},indent=2),file_name="detections.json",mime="application/json")
            st.caption("Predictions are not confirmed cell counts or diagnoses. Review with qualified hematology supervision.")
    except Exception as e: st.error(f"Could not read image: {e}")
else: st.info("Upload a de-identified teaching image to begin.")
st.markdown("### Interpretation boundaries")
st.write("RBC morphology, WBC differential and platelet appearance require task-specific training and validation. A microscope photo cannot provide a validated platelet count or establish a disease diagnosis. Clinical interpretation may require CBC indices, iron studies, haemoglobin analysis and other confirmatory tests.")
st.caption("HemaSmart AI • Student demonstration • Never upload identifiable patient data.")
