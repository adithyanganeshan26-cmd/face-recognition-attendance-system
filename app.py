import streamlit as st
import pandas as pd
import cv2

st.set_page_config(
    page_title="Face Recognition Attendance System",
 
    layout="centered"
)

st.markdown(
    "<h1 style='text-align:center;'> Face Recognition Attendance System</h1>",
    unsafe_allow_html=True
)

if "camera_on" not in st.session_state:
    st.session_state.camera_on = False

col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    if st.button("▶ Start Camera", use_container_width=True):
        st.session_state.camera_on = True

with col2:
    if st.button("⏹ Stop Camera", use_container_width=True):
        st.session_state.camera_on = False

with col2:
    if st.button("📄 View Attendance", use_container_width=True):
        try:
            df = pd.read_csv("attendance.csv")
            st.subheader("Attendance Records")
            st.dataframe(df, use_container_width=True)
        except FileNotFoundError:
            st.error("attendance.csv file not found!")

if st.session_state.camera_on:
    st.info("Camera Running")

    cap = cv2.VideoCapture(0)

    frame_placeholder = st.empty()

    while st.session_state.camera_on:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        frame_placeholder.image(
            frame,
            channels="RGB",
            width=600
        )

    cap.release()

