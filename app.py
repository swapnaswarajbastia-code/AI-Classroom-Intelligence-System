import os
import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st


LOG_FILE = "classroom_log.csv"

st.set_page_config(
    page_title="AI Classroom Intelligence System",
    layout="wide",
)


def rerun_app():
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


def load_cascade(file_name):
    cascade_path = os.path.join(cv2.data.haarcascades, file_name)
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        st.error(f"Could not load OpenCV model: {file_name}")
        st.stop()
    return cascade


def create_log_file():
    columns = [
        "Timestamp",
        "Person",
        "Present",
        "Absent",
        "Chair_Empty",
        "Mobile",
        "Laptop",
    ]
    if not os.path.exists(LOG_FILE):
        pd.DataFrame(columns=columns).to_csv(LOG_FILE, index=False)


def detect_people(frame):
    resized = cv2.resize(frame, (640, 480))
    boxes, weights = person_detector.detectMultiScale(
        resized,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05,
    )

    x_scale = frame.shape[1] / 640
    y_scale = frame.shape[0] / 480
    people = []

    for (x, y, w, h), weight in zip(boxes, weights):
        if float(weight) < 0.35:
            continue
        people.append(
            (
                int(x * x_scale),
                int(y * y_scale),
                int(w * x_scale),
                int(h * y_scale),
            )
        )

    return people


def detect_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(35, 35),
    )


def detect_rectangular_objects(frame, min_area, label):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 60, 160)
    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    detections = []
    frame_area = frame.shape[0] * frame.shape[1]

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > frame_area * 0.30:
            continue

        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        if len(polygon) != 4:
            continue

        x, y, w, h = cv2.boundingRect(polygon)
        ratio = w / float(h)

        if label == "mobile" and not 0.30 <= ratio <= 0.80:
            continue
        if label == "laptop" and not 1.25 <= ratio <= 3.20:
            continue

        detections.append((x, y, w, h))

    return detections


def draw_boxes(frame, boxes, color, label):
    for x, y, w, h in boxes:
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame,
            label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )


def analyze_frame(frame, total_seats, mobile_min_area, laptop_min_area):
    people = detect_people(frame)
    faces = detect_faces(frame)
    mobiles = detect_rectangular_objects(frame, mobile_min_area, "mobile")
    laptops = detect_rectangular_objects(frame, laptop_min_area, "laptop")

    present = max(len(people), len(faces))
    absent = max(0, int(total_seats) - present)
    chair_empty = absent

    draw_boxes(frame, people, (0, 180, 0), "Person")
    draw_boxes(frame, faces, (255, 255, 0), "Present")
    draw_boxes(frame, mobiles, (0, 0, 255), "Mobile")
    draw_boxes(frame, laptops, (255, 120, 0), "Laptop")

    cv2.putText(
        frame,
        f"Present: {present}  Absent: {absent}  Empty chairs: {chair_empty}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    metrics = {
        "Person": len(people),
        "Present": present,
        "Absent": absent,
        "Chair_Empty": chair_empty,
        "Mobile": len(mobiles),
        "Laptop": len(laptops),
    }
    return frame, metrics


def save_metrics(metrics):
    row = pd.DataFrame(
        {
            "Timestamp": [datetime.now()],
            **{key: [value] for key, value in metrics.items()},
        }
    )
    row.to_csv(LOG_FILE, mode="a", header=False, index=False)


def show_metrics(metrics):
    cols = st.columns(6)
    cols[0].metric("Person", metrics["Person"])
    cols[1].metric("Present", metrics["Present"])
    cols[2].metric("Absent", metrics["Absent"])
    cols[3].metric("Chair empty", metrics["Chair_Empty"])
    cols[4].metric("Mobile", metrics["Mobile"])
    cols[5].metric("Laptop", metrics["Laptop"])


def image_upload_to_frame(uploaded_image):
    image_bytes = np.frombuffer(uploaded_image.getvalue(), np.uint8)
    frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        st.error("Could not read the image.")
        st.stop()
    return frame


face_cascade = load_cascade("haarcascade_frontalface_default.xml")
person_detector = cv2.HOGDescriptor()
person_detector.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
create_log_file()

if "camera_running" not in st.session_state:
    st.session_state.camera_running = False

st.title("AI Classroom Intelligence System")

with st.sidebar:
    st.header("Live Detection")
    source = st.radio(
        "Camera mode",
        ["Live local camera", "Browser photo"],
        help="Live local camera is for VS Code. Browser photo works on Streamlit Cloud.",
    )
    total_seats = st.number_input("Total classroom seats", 1, 300, 40)
    camera_index = st.number_input("Camera index", 0, 5, 0)
    mobile_min_area = st.slider("Mobile sensitivity", 200, 5000, 900, 100)
    laptop_min_area = st.slider("Laptop sensitivity", 1000, 20000, 4500, 500)
    frame_delay = st.slider("Frame delay", 0.05, 1.00, 0.15, 0.05)

    if source == "Live local camera":
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Start", use_container_width=True):
                st.session_state.camera_running = True
        with col2:
            if st.button("Stop", use_container_width=True):
                st.session_state.camera_running = False

frame_placeholder = st.empty()

if source == "Browser photo":
    st.session_state.camera_running = False
    camera_image = st.camera_input("Take a classroom photo")

    if camera_image is None:
        frame_placeholder.info("Allow camera permission, then take a photo.")
    else:
        frame = image_upload_to_frame(camera_image)
        annotated_frame, metrics = analyze_frame(
            frame,
            total_seats,
            mobile_min_area,
            laptop_min_area,
        )
        frame_placeholder.image(
            cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
            channels="RGB",
            width="stretch",
        )
        show_metrics(metrics)
        save_metrics(metrics)

elif st.session_state.camera_running:
    cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)

    if not cap.isOpened():
        st.error(
            "Cannot access live camera. Close Zoom/Camera apps, allow Windows camera "
            "permission for desktop apps, or try camera index 1."
        )
        st.session_state.camera_running = False
    else:
        ret, frame = cap.read()
        cap.release()

        if not ret:
            st.error("Cannot read from live camera. Try camera index 1 or 2.")
            st.session_state.camera_running = False
        else:
            annotated_frame, metrics = analyze_frame(
                frame,
                total_seats,
                mobile_min_area,
                laptop_min_area,
            )
            frame_placeholder.image(
                cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                channels="RGB",
                width="stretch",
            )
            show_metrics(metrics)
            save_metrics(metrics)

    time.sleep(float(frame_delay))
    if st.session_state.camera_running:
        rerun_app()
else:
    frame_placeholder.info("Press Start in the sidebar to open the live camera.")

st.subheader("Detection Records")

if os.path.exists(LOG_FILE):
    data = pd.read_csv(LOG_FILE)
    expected_columns = [
        "Person",
        "Present",
        "Absent",
        "Chair_Empty",
        "Mobile",
        "Laptop",
    ]
    st.dataframe(data.tail(25), width="stretch")

    if not data.empty and all(column in data.columns for column in expected_columns):
        st.line_chart(data[expected_columns].tail(100))
