import cv2
import face_recognition
import pickle
from datetime import datetime
import os
import numpy as np

with open("encodings.pkl", "rb") as f:
    data = pickle.load(f)

known_encodings = data["encodings"]
known_names = data["names"]

print("Encodings Loaded Successfully")

if not os.path.isfile("attendance.csv"):
    with open("attendance.csv", "w") as f:
        f.write("Register No,NAME,DATE,TIME\n")

marked_attendance = set()

video = cv2.VideoCapture(0)

if not video.isOpened():
    print("Error: Could not open camera")
    exit()

print("Press Q or ESC to quit")

while True:

    ret, frame = video.read()

    if not ret:
        print("Failed to grab frame")
        break

    small_frame = cv2.resize(
        frame,
        (0, 0),
        fx=0.25,
        fy=0.25
    )

    rgb_small_frame = cv2.cvtColor(
        small_frame,
        cv2.COLOR_BGR2RGB
    )

    face_locations = face_recognition.face_locations(
        rgb_small_frame,
        model="hog"
    )

    face_encodings = face_recognition.face_encodings(
        rgb_small_frame,
        face_locations
    )

    for face_encoding, face_location in zip(
        face_encodings,
        face_locations
    ):

        matches = face_recognition.compare_faces(
            known_encodings,
            face_encoding,
            tolerance=0.40
        )

        face_distances = face_recognition.face_distance(
            known_encodings,
            face_encoding
        )

        best_match_index = np.argmin(face_distances)

        name = "Unknown"

        if face_distances[best_match_index] < 0.40:

            name = known_names[best_match_index]

            register_no = name.split("_")[0]

            student_name = " ".join(
                name.split("_")[1:]
            )

            now = datetime.now()

            date = now.strftime("%Y-%m-%d")
            time = now.strftime("%H:%M:%S")

            unique_entry = f"{name}_{date}"

            if unique_entry not in marked_attendance:

                with open("attendance.csv", "a") as f:
                    f.write(
                        f"{register_no},{student_name},{date},{time}\n"
                    )

                marked_attendance.add(unique_entry)

                print(
                    f"Attendance Marked: {student_name}"
                )

        else:
            name = "Unknown"

        top, right, bottom, left = face_location

        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            name,
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow(
        "Face Recognition Attendance System",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q') or key == ord('Q') or key == 27:
        print("Exiting Attendance System...")
        break

video.release()
cv2.destroyAllWindows()
cv2.waitKey(1)

print("Program Closed Successfully")