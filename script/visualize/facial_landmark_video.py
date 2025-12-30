import os
import sys

# 1. On configure le silence AVANT tout le reste
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # 3 = FATAL only (silence absolu ou presque)
os.environ['GLOG_minloglevel'] = '3'      # Bloque les logs de style Google/Abseil

import cv2
import mediapipe as mp



# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
mp_face_mesh = mp_face_mesh.FaceMesh()

cap = cv2.VideoCapture('../../data/video_example_landmark/jack-arnd.mp4')

while True:
    #Import video
    ret, frame = cap.read()
    if not ret:
        break
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # Convert BGR to RGB for OpenCV

    #Facial landmarks
    result = mp_face_mesh.process(rgb_frame)

    #Draw facial landmarks
    for facial_landmarks in result.multi_face_landmarks:
        for landmark in facial_landmarks.landmark:
            x = int(landmark.x * frame.shape[1])
            y = int(landmark.y * frame.shape[0])
            cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)
    
    cv2.imshow('Jack', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
            break
cap.release()
cv2.destroyAllWindows()