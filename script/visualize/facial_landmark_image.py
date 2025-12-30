import cv2
import mediapipe as mp

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
mp_face_mesh = mp_face_mesh.FaceMesh()


#Import loaded
image = cv2.imread('../../data/image_example_landmark/obama.jpg')
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # Convert BGR to RGB for OpenCV

#Facial landmarks
result = mp_face_mesh.process(rgb_image)

for facial_landmarks in result.multi_face_landmarks:
    for landmark in facial_landmarks.landmark:
        x = int(landmark.x * image.shape[1])
        y = int(landmark.y * image.shape[0])
        cv2.circle(image, (x, y), 1, (0, 255, 0), -1)
        print(f'Landmark {landmark}: ({x}, {y})')
 
cv2.imshow('Obama Image', image)
cv2.waitKey(0)