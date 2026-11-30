import cv2
import time
import math
from ultralytics import YOLO


cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Not Opened")
else:
    print("Opened")

ret, frame = cap.read()

keypoint_detector= YOLO("yolo26n-pose.pt")
object_detector = YOLO("yolo26n.pt")


last_time = time.time()

while True:
    ret, frame = cap.read()
    keypoint_detector_frame = keypoint_detector.track(frame, persist=True, verbose=False)



    object_detector_frame = object_detector.track(frame, persist=True, verbose=False)
    if not ret:
        print("End of video or error occured.")
        break

    
    midpoint_X = 0
    midpoint_Y = 0
    keypoint = keypoint_detector_frame[0].keypoints
    image = keypoint_detector_frame[0].plot()
    phoneConf = 0
    for j in range(len(object_detector_frame[0].boxes)):
            category = int(object_detector_frame[0].boxes.cls[j].item())
            confidence = object_detector_frame[0].boxes.conf[j].item()
            
            if category == 67 and confidence >= 0.5:          # 67 is cellphone
                phonex1, phoney1, phonex2, phoney2 = object_detector_frame[0].boxes.xyxy[j].tolist()
                phoneConf = confidence
                midpoint_X = (phonex1 + phonex2) / 2.0
                midpoint_Y = (phoney1 + phoney2) / 2.0
                cv2.circle(image, (int(midpoint_X), int(midpoint_Y)), 5, (0, 0, 255), -1) # phone midpoint

    if len(keypoint_detector_frame[0].boxes) > 0:
        leftWrist = keypoint.xy[0][9].tolist()
        rightWrist = keypoint.xy[0][10].tolist()
        leftElbow = keypoint.xy[0][7].tolist()
        rightElbow = keypoint.xy[0][8].tolist()

        leftWristConf = keypoint.conf[0][9].item()
        leftElbowConf = keypoint.conf[0][7].item()
        rightWristConf = keypoint.conf[0][10].item()
        rightElbowConf = keypoint.conf[0][8].item()

    inLeft = False
    inRight = False
    # formula of a circle is (x-h)^2 + (x-y)^2 < r^2 or = r^2 or > r^2, we want to be <= (on boundary or inside)
    if (leftWristConf >= 0.50 and leftElbowConf >= 0.50):
        radiusLeft = 0.6 * (math.dist(leftWrist, leftElbow))
        cv2.circle(image, (int(leftWrist[0]), int(leftWrist[1])), int(radiusLeft), (0, 255, 50), 2)

        if (phoneConf >= 0.5):
            r2Left = radiusLeft * radiusLeft
            xForm = leftWrist[0] - midpoint_X
            yForm = leftWrist[1] - midpoint_Y

            if ((xForm * xForm) + (yForm * yForm) <= r2Left):
                inLeft = True
            

    if (rightWristConf >= 0.50 and rightElbowConf >= 0.50):
        radiusRight = 0.6 * (math.dist(rightWrist, rightElbow))
        cv2.circle(image, (int(rightWrist[0]), int(rightWrist[1])), int(radiusRight), (0, 50, 250), 2)

        if (phoneConf >= 0.5):
            r2Right = radiusRight * radiusRight
            xForm = rightWrist[0] - midpoint_X
            yForm = rightWrist[1] - midpoint_Y

            if ((xForm * xForm) + (yForm * yForm) <= r2Right):
                inRight = True


    if (time.time() - last_time >= 3):
        print(leftWrist)
        print(leftWristConf)
        print(rightWrist)
        print(rightWristConf)
        if (inRight == True):
            print("Phone in right hand")
        if (inLeft == True):
            print("Phone in left hand")
        print("\n\n")
        last_time = time.time()

    cv2.imshow("Video Frame", image)
    
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows
