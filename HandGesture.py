import cv2
import numpy as np
from collections import deque

cap = cv2.VideoCapture(0)

bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=40)

history = deque(maxlen=10)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    roi = frame[100:400, 100:400]
    cv2.rectangle(frame, (100,100), (400,400), (0,255,0), 2)

    # -------- BACKGROUND MASK --------
    fg_mask = bg_subtractor.apply(roi)

    kernel = np.ones((5,5), np.uint8)
    fg_mask = cv2.medianBlur(fg_mask, 5)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

    # -------- SKIN MASK --------
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    lower_skin = np.array([0, 30, 60], dtype=np.uint8)
    upper_skin = np.array([25, 255, 255], dtype=np.uint8)

    skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
    skin_mask = cv2.GaussianBlur(skin_mask, (5,5), 0)

    # -------- SMART COMBINATION (FIX) --------
    combined_mask = cv2.bitwise_or(fg_mask, skin_mask)

    # Clean mask
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)

    # -------- FIND CONTOURS --------
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    finger_count = 0

    if contours:
        cnt = max(contours, key=cv2.contourArea)

        if cv2.contourArea(cnt) > 5000:

            hull = cv2.convexHull(cnt)
            cv2.drawContours(roi, [cnt], -1, (0,255,0), 2)

            hull_indices = cv2.convexHull(cnt, returnPoints=False)

            if hull_indices is not None and len(hull_indices) > 3:
                defects = cv2.convexityDefects(cnt, hull_indices)

                if defects is not None:
                    for i in range(defects.shape[0]):
                        s, e, f, d = defects[i, 0]

                        start = tuple(cnt[s][0])
                        end = tuple(cnt[e][0])
                        far = tuple(cnt[f][0])

                        a = np.linalg.norm(np.array(end) - np.array(start))
                        b = np.linalg.norm(np.array(far) - np.array(start))
                        c = np.linalg.norm(np.array(end) - np.array(far))

                        if b * c == 0:
                            continue

                        angle = np.arccos((b**2 + c**2 - a**2) / (2*b*c)) * 57

                        if angle < 100 and d > 8000:
                            finger_count += 1
                            cv2.circle(roi, far, 5, (255,0,0), -1)

            finger_count += 1

    # -------- SMOOTHING --------
    history.append(finger_count)

    if len(history) == history.maxlen:
        stable_count = max(set(history), key=history.count)
    else:
        stable_count = finger_count

    # -------- DISPLAY --------
    cv2.putText(frame, f'Fingers: {stable_count}', (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)

    cv2.imshow("Mask", combined_mask)
    cv2.imshow("Frame", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()








