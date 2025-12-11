import cv2
import numpy as np
from utils import get_limits

#List of colours to detect in bgr
colours = [("yellow", [0, 255, 255]),
           ("orange", [0, 165, 255]),
           ("red", [0, 0, 255]),
           ("green", [0, 255, 0]),
           ("blue", [255, 0, 0]),
           ("purple", [255, 0, 255])]

colour_mode = colours[4] #start with blue
hue_tolerance = 10
sat = (100, 255)
val = (100,255)

def nothing(x):
    pass

cv2.namedWindow('frame')
# create trackbars for tolerance, saturation and value (Can adjust for lighting and different colours)
cv2.createTrackbar('low tol','frame', 10, 50, nothing)
cv2.createTrackbar('high tol','frame', 10, 50, nothing)
cv2.createTrackbar('low sat','frame', 100, 255, nothing)
cv2.createTrackbar('low val','frame', 100, 255, nothing)
cv2.createTrackbar('high sat','frame', 255, 255, nothing)
cv2.createTrackbar('high val','frame', 255, 255, nothing)
# read webcam
webcam = cv2.VideoCapture(1) #front camera

#visualize webcam
while True:
    _, frame = webcam.read()

    #HSV is the more conveniant colour space to detect colours (AKA the hue channel is the most valuable)
    hsv_img = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    tol_low = cv2.getTrackbarPos('low tol', 'frame')
    tol_high = cv2.getTrackbarPos('high tol', 'frame')
    sat_low = cv2.getTrackbarPos('low sat', 'frame')
    val_low = cv2.getTrackbarPos('low val', 'frame')
    sat_high = cv2.getTrackbarPos('high sat', 'frame')
    val_high = cv2.getTrackbarPos('high val', 'frame')

    sat = (sat_low, sat_high)
    val = (val_low, sat_high)

    ranges = get_limits(color=colour_mode[1], low_tol=tol_low, high_tol=tol_high, sat=sat, val=val)

    # Note: hsv_img.shape[:2] drops channels, keeps width and height
    # Mask is now the size of the hsv_img (essentially the frame)
    mask = np.zeros(hsv_img.shape[:2], dtype=np.uint8)

    for lower, upper in colour_mode[1]:
        print("lower: ", lower, "upper: ", upper)
        mask |= cv2.inRange(hsv_img, lower, upper)

    # Morphology opening (performs erosion first and then dilation)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)

    # mask is already 'thresholded'
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        if (cv2.contourArea(cnt) > 200):
            #cv2.drawContours(frame, cnt, -1, (0, 0, 255), 4)
            x1, y1, w, h = cv2.boundingRect(cnt)
            frame = cv2.rectangle(frame, (x1, y1), (x1 + w, y1 + h), (0, 0, 255), 2)
            frame = cv2.putText(frame, colour_mode[0], (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow('mask', mask) # show the mask
    cv2.imshow('frame', frame) # show the frame

    # Continue to refresh frames and wait for a key to get pressed
    # 0xFF masks and retrieves the last 8 bits that tell which key got pressed
    key = cv2.waitKey(40) & 0xFF

    if (key == ord('b')):
        colour_mode = colours[4]
        print("Detecting blue!")
    elif (key == ord('g')):
        colour_mode = colours[3]
        print("Detecting green!")
    elif (key == ord('r')):
        colour_mode = colours[2]
        print("Detecting red!")
    elif (key == ord('y')):
        colour_mode = colours[0]
        print("Detecting yellow!")
    elif (key == ord('o')):
        colour_mode = colours[1]
        print("Detecting Orange!")
    elif (key == ord('p')):
        colour_mode = colours[5]
        print("Detecting Purple!")
    elif key == ord('q'): # Exit once user presses the q key
        break

webcam.release()
cv2.destroyAllWindows()