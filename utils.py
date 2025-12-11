import numpy as np
import cv2
from typing import Tuple, List

# Return the HSV colourspace with a lower and upper limit of the hues (for range of detection)
def get_limits(
        color: Tuple[int, int, int], low_tol: int=10, high_tol: int=10, sat: Tuple[int, int]=[100, 255], val: Tuple[int, int]=[100, 255]
    ) -> List[Tuple[np.ndarray, np.ndarray]]:

    """
    Convert a BGR colour to two HSV ranges that represent a hue range 
    which wraps around (0 -> 179 or 179 -> 0). Always returns two ranges.
    """

    # Convert BGR -> HSV
    c = np.uint8([[color]]) 
    hsv_c = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)

    # Seperate the hue, saturation and value
    h, s, v = hsv_c[0][0]

    # For subtraction (into potential negatives), h must be an integer
    h_int = int(h)

    # low and high ranges for hue
    low = h_int - low_tol
    high = h_int + high_tol

    #Initialize both ranges to be empty by default
    lower1 = upper1 = np.zeros(3, dtype=np.uint8)
    lower2 = upper2 = np.zeros(3, dtype=np.uint8)

    if (low >= 0) and (high <= 179): # Normal cases: hue between 0-179
        lower1 = np.array([low, sat[0], val[0]], dtype=np.uint8)
        upper1 = np.array([high, sat[1], val[1]], dtype=np.uint8)
    
    elif (low < 0): # RED CASES: red is around hue=0
        # Wraps below 0 to around ~170
        lower1 = np.array([0, sat[0], val[0]], dtype=np.uint8)
        upper1= np.array([high, sat[1], val[1]], dtype=np.uint8)

        lower2 = np.array([179 + low, sat[0], val[0]], dtype=np.uint8)
        upper2= np.array([179, sat[1], val[1]], dtype=np.uint8)

    elif (high > 179): # RED CASES: red is around hue=179
        # Wraps above 179 to around ~10
        lower1 = np.array([low, sat[0], val[0]], dtype=np.uint8)
        upper1= np.array([179, sat[1], val[1]], dtype=np.uint8)

        lower2 = np.array([0, sat[0], val[0]], dtype=np.uint8)
        upper2= np.array([high - 179, sat[1], val[1]], dtype=np.uint8)

    
    return [(lower1, upper1), (lower2, upper2)]
