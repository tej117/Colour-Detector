# Colour Detection Class

import cv2
import numpy as np
from typing import Tuple, List

# Import function that grabs range of hues (hsv) based on bgr value
from utils import get_limits

class ColourDetector:
    """
    A real-time colour detection system using webcam feed. Supports both preset
    colours and custom click-to-detect functionality.
    """

    # Dictionary of colours to detect in hsv (two ranges to account for red)
    COLOURS = {
            'yellow': [([20, 50, 50], [45, 255, 255]), ([0, 0, 0], [0, 0, 0])],
            'orange': [([8, 140, 140], [20, 255, 255]), ([0, 0, 0], [0, 0, 0])],
            'red': [([0, 120, 120], [8, 255, 255]), ([165, 120, 120], [179, 255, 255])],
            'green': [([39, 50, 50], [81, 255, 255]), ([0, 0, 0], [0, 0, 0])],
            'blue': [([100, 165, 45], [140, 255, 255]), ([0, 0, 0], [0, 0, 0])],
            'purple': [([115, 100 , 80], [155, 255, 255]), ([0, 0, 0], [0, 0, 0])],
    }

    # Constants
    SAMPLE_SIZE = 5             # Pixel region size for sampling
    MIN_CONTOUR_AREA = 200      # Minimum area to detect as valid contour
    
    def __init__(self, video_source: int=1):
        """ Initialize the ColourDetector with a video source."""

        # Open a connection to the webcam and initialize the current frame to None
        self.frame = None
        self.webcam = cv2.VideoCapture(video_source)

        # Detect mode variables
        self.detect_mode = False
        self.clicked_pixel_bgr = None
        self.custom_ranges = None

    # =============== Mouse Interaction ===============

    def _on_mouse(self, event, x, y, flags, param):
        """
        Mouse callback function to capture pixel area values on click
        """
        # Check if the event was the left mouse button being clicked
        if (event == cv2.EVENT_LBUTTONDOWN and self.frame is not None):

            avg_bgr = self._sample_region(x, y)
            self.clicked_pixel_bgr = tuple(avg_bgr)

            # Convert to hsv
            pixel_hsv = cv2.cvtColor(np.uint8([[avg_bgr]]), cv2.COLOR_BGR2HSV)[0][0]
            h, s, v = pixel_hsv

            # Print sampled colour information
            print(f"Sample Region at ({x}, {y}) [{self.SAMPLE_SIZE}x{self.SAMPLE_SIZE}]")
            print(f"Average BGR: {avg_bgr}")
            print(f"HSV: H={h}, S={s}, V={v}")

            if self.detect_mode:
                self._generate_custom_ranges(h, s, v)

    def _sample_region(self, x: int, y: int) -> np.ndarray:
        # Sample size of region to reduce noise from individual pixels
        half_size = self.SAMPLE_SIZE // 2

        # Calculate bounds (with boundary checks)
        y_start = max(0, y - half_size)
        y_end = min(self.frame.shape[0], y + half_size + 1) # +1 to account for odd sample size
        x_start = max(0, x - half_size)
        x_end = min(self.frame.shape[1], x + half_size + 1)

        # Extract region and calculate average BGR
        region = self.frame[y_start:y_end, x_start:x_end]
        avg_bgr = np.mean(region, axis=(0, 1)).astype(np.uint8)
        return avg_bgr

    def _generate_custom_ranges(self, h: int, s: int, v: int):
        """Generate HSV ranges based on colour information"""

        hue_tol, sat_range, val_range = self._calculate_hue_parameters(s, v)

        # Generate custom_ranges for this pixel colour
        self.custom_ranges = get_limits(
            color=self.clicked_pixel_bgr, 
            low_tol=hue_tol, 
            high_tol=hue_tol, 
            sat=sat_range, 
            val=val_range
        )

        self._print_range_info(hue_tol, sat_range, val_range)

    def _calculate_hue_parameters(self, s: int, v: int) -> Tuple[int, Tuple[int, int], Tuple[int, int]]:
        """Calculate colour parameters based on saturation and value"""

        # Adjust saturation and hue tolerance based on pixel saturation
        if (s < 50): # Low saturation (grayscale/white/black)
            hue_tol = 30
            sat_range = (0, 100)
        else: 
            hue_tol = 10
            sat_range = (max(30, s - 50), 255)

        # Adjust for brightness depending on bright or dark colours
        if (v < 60): # Dark colours
            val_range = (0, min(255, v + 80))
        elif (v > 200): # Bright colours
            val_range = (max(0, v - 80), 255)
        else: # middle range
            val_range = (max(0, v - 60), min(255, v + 60))

        # Check to make sure val_lower is always less than val_upper
        if (val_range[0] >= val_range[1]):
            val_range = (max(0, val_range[1] - 50), val_range[1])
        
        return hue_tol, sat_range, val_range

    def _print_range_info(self, hue_tol: int, sat_range: Tuple[int, int], val_range: Tuple[int, int]):
        print("\nAdaptive parameters used:")
        print(f"  Hue tolerance: ±{hue_tol}")
        print(f"  Saturation range: {sat_range}")
        print(f"  Value range: {val_range}")
        print("\nGenerated HSV ranges:")
        print(f"  Range 1: {self.custom_ranges[0]}")
        print(f"  Range 2: {self.custom_ranges[1]}")
        print("Now detecting this color in the video feed!")

    # =============== Mask Creation ===============

    def _create_mask(self, hsv_img: np.ndarray, ranges: List[Tuple]) -> np.ndarray:
        """Create a binary mask from an HSV range"""
        # Mask is the size of the hsv_img (the frame)
        colour_mask = np.zeros(hsv_img.shape[:2], dtype=np.uint8)
        
        # Create a mask based on the specified HSV range
        for lower, upper in ranges:
            colour_mask |= cv2.inRange(hsv_img, np.array(lower), np.array(upper))
        
        return colour_mask

    def _create_colour_mask(self, colour: str) -> np.ndarray:
        """Create a colour mask for the specified colour based on HSV range."""
        # Check if the specified colour is in the predefined colour ranges
        if colour not in self.COLOURS:
            raise ValueError("Unsupported colour. Choose from: " + ', '.join(self.COLOURS.keys()))
        try:
            # Convert the frame to HSV
            hsv_img = cv2.cvtColor(self.frame, cv2.COLOR_BGR2HSV)
            # Create a mask based on the specified HSV range
            colour_mask = self._create_mask(hsv_img, self.COLOURS[colour])
            return colour_mask
        except Exception as e:
            print(f"Error creating colour mask: {e}")
            return None
        
    def _create_custom_colour_mask(self) -> np.ndarray:
        """Create a colour mask based on custom ranges from CLICKED pixel"""
        # Check if the specified colour is in the predefined colour ranges
        if self.custom_ranges is None:
            return np.zeros(self.frame.shape[:2], dtype=np.uint8)
        try:
            # Slight blur to reduce noise
            blurred = cv2.GaussianBlur(self.frame, (5, 5), 0)
            hsv_img = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
            # Mask is now the size of the hsv_img (essentially the frame)
            colour_mask = self._create_mask(hsv_img, self.custom_ranges)
            return colour_mask
        except Exception as e:
            print(f"Error creating custom colour mask: {e}")
            return None

    # =============== Mask Processing ===============

    def _remove_noise(self, mask: np.ndarray) -> np.ndarray:
        """Remove noise from the mask and ensure that strong detections get bolder"""

        # Perform erosion (remove noise) with 1 iteration
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
        # Perform dilation (emphasize the strong detections) with 2 iterations
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)
        # Remove small holes
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        return mask

    def _find_contours(self, mask: np.ndarray, colour: str = None):
        """Find and draw contours on detected color regions."""

        # mask is already 'thresholded', therefore can find contours
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            if (cv2.contourArea(cnt) > 200):
                cv2.drawContours(self.frame, cnt, -1, color=(0, 255, 0), thickness=3)
                # Create a box around the contour
                # x1, y1, w, h = cv2.boundingRect(cnt)
                # self.frame = cv2.rectangle(self.frame, (x1, y1), (x1 + w, y1 + h), (0, 0, 255), 2)
                # self.frame = cv2.putText(self.frame, colour, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # =============== Toggle Modes ===============

    def _toggle_detect_mode(self):
        """Toggle detect mode on/off between preset and custom colour detections"""
        self.detect_mode = not self.detect_mode

        if (self.detect_mode):
            print("DETECT MODE ENABLED")
            print("Click any pixel in the video feed to detect that colour")
            print("Press 'd' again to exit detect mode")
        else:
            print("DETECT MODE DISABLED")
            # Reset values
            self.custom_ranges = None
            self.clicked_pixel_bgr = None

    # =============== Display ===============

    def _add_detect_mode_status_text(self, frame: np.ndarray):
        """Add detect mode status text overlay to the frame"""
        if (self.detect_mode):
            text = "DETECT MODE - Click to sample color"
            cv2.putText(frame, text, 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    def _process_frame(self, colour: str):
        """Process a single frame based on current mode."""
        # Check if we're in detect mode with a custom colour selected
        if self.detect_mode and self.custom_ranges is not None:
            # Use custom colour detection
            mask = self._create_custom_colour_mask()
            self._add_detect_mode_status_text(self.frame)

        elif self.detect_mode:
            # In detect mode but no color selected yet
            # display_frame = self.frame.copy()
            self._add_detect_mode_status_text(self.frame)
            # cv2.imshow('frame', display_frame)
            # cv2.waitKey(40)
            return
        else:
            # NOT IN DETECTION MODE 
            mask = self._create_colour_mask(colour)

        mask = self._remove_noise(mask)
        self._find_contours(mask=mask)
        cv2.imshow('mask', mask) # show the mask

    def run(self):
        """
        Run the ColourDetector application, capturing video feed, applying a colour mask, and displaying it.
        """
        try:
            print("Please enter the colour you would like to set for detecting...\n")
            print(f"Colour Choices: {colour_detector.COLOURS.keys()}")
            colour = input("Specify Colour Mask: ")
            print(f"\nApplying {colour} color mask to video feed.")
            print("Press 'c' to change colour, 'd' for detect mode, or 'q' to quit window.\n")

            while True:
                _, self.frame = self.webcam.read()

                # Determine what mode it's in and process the frame
                self._process_frame(colour)

                #self.frame = cv2.bitwise_and(self.frame, self.frame, mask=mask) 

                cv2.imshow('frame', self.frame) # show the frame

                # Set mouse callback for the frame window
                cv2.setMouseCallback('frame', self._on_mouse)

                # Continue to refresh frames and wait for a key to get pressed
                # 0xFF masks and retrieves the last 8 bits that tell which key got pressed
                key = cv2.waitKey(40) & 0xFF

                if key == ord('q'): # Exit once user presses the q key
                    break
                elif (key == ord('c')):
                    if self.detect_mode:
                        print("\nExit detect mode first before changing preset colours for detection.")
                    else:
                        print(f'Color Choices: {colour_detector.COLOURS.keys()}')
                        colour = input("Specify Color Mask: ")
                        print(f'Applying {colour} color mask to video feed...')
                elif (key == ord('d')):
                    self._toggle_detect_mode()

            self._cleanup()
        except Exception as e:
            print(f"Error on running colour detector application: {e}")

    def _cleanup(self):
        """Release webcam and close windows"""
        self.webcam.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    # Create instance of ColourDetector and run the application
    colour_detector = ColourDetector(video_source=1)
    colour_detector.run()