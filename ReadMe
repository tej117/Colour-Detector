# Real-Time Colour Detection

This project is a simple python-based real-time colour detection system using OpenCV that tracks objects by colour through a webcam feed. The system detects colors using preset HSV values for basic colors (red, green, blue, etc.) and features a custom detect mode that dynamically generates HSV ranges based on colors clicked in the video feed.

## What I learned

This project taught me a wide variety of computer vision concepts:
- Colour Spaces: Understanding BGR vs HSV and why HSV is better for colour detection.
- HSV Parameters: How hue, saturation, and brightenss values define colour ranges.
- Noise Filtering: Using morphological operations (erosion, dilation, closing) to reduce noise (false positives).
- Contour Tracking: Detecting and tracking colour objects in real-time.
- Mouse Interaction: Handling mouse input on OpenCV frames for interactive detection.
- Region Sampling: Averaging pixel regions to reduce noise compared to single-pixel sampling (for the interactive detection feature).

## Features

- 6 Preset Colours: Yellow, Orange, Red, Green, Blue, and Purple with optimized HSV ranges.
- Custom Click-to-Detect: Click any colour in the video feed to detect dynamically.
- Adaptive HSV Generation: For Custom Detection, automatically adjusts HSV parameters based on saturation and brightness values.
- Real-time Frame Proecessing: Smooth detection with morphological noise reduction.
- Visual Feedback: Draws green contours around detected regions in webcam feed. Additionally has another live feed with the mask where the white region shows the colour being detected. 

## How to Run

Execute the colour detector:
- `python colour_detector.py`

1. Start: Enter a preset colour name (yellow, orange, red, green, blue, purple).
2. Preset Mode: The system detects that colour in real-time.
3. Custom Mode: Press `d` to toggle detect mode, then click any colour in the video.
4. Switch Colours: Press `c` to change preset colours.
5. Exit: Press `q` to quit.

## Fine-Tuning

A lot of fine-tuning was needed to achieve accurate detections for both preset colours and the custom detection functionality. However, it isn't perfect and may not work well depending on the environment and lighting conditions.

### Using the Tester Tool

The `tester.py ` script allows you to customize the Hue, Saturation and Value (brightness) parameters to experiment with different HSV ranges.

This tool was built first and was essential for:
- Defining the HSV values for present colours (when converting BGR to HSV)
- Understanding how saturation and brightness impact detection ranges
- Calibrating detection for different lighting environments
- Experimenting with different colour ranges

This tool provides real-time feedback on how adjusting HSV parameters affects colour detection, which made it crucial for calibration.