# preprocessing.py
# Smart Household Medicine Intelligence System
# Image Preprocessing Module

import cv2
import numpy as np

class MedicinePreprocessor:
    """
    Handles all image preprocessing before detection and OCR.
    Steps: glare removal → brightness fix → sharpening → denoising
    """

    def remove_glare(self, image: np.ndarray) -> np.ndarray:
        """Remove bright glare spots using inpainting."""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        _, glare_mask = cv2.threshold(l, 220, 255, cv2.THRESH_BINARY)
        result = cv2.inpaint(image, glare_mask, 5, cv2.INPAINT_TELEA)
        return result

    def fix_brightness(self, image: np.ndarray) -> np.ndarray:
        """Apply CLAHE to improve contrast in dark/uneven images."""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    def sharpen(self, image: np.ndarray) -> np.ndarray:
        """Apply sharpening kernel to improve text clarity."""
        kernel = np.array([
            [ 0, -1,  0],
            [-1,  5, -1],
            [ 0, -1,  0]
        ])
        return cv2.filter2D(image, -1, kernel)

    def denoise(self, image: np.ndarray) -> np.ndarray:
        """Remove noise while preserving edges."""
        return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)

    def resize_for_ocr(self, image: np.ndarray, target_width: int = 1280) -> np.ndarray:
        """
        Resize image to a standard width for consistent OCR.
        PaddleOCR works best with images >= 640px wide.
        """
        h, w = image.shape[:2]
        if w < target_width:
            scale = target_width / w
            new_w = int(w * scale)
            new_h = int(h * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        return image

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Full preprocessing pipeline:
        1. Remove glare
        2. Fix brightness/contrast
        3. Sharpen
        4. Denoise
        5. Resize for OCR
        """
        image = self.remove_glare(image)
        image = self.fix_brightness(image)
        image = self.sharpen(image)
        image = self.denoise(image)
        image = self.resize_for_ocr(image)
        return image