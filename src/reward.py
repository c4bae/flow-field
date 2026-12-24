import numpy as np
from PIL import Image, ImageFilter


# Use Intersection over Union (IoU) to output % overlap
def iou_reward(output_path: str, target_path: str) -> int:
    total = res = 0
    with Image.open(target_path) as img:
        target_blurred = img.filter(ImageFilter.GaussianBlur(radius=2))

        # Convert target image to a numpy array of grayscale values (uint8)
        # Use 1 - np.array to associate black pixels with 1 and white pixels with 0
        target_pixels = 1 - np.array(target_blurred.convert("L"), dtype=np.int32) / 255

        with Image.open(output_path) as img:
            output_blurred = img.filter(ImageFilter.GaussianBlur(radius=2))
            output_pixels = (
                1 - np.array(output_blurred.convert("L"), dtype=np.int32) / 255
            )

            if (
                target_pixels.shape[0] != output_pixels.shape[0]
                or target_pixels.shape[1] != output_pixels.shape[1]
            ):
                # Output image and target image must have same dimensions
                raise ValueError("Images must have the same dimensions")

            intersection = np.sum(np.minimum(target_pixels, output_pixels))
            union = np.sum(np.maximum(target_pixels, output_pixels))

            res = intersection / union

    return res


if __name__ == "__main__":
  print(avg_pixel_diff("./data/circle.png", "./outputs/circle_ish.png"))
