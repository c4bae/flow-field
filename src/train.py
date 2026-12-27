import numpy as np
from PIL import Image, ImageDraw, ImageOps
from render import render, N_PARAMS
from reward import iou_reward

# Remove seed argument for different guesses with every run
rng = np.random.default_rng()


# Best score using random search technique (no gradient)
def random_search(target_path: str, n_trials: int) -> tuple[float, list[float]]:
    best = (0, None)
    upper_bound = np.nextafter(1.0, 1.1)
    with Image.open(target_path) as target_img:
        for i in range(n_trials):
            params = rng.uniform(0.0, upper_bound, N_PARAMS)

            img = render(params)
            iou = iou_reward(img, target_img)
            print(f"Iteration {i}: iou value of {iou}")
            if iou > best[0]:
                best = (iou, params)

    return best


if __name__ == "__main__":
    num_iterations = 500000
    target_path = "./data/circle.png"
    score, params = random_search(target_path, num_iterations)
    img = render(params)

    # Add score and iteration count text to output image
    img = ImageOps.expand(img, border=(0, 0, 0, 2), fill="black")
    img = ImageOps.expand(img, border=(0, 0, 0, 20), fill="white")
    draw = ImageDraw.Draw(img)

    draw.text((5, 134), f"IoU: {score:.2f}, Runs: {num_iterations}")

    # Combine target image with output image to make one final image
    canvas = Image.new("RGB", (258, 150))
    with Image.open(target_path) as target_img:
        # Add appropriate borders and "target image" text
        target_img = ImageOps.expand(target_img, border=(0, 0, 0, 2), fill="black")
        target_img = ImageOps.expand(target_img, border=(0, 0, 0, 20), fill="white")
        draw = ImageDraw.Draw(target_img)

        draw.text((64, 140), f"Target Image", anchor="mm")

        canvas.paste(img, (0, 0))
        canvas.paste(target_img, (130, 0))

    canvas.save(f"./outputs/{num_iterations}_random.png")
