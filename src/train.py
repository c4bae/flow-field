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


# Best score using REINFORCE algorithm
def reinforce(
    target_path: str, epochs: int, learning_rate: int
) -> tuple[float, list[float]]:
    batch_size = 16
    baseline = 0
    best_iou = 0
    best_params = None

    # Start with all params at 0.5
    params_row = np.array(
        [[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]], dtype=np.float32
    )

    with Image.open(target_path) as target_img:
        for _ in range(epochs):
            # Extend the params to rows = batch_size (with the same rows)
            params = np.repeat(params_row, batch_size, axis=0)

            output_img = render(params_row[0])
            baseline = iou_reward(output_img, target_img)

            # Update best set of params if appropriate
            if baseline > best_iou:
                best_iou = baseline
                best_params = params_row.copy()

            nudge = rng.normal(loc=0, scale=0.05, size=(batch_size, 9))
            nudged_params = nudge + params

            ious_differences = []
            for row_params in nudged_params:
                output_img = render(row_params)
                iou = iou_reward(output_img, target_img)
                ious_differences.append(iou - baseline)

            # Isolate each param's n nudged values (n = batch size) in a 1D np array
            pushes = [0] * 9
            for col in range(9):
                nudge_row = nudge[:, col]
                # Push = nudge amount * (output IoU - baseline IoU)
                push = np.mean(nudge_row * ious_differences)
                pushes[col] = push

            # Apply pushes to our original parameters, and reassign params_row
            params_row[0] = (
                params_row + np.array(pushes, dtype=np.float32) * learning_rate
            )
            params_row[0] = np.clip(params_row[0], 0, 1)

        return (best_iou, best_params[0])


if __name__ == "__main__":
    ### REINFORCE ALGORITHM
    epochs = 10000
    learning_rate = 10
    target_path = "./data/circle.png"
    score, params = reinforce(target_path, epochs, learning_rate)
    img = render(params)

    # Add score and iteration count text to output image
    img = ImageOps.expand(img, border=(0, 0, 0, 2), fill="black")
    img = ImageOps.expand(img, border=(0, 0, 0, 20), fill="white")
    draw = ImageDraw.Draw(img)

    draw.text((5, 134), f"IoU: {score:.2f}, Epochs (bs = 16): {epochs}")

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

    canvas.save(f"./outputs/{epochs}_reinforce.png")

    ### RANDOM SEARCH ALGORITHM
    # num_iterations = 500000
    # target_path = "./data/circle.png"
    # score, params = random_search(target_path, num_iterations)
    # img = render(params)

    # # Add score and iteration count text to output image
    # img = ImageOps.expand(img, border=(0, 0, 0, 2), fill="black")
    # img = ImageOps.expand(img, border=(0, 0, 0, 20), fill="white")
    # draw = ImageDraw.Draw(img)

    # draw.text((5, 134), f"IoU: {score:.2f}, Runs: {num_iterations}")

    # # Combine target image with output image to make one final image
    # canvas = Image.new("RGB", (258, 150))
    # with Image.open(target_path) as target_img:
    #     # Add appropriate borders and "target image" text
    #     target_img = ImageOps.expand(target_img, border=(0, 0, 0, 2), fill="black")
    #     target_img = ImageOps.expand(target_img, border=(0, 0, 0, 20), fill="white")
    #     draw = ImageDraw.Draw(target_img)

    #     draw.text((64, 140), f"Target Image", anchor="mm")

    #     canvas.paste(img, (0, 0))
    #     canvas.paste(target_img, (130, 0))

    # canvas.save(f"./outputs/{num_iterations}_random.png")
