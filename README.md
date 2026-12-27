# flow-field

A small RL experiment around teaching a tiny neural network to make art with code

A small PyTorch policy picks the settings for a flow-field drawing. Python (numpy + Pillow) renders the drawing. The reward is how close the drawing looks to a target silhouette image, scored with Intersection over Union (IoU) on blurred images. The model's weights are nudged toward settings that score higher, and the loop repeats.

## How the training loop works

to be added

## Baseline: random search

Before training a policy, I tried random search to get a score to beat. Each run picks random settings, renders them, and scores the drawing against the target. Only the best drawing is kept, and nothing is learned from one run to the next.

IoU is the ink both images share, divided by the ink in either one. 1 is a perfect match and 0 is no overlap.


| Runs    | Best IoU | Best drawing vs. target                                       |
| -------: | :--------: | :-------------------------------------------------------------: |
| 1,000   | 0.19     | ![Best of 1,000 runs](docs/random_search/1000_random.png)     |
| 10,000  | 0.26     | ![Best of 10,000 runs](docs/random_search/10000_random.png)   |
| 100,000 | 0.31     | ![Best of 100,000 runs](docs/random_search/100000_random.png) |
| 500,000 | 0.34     | ![Best of 500,000 runs](docs/random_search/500000_random.png) |


**What I found**

- **More runs help less and less.** Going from 1,000 to 500,000 runs is 500x the work, but the best score only went from 0.19 to 0.34.

- **A higher score doesn't always look better.** The 100,000-run drawing looks more like a circle than the 500,000-run one, even though it scores lower. IoU only measures ink overlap, not shape.

Run it with `python src/train.py`. There's no fixed seed, so the results change each time.