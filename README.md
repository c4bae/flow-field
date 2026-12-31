# flow-field

<p align="center">
  <img src="docs/examples/TylerHobbsFidenza2.png" alt="Black curved strokes following a flow field, from Fidenza by Tyler Hobbs" width="700">
  <br>
  <sub>From <em>Fidenza</em> by <a href="https://www.tylerxhobbs.com">Tyler Hobbs</a></sub>
</p>

Experiments in teaching a program to make flow fields, using reinforcement learning.

Every experiment has the same goal: find the 9 settings that make a flow-field drawing match a target image. Python (numpy + Pillow) renders the drawing, and the reward is how closely it matches the target, scored with Intersection over Union (IoU) on blurred images. What changes is how the settings get picked:

1. **Random search:** guess randomly and keep the best (the baseline).
2. **REINFORCE:** nudge the settings and move toward what scores higher.
3. **Neural network policy:** a small PyTorch model picks the settings (planned).

> **Note:** To keep things simple, the current renderer is best suited to circles. Its `swirl` setting bends the flow around a center point, and the lines start on a ring around that same point. A more flexible renderer, able to draw other shapes, is planned for training the neural network.

## Baseline: random search

Before training a policy, I tried random search to get a score to beat. Each run picks random settings, renders them, and scores the drawing against the target. Only the best drawing is kept, and nothing is learned from one run to the next.

IoU is the ink both images share, divided by the ink in either one. 1 is a perfect match and 0 is no overlap.


| Runs     | Best IoU | Best drawing vs. target                                       |
| -------: | :------: | :-----------------------------------------------------------: |
| 1,000    | 0.23     | ![Best of 1,000 runs](docs/random_search/1000_random.png)     |
| 10,000   | 0.29     | ![Best of 10,000 runs](docs/random_search/10000_random.png)   |
| 100,000  | 0.45     | ![Best of 100,000 runs](docs/random_search/100000_random.png) |
| 500,000  | 0.55     | ![Best of 500,000 runs](docs/random_search/500000_random.png) |

**What I found**

- **It takes a lot of runs to get a good score.** Going from 1,000 to 500,000 runs is 500x the work, and the best score went from 0.23 to 0.55.

- **IoU is strict with thin lines.** The 500,000-run drawing looks like a circle, but it only scores 0.55. Being a few pixels off is enough to miss most of the target's outline.

## REINFORCE

Random search never learns from its past tries. REINFORCE does. All 9 settings start at 0.5 (the middle of their range), and each epoch does the following:

1. Render the current settings and score them. This IoU is the baseline.
2. Make 16 copies of the settings, each with small random nudges, and score each copy.
3. For each setting, calculate `push = nudge * (copy's IoU - baseline IoU)` and average it over the 16 copies. Nudges that beat the baseline pull the settings toward them, and nudges that did worse push them away.
4. Add `learning rate * average push` to the settings, then repeat.

The best settings seen along the way are kept, since a single step can make the score worse. These runs use a learning rate of 10 and nudges with a standard deviation of 0.05. Each epoch is 17 renders (16 copies + 1 baseline).

| Epochs | Renders | Best IoU | Best drawing vs. target                                     |
| -----: | ------: | :------: | :---------------------------------------------------------: |
| 100    | 1,700   | 0.34     | ![Best of 100 epochs](docs/REINFORCE/100_reinforce.png)     |
| 1,000  | 17,000  | 0.77     | ![Best of 1,000 epochs](docs/REINFORCE/1000_reinforce.png)  |
| 10,000 | 170,000 | 0.80     | ![Best of 10,000 epochs](docs/REINFORCE/10000_reinforce.png) |

**What I found**

- **Learning beats guessing.** REINFORCE scored 0.77 with 17,000 renders. Random search scored 0.55 with 500,000, which is about 29x more.

- **More epochs help less and less.** Going from 1,000 to 10,000 epochs is 10x the work, but the best score only went from 0.77 to 0.80.

Run it with `python src/train.py`. There's no fixed seed, so the results change each time.
