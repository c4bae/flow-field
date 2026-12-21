# flow-field

A small reinforcement learning experiment: teach a tiny model to make art with code.

A small PyTorch policy picks the settings for a flow-field drawing. Python (numpy + Pillow) renders the drawing. The reward is how close the drawing looks to a target silhouette image, scored with a blurred pixel difference plus SSIM. The model's weights are nudged toward settings that score higher, and the loop repeats.

## How the training loop works

![Flow-field RL training loop](docs/flow-field-rl-loop.svg)

1. **Target image**: the picture we want to match (for example, a cat silhouette).
2. **Tiny model picks settings**: the policy outputs flow-field parameters.
3. **Render**: draw the flow field with those settings.
4. **Reward**: compare the drawing to the target (blurred pixel difference + SSIM).
5. **Update weights**: shift the model toward settings that got higher scores, then repeat.

Diagram source: [`docs/flow-field-rl-loop.excalidraw`](docs/flow-field-rl-loop.excalidraw) (open it at [excalidraw.com](https://excalidraw.com) to edit).
