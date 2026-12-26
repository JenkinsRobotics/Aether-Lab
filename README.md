# Aether Lab

**Learn how neural networks and AI work by seeing, touching and testing them.**

Aether Lab is an interactive interface for learning AI. You see an idea, change it live, then prove you understood it
with a measured challenge. It runs on your own computer, with no account and no server.

[Website](https://jenkinsrobotics.github.io/Aether-Lab/)

![A small network trained in the browser to separate two spirals](assets/screenshots/lab-train-network.jpg)

> **Early development.** There is no download yet. The code is here to read, but it cannot be built from a fresh clone
> because it uses shared Aether packages that are not published yet.

## The courses

| | Course | What you explore |
|---|---|---|
| 1 | Foundations & PLC logic | One neuron, reading handwriting, and factory logic compared with a neural network |
| 2 | Classic & modern AI | Image networks, memory networks, chatbots and attention, image generation, speech |
| 3 | Universal perceptron & PID | Timing, sequences, and controlling a drone, a cart-pole and an oven |
| 4 | Bio-perceptron & spiking networks | How living neurons fire, and what that adds |
| 5 | Memory & identity | Storing facts, handling exceptions, and spotting a stranger |
| 6 | Columns, stacks & scale | Joining small networks into large ones |
| 7 | Emergence & cognitive maps | Mazes, detours and choosing what to do |
| 8 | AI car, worm & games | A self-driving car, a neural worm and evolving players |
| 9 | Unified omni brain & robotics | Senses, reflexes and robot arm control |

Some lessons run real networks in your browser, such as the handwriting reader, the network trainer, the worm and the
image demos. Others, such as the chatbot, image generation and self-driving car, are simplified simulations built to
explain an idea, not trained AI models.

The full lesson list is in [courses/](courses/README.md).

## What else is inside

- **Build and train:** make a network, train it in the app and save it.
- **Open your own network:** drop in an ONNX, PyTorch or safetensors file to see its layers, weights and size. Files are
  read, never run.
- **Student workspace:** notes, progress and saved networks stay on your computer. See the
  [workspace guide](student-workspace/README.md).
- **Python experiments:** the research behind the lessons, with measured results, is in [labs/](labs/README.md).

## Not there yet

- Running a network you opened (today you can see its structure)
- Keras and TFLite files
- Published installers for Mac and Windows

## Contributing

Development happens on the `alpha-0.1` branch. Build steps are in [DEVELOPER_NOTES.md](DEVELOPER_NOTES.md). Report bugs
and ideas in [Issues](https://github.com/JenkinsRobotics/Aether-Lab/issues).

Aether Lab is one of the [Aether apps](https://jenkinsrobotics.github.io/AetherStudio/).

## License

[Apache-2.0](LICENSE). Third-party components keep their own licenses.
