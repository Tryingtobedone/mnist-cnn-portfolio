# Learning Guide: MNIST CNN

This guide connects the repository to the core concepts demonstrated by the original academic notebook.

## How MNIST classification works

Each MNIST example is a 28×28 grayscale image of a handwritten digit from 0 to 9. The model receives pixel intensities and returns ten probabilities. The predicted class is the index with the largest probability.

`src/mnist_cnn/data.py` adds the channel dimension and scales raw pixels from `[0, 255]` to `[0, 1]`. This is the same preprocessing used in the notebook.

## Fully Connected Network versus CNN

The fully connected model first flattens the image into 784 values. It can learn useful weights, but flattening removes the explicit two-dimensional neighborhood structure.

The baseline CNN keeps the image grid while applying small learned filters. It uses two convolution and pooling stages before the dense classifier. Local patterns such as edges can be detected before the final classification layers combine them.

## Convolution, pooling, and dense layers

- A convolution filter slides across the image and produces a feature map.
- Max pooling reduces spatial resolution while retaining strong activations.
- Flatten converts feature maps into a vector.
- Dense layers combine the learned features for classification.

## ReLU and Softmax

ReLU replaces negative activations with zero and gives the network a nonlinear transformation. The final softmax layer converts ten output scores into probabilities whose sum is one.

## Loss and optimization

The project uses sparse categorical cross-entropy because labels are integer class IDs rather than one-hot vectors. Adam updates the model parameters using gradients and adaptive learning rates. The notebook uses a learning rate of `1e-3`, batch size `64`, and five epochs.

## Overfitting and dropout

Overfitting occurs when a model performs well on training examples but generalizes less well to unseen data. Dropout randomly disables a fraction of dense activations during training. The notebook's challenge/dropout results are recorded separately in the README and are not baseline results.

## Evaluation metrics

- Accuracy: fraction of correctly classified examples.
- Precision: how often predictions for a class are correct.
- Recall: how many examples of a class are found.
- F1-score: harmonic mean of precision and recall.
- Confusion matrix: counts of true classes against predicted classes.

## Reading the source code

- `data.py`: validates and preprocesses raw images.
- `models.py`: defines the FC, baseline CNN, and separate challenge CNN.
- `config.py`: stores reproducible experiment defaults.
- `training.py`: compiles models and creates checkpoint callbacks.
- `evaluation.py`: validates probabilities and writes reports.
- `visualization.py`: creates training and optional validation plots.
- `inference.py`: loads a checkpoint and returns labels plus probabilities.
- `cli.py`: provides installed command-line entry points.

## Interview questions

### Why does a CNN usually suit images better than a flattened dense network?

A CNN preserves spatial locality and reuses the same filters across an image. This gives it an inductive bias for visual patterns and usually reduces the need to learn unrelated weights for every pixel position.

### Why is sparse categorical cross-entropy appropriate here?

The target is an integer from 0 to 9, so a sparse loss avoids converting each target into a ten-element one-hot vector.

### Why should the test set not be used for model selection?

Repeatedly choosing models based on test performance leaks information from the final evaluation set. A validation set should be used for development, leaving the test set for the final assessment.

### What does a confusion matrix reveal that accuracy does not?

It shows which digit pairs are confused. Equal accuracy can hide very different class-specific error patterns.

### Why are the notebook metrics labelled historical?

The refactor preserves the notebook's reported numbers, but no new package run is claimed until the training and evaluation commands are executed and the artifacts are reviewed.

## Exercises

1. Add a test that rejects a five-dimensional image array.
2. Build the FC model and print its parameter count.
3. Explain why the baseline CNN has fewer dense input features after pooling.
4. Run inference on two raw MNIST images after receiving approval to train or obtain a checkpoint.
5. Create a validation split and compare training and validation curves without calling the result the original academic result.
6. Inspect a confusion matrix and identify the two most common off-diagonal errors.
