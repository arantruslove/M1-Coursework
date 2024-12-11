"""Task 1: Constructing dataset for MNIST pairs."""

import numpy as np
from keras.datasets import mnist


# Utility functions
def load_mnist_all():
    """
    Loads all of the MNIST dataset rather than returning the training
    and test datasets separately.
    """
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_all = np.concatenate((x_train, x_test))
    y_all = np.concatenate((y_train, y_test))
    return x_all, y_all


def divide_and_distribute(number, divisor):
    """
    Divides a number into a list of length divisor ensuring that the sum of the list
    matches the divisor.
    """
    if divisor <= 0:
        return "Error: Divisor must be greater than 0"

    quotient, remainder = divmod(number, divisor)
    result_list = [quotient] * divisor

    # Distribute the remainder across the list, one by one until exhausted
    for i in range(remainder):
        result_list[i] += 1

    return result_list


def shuffle(images, labels):
    """
    Shuffles images and labels while ensuring that the images and labels match up.
    """
    shuffled_indices = np.random.permutation(len(images))
    images_shuffled = images[shuffled_indices]
    labels_shuffled = labels[shuffled_indices]
    return images_shuffled, labels_shuffled


def create_mnist_pairs(images, labels, return_individual_images=False):
    """
    Creates a dataset of MNIST image pairs and labels representing the sum of the images.
    Generates an equal number of images per class (0-18).
    Enforces unique image pairs but may have identical half-images between different image pairs.
    """
    N_MNIST_CLASSES = 10  # (0-9)
    N_SUM_CLASSES = 19  # (0-18)

    # Determine the number of images for each class
    n_images_per_class = divide_and_distribute(len(images), N_SUM_CLASSES)

    sum_images, sum_labels = [], []
    images_1, images_2 = [], []
    labels_1, labels_2 = [], []
    for target, n_images in enumerate(n_images_per_class):
        prev_indices = set()
        count = 0
        while count < n_images:
            # Obtaining the first label and image of the pair
            min_label = max(0, target - N_MNIST_CLASSES + 1)
            max_label = min(target, N_MNIST_CLASSES - 1)
            label_1 = np.random.randint(min_label, max_label + 1)
            indices = np.where(labels == label_1)[0]
            index_1 = np.random.choice(indices)
            image_1 = images[index_1]

            # Obtaining the second label and image of the pair
            label_2 = target - label_1
            indices = np.where(labels == label_2)[0]
            index_2 = np.random.choice(indices)
            image_2 = images[index_2]

            # Combining the selected images and labels
            sum_image = np.concatenate((image_1, image_2), axis=1)
            sum_label = label_1 + label_2

            # Ensure this combination of images has not already been added
            if (index_1, index_2) in prev_indices:
                continue

            # Appending to the sum list
            sum_images.append(sum_image)
            sum_labels.append(sum_label)

            # Appending to the individual lists
            images_1.append(image_1)
            images_2.append(image_2)
            labels_1.append(label_1)
            labels_2.append(label_2)

            # Track image indices
            prev_indices.add((index_1, index_2))
            count += 1

    # Shuffle images and labels and return
    images_1, images_2 = np.array(images_1), np.array(images_2)
    labels_1, labels_2 = np.array(labels_1), np.array(labels_2)
    sum_images, sum_labels = np.array(sum_images), np.array(sum_labels)

    shuffled_indices = np.random.permutation(len(sum_images))
    images_1 = images_1[shuffled_indices]
    images_2 = images_2[shuffled_indices]
    labels_1 = labels_1[shuffled_indices]
    labels_2 = labels_2[shuffled_indices]
    sum_images = sum_images[shuffled_indices]
    sum_labels = sum_labels[shuffled_indices]

    if return_individual_images:
        return sum_images, sum_labels, images_1, labels_1, images_2, labels_2
    return sum_images, sum_labels


def one_hot_encode(labels, num_classes):
    """One-hot encodes a list of array of integer labels."""

    # Create a zero matrix of shape (number of labels, num_classes)
    one_hot = np.zeros((labels.shape[0], num_classes))

    # Set the appropriate indices to 1
    one_hot[np.arange(labels.shape[0]), labels] = 1

    return one_hot


# Primary function
def load_mnist_pair_data(ratio, rand_seed, normalise=True, encode_labels=False):
    """
    Creates dataset of MNIST pairs with labels equal to the sum of the two numbers
    contained in each image.

    Returns training, validation, and test datasets.
    """
    np.random.seed(rand_seed)

    # Fetch the MNIST dataset
    images, labels = load_mnist_all()
    if normalise:
        images = images / 255.0

    # Shuffle the dataset
    images, labels = shuffle(images, labels)

    # Splitting images and labels
    ratio_sum = sum(ratio)
    n_train = round((ratio[0] / ratio_sum) * len(images))
    n_val = round((ratio[1] / ratio_sum) * len(images))

    x_train, y_train = images[:n_train], labels[:n_train]
    x_val, y_val = images[n_train : n_train + n_val], labels[n_train : n_train + n_val]
    x_test, y_test = images[n_train + n_val :], labels[n_train + n_val :]

    # Generating pairs of MNIST images with labels equalling the sum of the pairs
    x2_train, y2_train = create_mnist_pairs(x_train, y_train)
    x2_val, y2_val = create_mnist_pairs(x_val, y_val)
    x2_test, y2_test = create_mnist_pairs(x_test, y_test)

    if encode_labels:
        # One-hot encoding the labels
        NUM_CLASSES = 19
        y2_train = one_hot_encode(y2_train, NUM_CLASSES)
        y2_val = one_hot_encode(y2_val, NUM_CLASSES)
        y2_test = one_hot_encode(y2_test, NUM_CLASSES)

    return (x2_train, y2_train), (x2_val, y2_val), (x2_test, y2_test)
