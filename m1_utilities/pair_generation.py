import numpy as np


def create_mnist_pairs(images, labels, n_images_per_class, rand_seed):
    """
    Creates a dataset of MNIST image pairs and labels representing the sum of the images.
    Generates an equal number of images per class (0-18).
    Enforces unique image pairs but may have identical half-images between different image pairs.
    """
    np.random.seed(rand_seed)
    N_MNIST_CLASSES = 10  # (0-9)
    N_SUM_CLASSES = 19  # (0-18)

    sum_images, sum_labels = [], []
    for target in range(N_SUM_CLASSES):
        prev_indices = set()
        count = 0
        while count < n_images_per_class:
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

            sum_images.append(sum_image)
            sum_labels.append(sum_label)
            prev_indices.add((index_1, index_2))
            count += 1

    return np.array(sum_images), np.array(sum_labels)
