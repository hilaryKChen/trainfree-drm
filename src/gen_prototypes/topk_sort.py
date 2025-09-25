import numpy as np

def topk_sort(probs, labels, metadata, filepaths, args):

    unique_labels = np.unique(labels)
    topk_probs = []
    topk_labels = []
    topk_metadata = []
    topk_filepaths = []

    # metadata = np.array(metadata)
    filepaths = np.array(filepaths)
    print("number of correct predictions: ", filepaths.shape)

    for label in unique_labels: 
        label_indices = np.where(labels == label)[0] # indices of the label
        label_indices = label_indices.flatten().astype(int)
        label_probs = probs[label_indices]
        # label_metadata = metadata[label_indices, :]
        label_filepaths = filepaths[label_indices]

        label_probs = label_probs.flatten()

        # print(f"Label {label} probabilities: {label_probs}")
        topk_indices = np.argsort(label_probs)[-args.k:][::-1]
        topk_indices = topk_indices.flatten().astype(int)
        # print("Top-k indices: ", topk_indices)
        topk_probs.extend(label_probs[topk_indices])
        topk_labels.extend([label] * len(topk_indices))
        topk_filepaths.extend(label_filepaths[topk_indices])
        # topk_metadata.extend(label_metadata[topk_indices, :])

    # return np.array(topk_probs), np.array(topk_labels), np.array(topk_metadata)
    return np.array(topk_probs), np.array(topk_labels), np.array(topk_filepaths)

    """
    Sorts the top k predictions based on probabilities.
    
    Parameters:
    probs (numpy.ndarray): The probabilities of the predictions.
    labels (numpy.ndarray): The labels of the predictions.
    metadata (numpy.ndarray): The metadata of the predictions.
    k (int): The number of top predictions to sort.
    
    Returns:
    numpy.ndarray: The top k probabilities.
    numpy.ndarray: The top k labels.
    numpy.ndarray: The top k metadata.
    """
    k = args.k
    topk_indices = np.argsort(probs, axis=0)[-k:][::-1]
    topk_indices = topk_indices.flatten().astype(int)
    topk_probs = probs[topk_indices]
    topk_labels = labels[topk_indices]
    metadata = np.array(metadata)
    topk_metadata = metadata[topk_indices, :]
    
    return topk_probs, topk_labels, topk_metadata