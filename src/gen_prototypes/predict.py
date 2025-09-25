import torch
from src.datasets.common import get_dataloader, maybe_dictionarize
import src.datasets as datasets
import torch.nn.functional as F
from src.models import utils
import numpy as np
import pandas as pd

def predict(image_classifier, args, classification_head):
    """
    Perform prediction using the given image classifier and dataset.
    Args:
        image_classifier (torch.nn.Module): The image classification model.
        dataset (torch.utils.data.Dataset): The dataset to predict on.
        args (argparse.Namespace): Arguments containing configuration such as device.
        classification_head (torch.nn.Module): The classification head to use for prediction.
    Returns:
        tuple: A tuple containing:
            - top1_probs (numpy.ndarray): Probabilities of the correct predictions.
            - all_labels (numpy.ndarray): Labels of the correct predictions.
            - all_metadata (list): Metadata of the correct predictions.
    """

    model = image_classifier
    input_key = 'images'
    image_enc = None

    model.eval()
    classification_head.eval()

    dataset_class = getattr(datasets, args.eval_dataset) #
    dataset = dataset_class(image_classifier.module.val_preprocess,
                            location=args.data_location,
                            batch_size=args.batch_size)

    if args.eval_dataset == 'ImageNet':
        is_train = True
    else:
        is_train = False

    dataloader = get_dataloader(dataset,
                                is_train=is_train,
                                args=args,
                                image_encoder=image_enc,
                                kwargs={'shuffle': False})
    
    batched_data = enumerate(dataloader)   
    device = args.device


    all_labels, all_metadata, top1_probs = [], [], []
    all_filepaths = []

    with torch.no_grad():
        for i, data in batched_data:
            data = maybe_dictionarize(data)
            x = data[input_key].to(device)
            y = data['labels'].to(device)
            if 'image_paths' in data:
                image_paths = data['image_paths']
                # print("data has image_paths attr")

            if hasattr(dataset, 'project_labels'):
                y = dataset.project_labels(y, device)

            logits = utils.get_logits(x, model, classification_head)
            projection_fn = getattr(dataset, 'project_logits', None)
            if projection_fn is not None:
                logits = projection_fn(logits, device)

            probabilities = F.softmax(logits, dim=1)
            # all_preds.append(probabilities.cpu().clone().detach().numpy())

            pred = probabilities.argmax(dim=1, keepdim=True).to(device)
            correctness = np.array((pred.eq(y.view_as(pred))).cpu())
            correct_probs = probabilities.topk(1)[0].cpu().clone().numpy()[correctness.squeeze()] # probabilities of correct predictions
            top1_probs.append(correct_probs) # probabilities of correct predictions
            all_labels.append(y.cpu().clone().detach().numpy()[correctness.squeeze()]) # labels of correct predictions

            metadata = data['metadata'] if 'metadata' in data else image_paths
            if isinstance(metadata, torch.Tensor):
                metadata = metadata.cpu().clone().detach().numpy()
                # print("metadata is torch tensor.")
            elif isinstance(metadata, pd.DataFrame):
                metadata = metadata.values
                # print("metadata is pandas dataframe.")
            all_metadata.extend(metadata[correctness.squeeze(), :]) # metadata of correct predictions


            all_filepaths.extend(np.array(image_paths)[correctness.squeeze()])




        top1_probs = np.concatenate(top1_probs)
        all_labels = np.concatenate(all_labels)
        # all_filepaths = np.concatenate(all_filepaths)


    del logits, probabilities, pred, correctness, correct_probs, metadata

    return top1_probs, all_labels, all_metadata, all_filepaths


def predict_return_all(image_classifier, args, classification_head):
    model = image_classifier
    input_key = 'images'
    image_enc = None

    model.eval()
    classification_head.eval()

    dataset_class = getattr(datasets, args.eval_dataset)
    dataset = dataset_class(image_classifier.module.val_preprocess,
                            location=args.data_location,
                            batch_size=args.batch_size)

    dataloader = get_dataloader(dataset,
                                is_train=False,
                                args=args,
                                image_encoder=image_enc)
    
    batched_data = enumerate(dataloader)   
    device = args.device

    all_probs, all_labels, all_metadata = [], [], []
    all_filepaths = []

    with torch.no_grad():
        for i, data in batched_data:
            data = maybe_dictionarize(data)
            x = data[input_key].to(device)
            y = data['labels'].to(device)
            if 'image_paths' in data:
                image_paths = data['image_paths']

            if hasattr(dataset, 'project_labels'):
                y = dataset.project_labels(y, device)

            logits = utils.get_logits(x, model, classification_head)
            projection_fn = getattr(dataset, 'project_logits', None)
            if projection_fn is not None:
                logits = projection_fn(logits, device)

            probabilities = F.softmax(logits, dim=1)
            true_class_probs = probabilities.gather(1, y.view(-1, 1)).cpu().clone().numpy().squeeze()

            all_probs.append(true_class_probs)
            all_labels.append(y.cpu().clone().detach().numpy())

            metadata = data['metadata'] if 'metadata' in data else image_paths
            if isinstance(metadata, torch.Tensor):
                metadata = metadata.cpu().clone().detach().numpy()
            elif isinstance(metadata, pd.DataFrame):
                metadata = metadata.values
            all_metadata.extend(metadata)

            all_filepaths.extend(image_paths)

        all_probs = np.concatenate(all_probs)
        all_labels = np.concatenate(all_labels)

    del logits, probabilities, true_class_probs, metadata

    return all_probs, all_labels, all_metadata, all_filepaths