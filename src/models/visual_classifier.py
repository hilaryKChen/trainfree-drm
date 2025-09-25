import torch
from src.models.modeling import ClassificationHead
from PIL import Image
from torchvision import transforms
import os 
import re
import json

def get_visual_classifier(args, model):
    images = []
    labels = []

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    preprocess = model.module.val_preprocess

    clip_model = model.module.model


    for filename in os.listdir(args.output_images):
        if filename.endswith(".jpg"):
            image_path = os.path.join(args.output_images, filename)
            image = Image.open(image_path)
            # image = transform(image)
            image = preprocess(image)
            images.append(image)

            # Extract label from filename
            label = int(re.search(r'prototype_(\d+)_', filename).group(1))
            labels.append(label)

    labels = torch.tensor(labels)
    images = torch.stack(images)

    device = args.device
    images = images.to(device)
    labels = labels.to(device)

    clip_model.eval()
    clip_model.to(device)

    with torch.no_grad():

        image_encodings = clip_model.encode_image(images).to(device)

        # Average image encoding for each class
        class_encodings = {}
        for label in torch.unique(labels):
            class_images = image_encodings[labels == label].to(device)
            class_encodings[label.item()] = class_images.mean(dim=0)



        # Convert class_encodings to a tensor
        class_encodings = torch.stack([class_encodings[label] for label in sorted(class_encodings.keys())])

        # print("Class Encodings shape: ", class_encodings.shape)
        # normalize class_encodings
        class_encodings /= class_encodings.norm(dim=-1, keepdim=True)

        classification_head = ClassificationHead(normalize=True, weights=class_encodings)

    return classification_head
