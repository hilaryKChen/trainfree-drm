import json
from PIL import Image
import matplotlib.pyplot as plt

def save_image(args):
    with open(args.output_list, 'r') as f:
        data = json.load(f)

    for index in range(len(data)):
        entry = data[index]
        image_path = entry['filepath']
        image = Image.open(image_path)

        label = entry['label']
        save_path = args.output_images + f'/prototype_{label}_{index}.jpg'
        image.save(save_path)
    

