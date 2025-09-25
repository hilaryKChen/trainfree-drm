import os
import torch
import json
from src.models.zeroshot import get_zeroshot_classifier
from src.gen_prototypes.predict import predict, predict_return_all
from src.gen_prototypes.topk_sort import topk_sort
from PIL import Image


def gen_prototypes(args, clip_encoder, logger):
    with open(args.cd_path) as json_file:
        cd_data = json.load(json_file)
    model = clip_encoder
    clip_encoder.process_images = True
    devices = list(range(torch.cuda.device_count()))
    logger.info('Using devices' + str(devices))
    model = torch.nn.DataParallel(model, device_ids=devices)
    model.eval()

    classification_head_llm_new, classification_head_basic_new = get_zeroshot_classifier(
        args, model.module.model)
    classification_head_llm_new = classification_head_llm_new.cuda()
    classification_head_basic_new = classification_head_basic_new.cuda()
    epoch_stats = {}
    stats = []

    # top1_probs, labels, metadata, filepaths = predict(model, args, classification_head_llm_new) # probabilities based on concept descriptions prompts
    # probs, labels, metadata, filepaths = predict_return_all(model, args, classification_head_llm_new)
    probs, labels, metadata, filepaths = predict_return_all(model, args, classification_head_basic_new)
    k = args.k # top k as prototypes

    # topk_probs, topk_labels, topk_filepaths = topk_sort(top1_probs, labels, metadata, filepaths, args) # top 5 predictions
    topk_probs, topk_labels, topk_filepaths = topk_sort(probs, labels, metadata, filepaths, args)

###
    # output_file = os.path.join(args.output_dir, 'topk_results_3.json')
    output_file = args.output_list
    topk_results = []
    for i in range(len(topk_probs)):
        result = {
            'probability': topk_probs[i].tolist(),
            'label': int(topk_labels[i]),
            # 'filename': str(topk_metadata[i])
            'filepath': str(topk_filepaths[i])
        }
        topk_results.append(result)
    
    with open(output_file, 'w') as f:
        json.dump(topk_results, f, indent=4)


    

    del classification_head_llm_new
    del classification_head_basic_new
    del topk_filepaths, topk_probs, topk_labels
    
    return 

    