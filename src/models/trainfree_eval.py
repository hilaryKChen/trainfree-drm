import os
import torch
from src.models.visual_classifier import get_visual_classifier
from src.models.zeroshot import get_zeroshot_classifier
from src.models.eval_helper import evaluate
from src.models.eval_helper_mod import evaluate_mod

def trainfree_eval(args, clip_encoder, logger):
    model = clip_encoder
    clip_encoder.process_images = True
    devices = list(range(torch.cuda.device_count()))
    logger.info('Using devices' + str(devices))
    model = torch.nn.DataParallel(model, device_ids=devices)
    model.eval()

    classification_head_llm, classification_head_basic = get_zeroshot_classifier(
        args, model.module.model)
    # visual_head = get_visual_classifier(args, model.module.model)
    visual_head = get_visual_classifier(args, model)
    classification_head_llm = classification_head_llm.cuda()
    classification_head_basic = classification_head_basic.cuda()
    visual_head = visual_head.cuda()
    epoch_stats = {}
    stats = []

    # eval_results = evaluate(model, args, visual_head, classification_head_basic, args.beta,
                            # epoch_stats, logger)
    eval_results = evaluate_mod(model, args, visual_head, classification_head_basic, args.beta,
                            epoch_stats, logger)
    
    del classification_head_llm
    del classification_head_basic
    del visual_head

