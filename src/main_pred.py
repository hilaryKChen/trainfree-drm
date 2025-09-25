import os
import os.path
import sys
current_directory = os.getcwd()
sys.path.insert(0, current_directory)
from src.models.modeling import CLIPEncoder
from src.args import parse_arguments
from src.models.trainfree_eval import trainfree_eval
import logging



def main(args):
    # if args.checkpoint_path!=None:
    #     clip_encoder = clip_encoder.load(args.checkpoint_path)
    # print(sys.argv)
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    clip_encoder = CLIPEncoder(args, keep_lang=True)
    logger.info(args)
    trainfree_eval(args, clip_encoder, logger)


if __name__ == '__main__':
    args = parse_arguments()
    main(args)