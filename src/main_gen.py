import os
import os.path
import sys
current_directory = os.getcwd()
sys.path.insert(0, current_directory)
from src.gen_prototypes.gen_prototypes import gen_prototypes
from src.models.modeling import CLIPEncoder
from src.args import parse_arguments
import logging
from src.gen_prototypes.save_image import save_image


def main(args):
    # if args.checkpoint_path!=None:
    #     clip_encoder = clip_encoder.load(args.checkpoint_path)
    # print(sys.argv)
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    clip_encoder = CLIPEncoder(args, keep_lang=True)
    logger.info(args)
    gen_prototypes(args, clip_encoder, logger)
    save_image(args)


if __name__ == '__main__':
    args = parse_arguments()
    main(args)

