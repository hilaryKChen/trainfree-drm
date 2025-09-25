export CUDA_VISIBLE_DEVICES=0
## iWildCam ViT-B/16
python src/main_gen.py  --train-dataset=ImageNet --eval-dataset=ImageNet --model=ViT-B/16 \
--data-location='/home/kchenbx/DRM/data/iwildcam_v2.0' --batch-size=512  \
--cd_path='prompts/imagenet_cd.json' --template=imagenet_template \
--k=10 --output-list='/home/kchenbx/DRM/prototype_list/imagenet/topk_results_10.json' \
--output-images='/home/kchenbx/DRM/src/gen_prototypes/imagenet/prototypes_output_10' \

