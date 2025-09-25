export CUDA_VISIBLE_DEVICES=0
## iWildCam ViT-B/16
python src/main_gen.py  --train-dataset=IWildCamIDVal --eval-dataset=IWildCam --model=ViT-B/16 \
--data-location='/home/kchenbx/DRM/data/iwildcam_v2.0' --batch-size=512  \
--cd_path='prompts/iwildcam_cd.json' --template=iwildcam_template \
--k=1 --output-list='/home/kchenbx/DRM/topk_results_basic_1.json' --output-images='/home/kchenbx/DRM/src/gen_prototypes/prototypes_output_basic_1' \
--dataset-type='auto' 
