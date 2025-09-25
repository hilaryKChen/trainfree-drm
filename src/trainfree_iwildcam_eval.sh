export CUDA_VISIBLE_DEVICES=0
## iWildCam ViT-B/16
python src/main_pred.py --train-dataset=IWildCamIDVal  --batch-size=512 --model=ViT-B/16 \
--eval-datasets=IWildCamIDVal,IWildCamID,IWildCamOOD --template=iwildcam_template  \
--data-location='/home/kchenbx/DRM/data/iwildcam_v2.0' --exp_name=iwildcam/drm_eval_vit_b16 \
--cd_path='prompts/iwildcam_cd.json' \
--beta=0.5 \
--output-list='/home/kchenbx/DRM/topk_results_all_1.json' \
--output-images='/home/kchenbx/DRM/src/gen_prototypes/prototypes_output_all_1' \
