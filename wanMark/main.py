import argparse

from embed import embed, embed_batch, prepare_batch_watermarks
from extract import extract, extract_batch
from first_frame_seal_eval import eval_existing_first_frame_seal_with_crf, eval_first_frame_seal_batch


DEFAULT_EXPERIMENT_IMAGE_DIR = "/root/autodl-tmp/Wan2.2/VBench/vbench2_beta_i2v/data/origin"
DEFAULT_EXPERIMENT_ROOT_DIR = "/root/autodl-tmp/Wan2.2/VBench/vbench2_beta_i2v/data/experiment_data"
DEFAULT_VIDEO_DIR = f"{DEFAULT_EXPERIMENT_ROOT_DIR}/_legacy_videos"
DEFAULT_KEY_DIR = f"{DEFAULT_EXPERIMENT_ROOT_DIR}/_legacy_keys"
DEFAULT_WATERMARK_DIR = f"{DEFAULT_EXPERIMENT_ROOT_DIR}/_legacy_watermarks"
DEFAULT_VIDEOSEAL_REPO = "/root/autodl-tmp/Wan2.2/videoSeal"
DEFAULT_SINGLE_IMAGE_NAME = "1.png"
DEFAULT_SINGLE_VIDEO_NAME = "i2v_output.mp4"
DEFAULT_T2V_PROMPT_CATEGORY_DIR = "/root/autodl-tmp/Wan2.2/VBench/prompts/prompts_per_category"
DEFAULT_PROMPT = (
    "Realistic video of penguins swimming around pastel purple and light blue balloons in "
    "a crystal-clear glacial lake in Antarctica, with massive blue icebergs in the background. "
    "The camera slowly pans to the right, capturing penguins nudging the balloons playfully, "
    "gentle ripples on the water surface, bright natural sunlight reflecting off the ice."
)
DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)


def build_parser():
    parser = argparse.ArgumentParser(description="WanVideoMask entrypoint")
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "embed",
            "extract",
            "embed_batch",
            "extract_batch",
            "prepare_watermarks",
            "eval_first_frame_seal_batch",
            "eval_existing_first_frame_seal_with_crf",
            "prepare_vbench_i2v_eval",
        ],
        help="运行模式：单样本嵌入、单样本提取、批量嵌入、批量提取或仅预生成水印",
    )

    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument("--num_frames", default=41, type=int)
    parser.add_argument("--height", default=704, type=int)
    parser.add_argument("--width", default=1280, type=int)
    parser.add_argument("--num_inference_steps", default=50, type=int)
    parser.add_argument("--num_inversion_steps", default=None, type=int)
    parser.add_argument("--guidance_scale", default=3.5, type=float)
    parser.add_argument("--embed_guidance_scale", default=None, type=float)
    parser.add_argument("--extract_guidance_scale", default=None, type=float)
    parser.add_argument("--video_fps", default=16, type=int)

    parser.add_argument("--channel_copy", default=1, type=int)
    parser.add_argument("--frames_copy", default=8, type=int)
    parser.add_argument("--hw_copy", default=8, type=int)
    parser.add_argument("--output_dir", default="./results")
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--model_name", default="Wan")
    parser.add_argument("--model_id", default="/root/autodl-tmp/Wan2.2/Wan2.2-TI2V-5B-Diffusers")

    parser.add_argument("--image_path", default="../images_dataset")
    parser.add_argument("--video_path", default="./datasets")
    parser.add_argument("--prompt", default=None, type=str)
    parser.add_argument("--default_prompt", default=DEFAULT_PROMPT, type=str)
    parser.add_argument("--negative_prompt", default=DEFAULT_NEGATIVE_PROMPT, type=str)
    parser.add_argument("--secret_key_path", default="secret_key.txt", type=str)
    parser.add_argument("--watermark_gt_path", default="watermark_flat.txt", type=str)
    parser.add_argument("--single_image_name", default=DEFAULT_SINGLE_IMAGE_NAME, type=str)
    parser.add_argument("--single_video_name", default=DEFAULT_SINGLE_VIDEO_NAME, type=str)
    parser.add_argument("--generation_seed", default=None, type=int)
    parser.add_argument(
        "--latent_watermark_mode",
        default="watermarked",
        choices=["watermarked", "clean"],
        type=str,
    )
    parser.add_argument(
        "--watermark-capacity-mode",
        default="single_880",
        choices=["single_880", "group8x6", "group12x4", "group16x3"],
        type=str,
    )

    parser.add_argument("--sample_name", default=None, type=str)
    parser.add_argument("--batch_limit", default=50, type=int)
    parser.add_argument("--overwrite_outputs", action="store_true")
    parser.add_argument(
        "--sample_selection_mode",
        default="head",
        choices=["head", "uniform"],
        type=str,
    )
    parser.add_argument("--selection_pool_limit", default=None, type=int)

    parser.add_argument("--batch_image_dir", default=DEFAULT_EXPERIMENT_IMAGE_DIR, type=str)
    parser.add_argument("--prompt_dir", default=None, type=str)
    parser.add_argument("--task_type", default="i2v", choices=["i2v", "t2v"], type=str)
    parser.add_argument("--t2v_prompt_category_dir", default=DEFAULT_T2V_PROMPT_CATEGORY_DIR, type=str)
    parser.add_argument("--t2v_prompts_per_category", default=10, type=int)
    parser.add_argument("--experiment_root_dir", default=DEFAULT_EXPERIMENT_ROOT_DIR, type=str)
    parser.add_argument("--video_output_dir", default=DEFAULT_VIDEO_DIR, type=str)
    parser.add_argument("--key_output_dir", default=DEFAULT_KEY_DIR, type=str)
    parser.add_argument("--watermark_output_dir", default=DEFAULT_WATERMARK_DIR, type=str)

    parser.add_argument("--frame_deletion_ratio", default=0.0, type=float)
    parser.add_argument("--frame_deletion_seed", default=None, type=int)
    parser.add_argument("--compression_crf", default=None, type=int)
    parser.add_argument("--use_chunkyseal", action="store_true")
    parser.add_argument("--use_first_frame_reference", action="store_true")
    parser.add_argument("--videoseal_repo", default=DEFAULT_VIDEOSEAL_REPO, type=str)
    parser.add_argument("--chunkyseal_model_name", default="chunkyseal", type=str)
    parser.add_argument("--chunkyseal_scaling_w", default=None, type=float)
    parser.add_argument("--chunkyseal_fusion_bias", default=1.0, type=float)
    parser.add_argument("--chunkyseal_require_crc", action="store_true")
    parser.add_argument("--first_frame_model_name", default="videoseal_1.0", type=str)
    parser.add_argument("--first_frame_bits", default=256, type=int)
    parser.add_argument("--first_frame_scaling_w", default=None, type=float)
    parser.add_argument("--first_frame_group_size", default=4, type=int)
    parser.add_argument("--first_frame_enable_threshold", default=0.9, type=float)
    parser.add_argument("--first_frame_weight_temperature", default=12.0, type=float)
    parser.add_argument("--first_frame_low_conf_threshold", default=0.6, type=float)
    parser.add_argument("--first_frame_reference_conf_threshold", default=0.6, type=float)
    parser.add_argument("--first_frame_parity_margin", default=0.005, type=float)
    parser.add_argument("--first_frame_locator_threshold", default=0.83, type=float)
    parser.add_argument("--first_frame_locator_margin", default=0.05, type=float)
    parser.add_argument("--first_frame_locator_score_threshold", default=0.66, type=float)
    parser.add_argument("--first_frame_row_weight", default=12, type=int)
    parser.add_argument("--first_frame_bp_iterations", default=6, type=int)
    parser.add_argument("--first_frame_check_weight", default=0.75, type=float)
    parser.add_argument("--first_frame_llr_scale", default=6.0, type=float)
    parser.add_argument("--first_frame_syndrome_margin", default=0.02, type=float)
    parser.add_argument("--latent_aggregate_mode", default="bayes", choices=["avg", "bayes"], type=str)

    parser.add_argument("--vbench_repo", default="/root/autodl-tmp/Wan2.2/VBench", type=str)
    parser.add_argument("--vbench_output_dir", default=None, type=str)
    parser.add_argument(
        "--vbench_eval_name",
        default="wanmark_i2v_eval",
        type=str,
    )
    parser.add_argument(
        "--vbench_ratio",
        default="16-9",
        type=str,
    )
    parser.add_argument(
        "--vbench_dimensions",
        nargs="*",
        default=[
            "subject_consistency",
            "background_consistency",
            "motion_smoothness",
            "dynamic_degree",
            "aesthetic_quality",
            "imaging_quality",
            "i2v_subject",
            "i2v_background",
        ],
    )
    return parser

def run_embed(args):
    result = embed(args)

    if isinstance(result, dict) and "video_path" in result:
        print(f"Video saved to {result['video_path']}")
    if isinstance(result, dict) and "key_path" in result:
        print(f"Key saved to {result['key_path']}")
    if isinstance(result, dict) and "watermark_path" in result:
        print(f"Watermark saved to {result['watermark_path']}")


def run_extract(args):
    extract(args, sample_name=args.sample_name, prompt=args.prompt)


def run_embed_batch(args):
    results = embed_batch(args, limit=args.batch_limit, overwrite=args.overwrite_outputs)
    generated = [item for item in results if item["status"] == "generated"]
    skipped = [item for item in results if item["status"] == "skipped"]
    print(f"Batch embed finished: generated={len(generated)}, skipped={len(skipped)}")


def run_extract_batch(args):
    results = extract_batch(args, limit=args.batch_limit)
    if not results:
        print("No videos found for batch extraction.")
        return

    def mean_or_nan(key):
        values = [item[key] for item in results if item.get(key) is not None]
        return (sum(values) / len(values)) if values else float("nan")

    print(
        "Batch extract finished: "
        f"samples={len(results)}, "
        f"avg_mode_accuracy={mean_or_nan('avg_accuracy'):.6f}, "
        f"bayes_accuracy={mean_or_nan('bayes_accuracy'):.6f}, "
        f"videoseal_weighted_accuracy={mean_or_nan('videoseal_weighted_accuracy'):.6f}, "
        f"final_accuracy={mean_or_nan('accuracy'):.6f}"
    )


def run_prepare_watermarks(args):
    samples = prepare_batch_watermarks(args, limit=args.batch_limit, overwrite=args.overwrite_outputs)
    print(f"Prepared watermark files for {len(samples)} samples")


def run_eval_first_frame_seal_batch(args):
    summary = eval_first_frame_seal_batch(args, limit=args.batch_limit)
    print(
        "First-frame seal batch finished: "
        f"samples={summary['num_samples']}, "
        f"avg_raw_generated_bit_accuracy={summary['average_raw_generated_bit_accuracy']:.6f}, "
        f"avg_video_bit_accuracy={summary['average_video_bit_accuracy']:.6f}"
    )


def run_eval_existing_first_frame_seal_with_crf(args):
    summary = eval_existing_first_frame_seal_with_crf(args)
    print(
        "First-frame seal CRF batch finished: "
        f"samples={summary['num_samples']}, "
        f"avg_attacked_video_bit_accuracy={summary['average_attacked_video_bit_accuracy']:.6f}"
    )


def run_prepare_vbench_i2v_eval(args):
    from vbench_export import prepare_vbench_i2v_eval

    summary = prepare_vbench_i2v_eval(args, limit=args.batch_limit)
    print(
        "Prepared VBench-I2V eval bundle: "
        f"samples={summary['num_samples']}, "
        f"videos_dir={summary['videos_dir']}, "
        f"images_dir={summary['images_dir']}, "
        f"manifest_path={summary['manifest_path']}"
    )


def main(args):
    if args.num_inversion_steps is None:
        args.num_inversion_steps = args.num_inference_steps

    if args.mode == "embed":
        run_embed(args)
        return
    if args.mode == "extract":
        run_extract(args)
        return
    if args.mode == "embed_batch":
        run_embed_batch(args)
        return
    if args.mode == "extract_batch":
        run_extract_batch(args)
        return
    if args.mode == "prepare_watermarks":
        run_prepare_watermarks(args)
        return
    if args.mode == "eval_first_frame_seal_batch":
        run_eval_first_frame_seal_batch(args)
        return
    if args.mode == "eval_existing_first_frame_seal_with_crf":
        run_eval_existing_first_frame_seal_with_crf(args)
        return
    if args.mode == "prepare_vbench_i2v_eval":
        run_prepare_vbench_i2v_eval(args)
        return

    raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    main(args)
