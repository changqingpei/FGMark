# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Test with:
    python inference_av.py --input assets/videos/1.mp4 --output_dir outputs/
    python inference_av.py --detect --input outputs/1.mp4
"""

import argparse
import os

import torch
import torchaudio
import torchvision
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import videoseal
from videoseal.utils.display import save_video_audio_to_mp4

try:
    from audioseal import AudioSeal
    is_audioseal_installed = True
except ImportError:
    is_audioseal_installed = False
    print("The audioseal package is not installed. Please install it to run this script with audio watermarking.")

def main(args):

    # Check if the audioseal package is installed
    if not is_audioseal_installed and not args.video_only:
        raise ImportError("""Please install the audioseal package to run this script with audio watermarking.  
                        Use the --video_only flag to perform only video watermarking.  
                        Or install the package using 'pip install audioseal'.""")

    # Create the output directory and path
    os.makedirs(args.output_dir, exist_ok=True)
    args.output = os.path.join(args.output_dir, os.path.basename(args.input))

    # Load the VideoSeal model
    video_model = videoseal.load("videoseal")
    video_model.eval()
    video_model.to(device)

    # Read the video and convert to tensor format
    video, audio, info = torchvision.io.read_video(args.input, output_format="TCHW")

    assert "audio_fps" in info, "The input video must contain an audio track. Simply refer to the main videoseal inference code if not."

    fps = info["video_fps"]
    sample_rate = info["audio_fps"]

    # Normalize the video frames to the range [0, 1] and trim to 1 second
    audio = audio.float()
    video = video.float() / 255.0

    if not args.detect:

        # Perform watermark embedding on video
        with torch.no_grad():
            outputs = video_model.embed(video, is_video=True, lowres_attenuation=True)

        # Extract the results
        video_w = outputs["imgs_w"]  # Watermarked video frames
        video_msgs = outputs["msgs"]  # Watermark messages

        if not args.video_only:
            # Resample the audio to 16kHz for watermarking
            audio_16k = torchaudio.transforms.Resample(sample_rate, 16000)(audio)

            # If the audio has more than one channel, average all channels to 1 channel
            if audio_16k.shape[0] > 1:
                audio_16k_mono = torch.mean(audio_16k, dim=0, keepdim=True)
            else:
                audio_16k_mono = audio_16k

            # Add batch dimension to the audio tensor
            audio_16k_mono_batched = audio_16k_mono.unsqueeze(0)

            # Load the AudioSeal model
            audio_model = AudioSeal.load_generator("audioseal_wm_16bits")

            # Get the watermark for the audio
            with torch.no_grad():
                audio_msg = torch.randint(
                    0,
                    2,
                    (audio_16k_mono_batched.shape[0], audio_model.msg_processor.nbits),
                    device=audio_16k_mono_batched.device,
                )
                watermark = audio_model.get_watermark(
                    audio_16k_mono_batched, 16000, message=audio_msg
                )

            # Embed the watermark in the audio
            audio_16k_w = audio_16k_mono_batched + watermark

            # Remove batch dimension from the watermarked audio tensor
            audio_16k_w = audio_16k_w.squeeze(0)

            # If the original audio had more than one channel, duplicate the watermarked audio to all channels
            if audio_16k.shape[0] > 1:
                audio_16k_w = audio_16k_w.repeat(audio_16k.shape[0], 1)

            # Resample the watermarked audio back to the original sample rate
            audio_w = torchaudio.transforms.Resample(16000, sample_rate)(audio_16k_w)
        else:
            audio_w = audio
            audio_msg = None

        # Save the watermarked video and audio
        save_video_audio_to_mp4(
            video_tensor=video_w,
            audio_tensor=audio_w,
            fps=int(fps),
            audio_sample_rate=int(sample_rate),
            output_filename=args.output,
        )

        # save the watermark messages
        with open(args.output.replace(".mp4", ".txt"), "w") as f:
            msgs_str = "".join([str(msg.item()) for msg in video_msgs[0]])
            if audio_msg is not None:
                msgs_str += "_" + "".join([str(msg.item()) for msg in audio_msg[0]])
            f.write(msgs_str)


        print(f"encoded message: \n Audio: {audio_msg} \n Video {video_msgs[0]}")

    else:
        # Detect watermarks in the video
        with torch.no_grad():
            msg_extracted = video_model.extract_message(video)
        # ===================== 新增处理逻辑 =====================
        # 1. 将布尔张量转为 01 字符串（核心转换）
        # flatten() 展平张量，tolist() 转为列表，再逐位转换为 0/1
        extracted_str = "".join(["1" if bit else "0" for bit in msg_extracted.flatten().tolist()])
        print(f"Extracted message (01 format): {extracted_str}")

        # 2. 读取 txt 文件中的基准水印（假设 txt 文件和输入视频同名，后缀为 .txt）
        # 拼接 txt 文件路径（比如输入是 1.mp4，对应 1.txt）
        # txt_path = args.input.replace(".mp4", ".txt")  # 匹配你的 txt 命名规则
        txt_path = "outputs/1.txt"  # 匹配你的 txt 命名规则
        abs_path = os.path.abspath(txt_path)
        if os.path.exists(abs_path):
            print("ABS PATH:", os.path.abspath(abs_path))
            # 读取 txt 中的基准字符串（去除换行/空格）
            with open(abs_path, "r", encoding="utf-8-sig") as f:
                original_str = f.read().strip()
            print(f"Original message from txt: {original_str}")

            # 3. 计算正确率（处理长度不一致的情况）
            # 取两个字符串的最小长度，避免索引越界
            min_len = min(len(extracted_str), len(original_str))
            if min_len == 0:
                accuracy = 0.0
            else:
                # 逐位对比，统计匹配数
                match_count = sum([1 for i in range(min_len) if extracted_str[i] == original_str[i]])
                accuracy = match_count / min_len * 100  # 转为百分比

            # 输出正确率
            print(f"Message accuracy: {accuracy:.2f}% (matched {match_count}/{min_len} bits)")
        else:
            print(f"Warning: No txt file found at {abs_path}, skip accuracy check.")
        # ========================================================

        # 注释掉原有输出（替换为新的 01 格式输出）
        # print(f"Extracted message from video: {msg_extracted}")

        if not args.video_only:
            if len(audio.shape) == 2:
                audio = audio.unsqueeze(0)  # batchify

            # if stereo convert to mono
            if audio.shape[1] > 1:
                audio = torch.mean(audio, dim=1, keepdim=True)

            # Load the AudioSeal detector model
            detector = AudioSeal.load_detector("audioseal_detector_16bits")

            # Detect watermarks in the audio
            with torch.no_grad():
                result, message = detector.detect_watermark(
                    torchaudio.transforms.Resample(sample_rate, 16000)(audio), 16000
                )
            print(f"Detection result for audio: {result}")
            print(f"Extracted message from audio: {message}")


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Video and Audio Watermarking")
    parser.add_argument( "--input", type=str, required=True, help="Path to the input mp4 file")
    parser.add_argument("--output_dir",type=str,required=False, default="outputs", help="Output directory")
    parser.add_argument("--video_only", action="store_true", help="Watermark only the video, not the audio")
    parser.add_argument("--detect", action="store_true", help="Detect watermarks in the output video and audio")
    args = parser.parse_args()

    main(args)