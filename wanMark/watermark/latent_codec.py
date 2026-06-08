import os

import numpy as np
import torch
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms


def generate_random_watermark(latent_height, latent_width, device="cpu"):
    """
    生成基础二值水印。

    注意：
    - latent_height / latent_width 对应 Wan2.2 latent 的完整空间尺寸
    - 当前嵌入逻辑会将基础水印 repeat 到 2x2 象限，因此基础水印尺寸为一半
    """
    if latent_height % 2 != 0 or latent_width % 2 != 0:
        raise ValueError(
            f"latent watermark size must be divisible by 2, got ({latent_height}, {latent_width})"
        )

    return torch.randint(
        0,
        2,
        (1, 1, 1, latent_height // 2, latent_width // 2),
        device=device,
        dtype=torch.uint8,
    )


def flatten_watermark_bits(watermark):
    return watermark.detach().to(torch.uint8).view(-1).cpu().tolist()


def save_watermark_bits(watermark, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    bits = flatten_watermark_bits(watermark)

    with open(output_path, "w") as f:
        if bits:
            f.write("\n".join(map(str, bits)))
            f.write("\n")


def load_watermark_bits(file_path):
    with open(file_path, "r") as f:
        tokens = f.read().split()
    return [int(token) for token in tokens]


def normalize_watermark_tensor(watermark, latent_height, latent_width, device="cpu"):
    expected_h = latent_height // 2
    expected_w = latent_width // 2
    expected_numel = expected_h * expected_w

    if torch.is_tensor(watermark):
        watermark_tensor = watermark.detach().to(torch.uint8)
    else:
        watermark_tensor = torch.as_tensor(watermark, dtype=torch.uint8)

    if watermark_tensor.dim() == 1:
        if watermark_tensor.numel() != expected_numel:
            raise ValueError(
                f"watermark bit count mismatch: expected {expected_numel}, got {watermark_tensor.numel()}"
            )
        watermark_tensor = watermark_tensor.view(1, 1, 1, expected_h, expected_w)
    elif watermark_tensor.dim() == 2:
        if tuple(watermark_tensor.shape) != (expected_h, expected_w):
            raise ValueError(
                f"watermark shape mismatch: expected {(expected_h, expected_w)}, got {tuple(watermark_tensor.shape)}"
            )
        watermark_tensor = watermark_tensor.view(1, 1, 1, expected_h, expected_w)
    elif watermark_tensor.dim() == 5:
        if tuple(watermark_tensor.shape) != (1, 1, 1, expected_h, expected_w):
            raise ValueError(
                "watermark shape mismatch: "
                f"expected {(1, 1, 1, expected_h, expected_w)}, got {tuple(watermark_tensor.shape)}"
            )
    else:
        raise ValueError(
            f"unsupported watermark tensor rank {watermark_tensor.dim()}, expected 1D / 2D / 5D"
        )

    return watermark_tensor.to(device=device, dtype=torch.uint8)


def load_watermark_tensor(file_path, latent_height, latent_width, device="cpu"):
    bits = load_watermark_bits(file_path)
    return normalize_watermark_tensor(bits, latent_height, latent_width, device=device)


def generate_grouped_random_watermark(latent_height, latent_width, group_count=16, device="cpu"):
    if latent_height % 2 != 0 or latent_width % 2 != 0:
        raise ValueError(
            f"latent watermark size must be divisible by 2, got ({latent_height}, {latent_width})"
        )

    if group_count <= 0:
        raise ValueError(f"group_count must be positive, got {group_count}")

    return torch.randint(
        0,
        2,
        (1, group_count, 1, latent_height // 2, latent_width // 2),
        device=device,
        dtype=torch.uint8,
    )


def normalize_grouped_watermark_tensor(watermark, latent_height, latent_width, group_count=16, device="cpu"):
    expected_h = latent_height // 2
    expected_w = latent_width // 2
    expected_numel = group_count * expected_h * expected_w

    if torch.is_tensor(watermark):
        watermark_tensor = watermark.detach().to(torch.uint8)
    else:
        watermark_tensor = torch.as_tensor(watermark, dtype=torch.uint8)

    if watermark_tensor.dim() == 1:
        if watermark_tensor.numel() != expected_numel:
            raise ValueError(
                f"grouped watermark bit count mismatch: expected {expected_numel}, got {watermark_tensor.numel()}"
            )
        watermark_tensor = watermark_tensor.view(1, group_count, 1, expected_h, expected_w)
    elif watermark_tensor.dim() == 3:
        if tuple(watermark_tensor.shape) != (group_count, expected_h, expected_w):
            raise ValueError(
                "grouped watermark shape mismatch: "
                f"expected {(group_count, expected_h, expected_w)}, got {tuple(watermark_tensor.shape)}"
            )
        watermark_tensor = watermark_tensor.view(1, group_count, 1, expected_h, expected_w)
    elif watermark_tensor.dim() == 5:
        if tuple(watermark_tensor.shape) != (1, group_count, 1, expected_h, expected_w):
            raise ValueError(
                "grouped watermark shape mismatch: "
                f"expected {(1, group_count, 1, expected_h, expected_w)}, got {tuple(watermark_tensor.shape)}"
            )
    else:
        raise ValueError(
            f"unsupported grouped watermark tensor rank {watermark_tensor.dim()}, expected 1D / 3D / 5D"
        )

    return watermark_tensor.to(device=device, dtype=torch.uint8)


def load_grouped_watermark_tensor(file_path, latent_height, latent_width, group_count=16, device="cpu"):
    bits = load_watermark_bits(file_path)
    return normalize_grouped_watermark_tensor(
        bits,
        latent_height=latent_height,
        latent_width=latent_width,
        group_count=group_count,
        device=device,
    )


def resolve_grouped_capacity_spec(mode):
    if mode == "group8x6":
        return {
            "group_count": 8,
            "unique_channels_per_group": 3,
        }
    if mode == "group12x4":
        return {
            "group_count": 12,
            "unique_channels_per_group": 2,
        }
    if mode == "group16x3":
        return {
            "group_count": 16,
            "unique_channels_per_group": 3,
        }
    return None


def probability_to_llr(probability, eps=1e-6):
    prob = np.clip(probability, eps, 1.0 - eps)
    return np.log(prob / (1.0 - prob))


def llr_to_probability(llr):
    return 1.0 / (1.0 + np.exp(-llr))


class WanVideoMask:
    def __init__(
            self,
            ch_factor=8,      # 通道压缩因子
            hw_factor=8,      # 宽高压缩因子->即根据噪声宽高/压缩因子得到水印分辨率
            frame_factor=0,
            height=88,      # 目标噪声宽高
            width=160,
            num_frames=41,
            local_copy=1,
            same_frames=True,
            device='cuda:0',
            key = None,
            aggregate_mode="bayes",
            aggregate_temperature=4.0,
            aggregate_clip=6.0,
            confidence_scale=4.0,
    ):
        """
        针对 Wan2.2 优化：
        - height/width/num_frames 现在对应 Wan2.2 的 Latent 维度
        - 默认通道数从 4 改为 16
        """
        self.f_ch = 16  # Wan2.2 核心改变：通道数为 16
        self.ch = ch_factor
        self.hw = hw_factor
        self.fr = frame_factor
        self.local_copy = local_copy
        self.same_frames = same_frames
        self.nonce = None
        self.key = key
        self.watermark = None
        self.m = None
        self.height = height
        self.width = width
        self.num_frames = num_frames
        self.device = device
        self.aggregate_mode = aggregate_mode
        self.aggregate_temperature = float(aggregate_temperature)
        self.aggregate_clip = float(aggregate_clip)
        self.confidence_scale = float(confidence_scale)

        # 计算长度时使用 16 通道
        if self.num_frames and not self.same_frames:
            self.latentlength = 1 * self.f_ch * self.num_frames * self.height * self.width
            self.marklength = self.latentlength // (self.ch * self.fr * self.hw * self.hw)
            self.threshold = (self.ch * self.fr * self.hw * self.hw // 2) if not (
                        self.fr == 1 and self.hw == 1 and self.ch == 1) else 1
        else:
            self.latentlength = 1 * self.f_ch * self.height * self.width
            self.marklength = self.latentlength // (self.ch * self.hw * self.hw)
            self.threshold = 1 if self.hw == 1 and self.ch == 1 else self.ch * self.hw * self.hw // 2

    def get_permutation(self,key, nonce, length):
        """【修正】使用全零流通过 ChaCha20 生成确定性的置乱序列"""
        algorithm = algorithms.ChaCha20(key, nonce)
        cipher = Cipher(algorithm, mode=None)
        encryptor = cipher.encryptor()

        # 关键：这里不能用 os.urandom，必须使用全零流来获取加密后的确定性随机字节
        deterministic_bytes = encryptor.update(b'\x00' * 64)

        indices = np.arange(length)
        # 使用生成的确定性字节驱动洗牌
        rng = np.random.Generator(np.random.PCG64(np.frombuffer(deterministic_bytes[:32], dtype=np.uint32)))
        rng.shuffle(indices)
        return indices

    def embed_recursive_watermark(self,input_bitmask, num_extra_frames, key, device):
        """【修正】直接生成并转移到目标设备"""
        B, C_in, T_in, H, W = input_bitmask.shape
        length = H * W
        total_frames = 1 + num_extra_frames

        # 提取第一帧基础位图 (CPU NumPy 处理)
        base_flat = input_bitmask[0, 0, 0].flatten().cpu().numpy()
        video_24 = np.zeros((total_frames, 24, H, W), dtype=np.float32)

        # 置乱逻辑保持不变...
        for t in range(total_frames):
            for c in range(24):
                nonce = t.to_bytes(8, 'big') + c.to_bytes(8, 'big')
                perm = self.get_permutation(key, nonce, length)
                if t == 0:
                    video_24[t, c] = base_flat[perm].reshape(H, W)
                else:
                    # 递归置乱：基于第一帧的对应通道再次置乱
                    f0_flat = video_24[0, c].flatten()
                    video_24[t, c] = f0_flat[perm].reshape(H, W)

        # 转换回 Tensor 并转移到正确设备
        t_video_24 = torch.from_numpy(video_24).to(device)
        t_video_48 = torch.cat([t_video_24, t_video_24], dim=1)
        # 调整为 (B, C, T, H, W)
        return t_video_48.permute(1, 0, 2, 3).unsqueeze(0)

    def _resolve_grouped_channel_layout(self, group_count, unique_channels_per_group):
        unique_channel_count = int(group_count) * int(unique_channels_per_group)
        if unique_channel_count <= 0:
            raise ValueError(
                "grouped watermark channel layout must be positive, "
                f"got group_count={group_count}, unique_channels_per_group={unique_channels_per_group}"
            )
        if 48 % unique_channel_count != 0:
            raise ValueError(
                "grouped watermark layout must divide 48 latent channels exactly, "
                f"got group_count={group_count}, unique_channels_per_group={unique_channels_per_group}"
            )
        duplicate_factor = 48 // unique_channel_count
        physical_channels_per_group = int(unique_channels_per_group) * int(duplicate_factor)
        return unique_channel_count, duplicate_factor, physical_channels_per_group

    def embed_recursive_grouped_watermark(
        self,
        input_bitmask,
        num_extra_frames,
        key,
        device,
        group_count,
        unique_channels_per_group,
    ):
        """分组高容量版本，保留每帧每通道独立 nonce，同时允许 24 通道后再复制到 48 通道。"""
        B, C_in, T_in, H, W = input_bitmask.shape
        length = H * W
        total_frames = 1 + num_extra_frames

        if C_in != group_count:
            raise ValueError(f"expected {group_count} grouped channels, got {C_in}")

        unique_channel_count, duplicate_factor, _ = self._resolve_grouped_channel_layout(
            group_count=group_count,
            unique_channels_per_group=unique_channels_per_group,
        )

        base_flat = input_bitmask[0, :, 0].cpu().numpy()
        video_unique = np.zeros((total_frames, unique_channel_count, H, W), dtype=np.float32)

        for t in range(total_frames):
            for effective_c in range(unique_channel_count):
                group_idx = effective_c // unique_channels_per_group
                nonce = t.to_bytes(8, "big") + effective_c.to_bytes(8, "big")
                perm = self.get_permutation(key, nonce, length)
                if t == 0:
                    video_unique[t, effective_c] = base_flat[group_idx].flatten()[perm].reshape(H, W)
                else:
                    f0_flat = video_unique[0, effective_c].flatten()
                    video_unique[t, effective_c] = f0_flat[perm].reshape(H, W)

        if duplicate_factor > 1:
            video_full = np.concatenate([video_unique] * duplicate_factor, axis=1)
        else:
            video_full = video_unique

        return torch.from_numpy(video_full).to(device).permute(1, 0, 2, 3).unsqueeze(0)

    def embed_recursive_watermark_12x(self, input_bitmask, num_extra_frames, key, device):
        return self.embed_recursive_grouped_watermark(
            input_bitmask=input_bitmask,
            num_extra_frames=num_extra_frames,
            key=key,
            device=device,
            group_count=12,
            unique_channels_per_group=2,
        )

    def embed_recursive_watermark_16x(self, input_bitmask, num_extra_frames, key, device):
        return self.embed_recursive_grouped_watermark(
            input_bitmask=input_bitmask,
            num_extra_frames=num_extra_frames,
            key=key,
            device=device,
            group_count=16,
            unique_channels_per_group=3,
        )

    def create_stochastic_modulated_noise(self, watermark_bits_5d):
        device = self.device
        # 1. 确保输入 bitmask 在正确的设备和类型上
        # watermark_bits_5d 已经是 (1, 48, 11, 44, 80)
        bits = watermark_bits_5d.to(device=device, dtype=torch.float32)

        # 2. 生成噪声
        pure_noise = torch.randn(bits.shape, device=device, dtype=torch.float32)

        # 3. 极性调制：0 -> -1, 1 -> +1
        # 确保 bits 只有 0 和 1
        z_watermarked = (2.0 * bits - 1.0) * torch.abs(pure_noise)

        # 4. 逐帧逐通道归一化，仅在空间维度 HxW 上做标准化
        # 对每个 (B, C, T) 切片分别归一化，避免全局统计量抹平不同帧/通道的局部幅度结构。
        mean = z_watermarked.mean(dim=(-2, -1), keepdim=True)
        std = z_watermarked.std(dim=(-2, -1), keepdim=True, unbiased=False)
        z_watermarked = (z_watermarked - mean) / (std + 1e-6)

        return z_watermarked.to(torch.bfloat16)

    def watermark_return_w_48(self, watermark=None):
        """
        根据给定基础水印生成用于 Wan2.2 的 48 通道水印噪声。

        watermark:
            基础水印，尺寸应对应完整 latent 空间的一半：
            - 1D: [H/2 * W/2]
            - 2D: [H/2, W/2]
            - 5D: [1, 1, 1, H/2, W/2]
            如果不传，则按当前 latent 尺寸随机生成。
        """
        if watermark is None:
            watermark = generate_random_watermark(self.height, self.width, device="cpu")

        base_watermark = normalize_watermark_tensor(
            watermark,
            latent_height=self.height,
            latent_width=self.width,
            device="cpu",
        )

        # repeat 后得到与 latent 空间匹配的完整二维水印
        self.watermark = base_watermark.repeat(1, 1, 1, 2, 2)

        # 生成置乱后的 bitmask，再调制成水印噪声
        watermark_bitmask = self.embed_recursive_watermark(
            self.watermark,
            self.num_frames - 1,
            self.key,
            self.device
        )

        # 4. 调制噪声
        watermark_noise = self.create_stochastic_modulated_noise(watermark_bitmask)
        return watermark_noise

    def watermark_return_w_48_grouped(self, watermark=None, group_count=8, unique_channels_per_group=3):
        """
        分组高容量水印版本。

        - `group_count` 控制独立 880bit 水印组数
        - `unique_channels_per_group` 控制每组在前 24/48 个有效通道中占用多少独立置乱通道
        - 若 `group_count * unique_channels_per_group < 48`，会将前面的独立通道整体复制到 48 通道
        """
        if watermark is None:
            watermark = generate_grouped_random_watermark(
                self.height,
                self.width,
                group_count=group_count,
                device="cpu",
            )
        
        base_watermark = normalize_grouped_watermark_tensor(
            watermark,
            latent_height=self.height,
            latent_width=self.width,
            group_count=group_count,
            device="cpu",
        )

        self.watermark = base_watermark.repeat(1, 1, 1, 2, 2)
        watermark_bitmask = self.embed_recursive_grouped_watermark(
            self.watermark,
            self.num_frames - 1,
            self.key,
            self.device,
            group_count=group_count,
            unique_channels_per_group=unique_channels_per_group,
        )
        watermark_noise = self.create_stochastic_modulated_noise(watermark_bitmask)
        return watermark_noise

    def watermark_return_w_48_8x(self, watermark=None):
        """
        8 组水印，每组 880bit。
        前 24 个独立通道按每组 3 个独立置乱通道生成，再整体复制一遍到 48 通道。
        """
        return self.watermark_return_w_48_grouped(
            watermark=watermark,
            group_count=8,
            unique_channels_per_group=3,
        )

    def watermark_return_w_48_12x(self, watermark=None):
        """
        12 组水印，每组 880bit。
        前 24 个独立通道按每组 2 个独立置乱通道生成，再整体复制一遍到 48 通道。
        """
        return self.watermark_return_w_48_grouped(
            watermark=watermark,
            group_count=12,
            unique_channels_per_group=2,
        )

    def watermark_return_w_48_16x(self, watermark=None):
        """
        16 组水印，每组 880bit，按 48 通道分成 16 组 * 3 份进行嵌入。
        每个物理通道仍然使用独立的 ChaCha20 置乱。
        """
        return self.watermark_return_w_48_grouped(
            watermark=watermark,
            group_count=16,
            unique_channels_per_group=3,
        )

    def get_inverse_permutation(self, key, nonce, length):
        """生成与加密时完全一致的置乱序列，并计算其逆映射"""
        algorithm = algorithms.ChaCha20(key, nonce)
        cipher = Cipher(algorithm, mode=None)
        encryptor = cipher.encryptor()

        # 同样使用全零流生成确定性字节
        deterministic_bytes = encryptor.update(b'\x00' * 64)

        indices = np.arange(length)
        # 必须使用相同的 PCG64 种子生成器
        seed_data = np.frombuffer(deterministic_bytes[:32], dtype=np.uint32)
        rng = np.random.Generator(np.random.PCG64(seed_data))
        rng.shuffle(indices)

        # 计算逆置乱索引：即 shuffle[perm] = original
        inv_perm = np.empty_like(indices)
        inv_perm[indices] = np.arange(length)
        return inv_perm

    def _aggregate_scores(self, scores: torch.Tensor):
        if scores.shape[0] == 0:
            empty_shape = scores.shape[1:]
            return (
                torch.empty(empty_shape, dtype=torch.float32, device=self.device),
                torch.empty(empty_shape, dtype=torch.float32, device=self.device),
            )

        if self.aggregate_mode == "bayes":
            llr_scores = torch.clamp(
                scores * self.aggregate_temperature,
                min=-self.aggregate_clip,
                max=self.aggregate_clip,
            )
            aggregate_score = llr_scores.sum(dim=0)
            confidence_base = aggregate_score.abs() / scores.shape[0]
        else:
            aggregate_score = scores.mean(dim=0)
            confidence_base = aggregate_score.abs()
        confidence = torch.tanh(confidence_base * self.confidence_scale).clamp(0.0, 1.0)
        return aggregate_score, confidence

    def _extract_framewise_group_scores(self, watermarked_latent):
        raw_scores = watermarked_latent.detach().float().squeeze(0).cpu().numpy()

        C, T, H, W = raw_scores.shape
        length = H * W
        h, w = H // 2, W // 2

        print("开始逆向置乱与聚合...")

        frame_group_scores = []
        for t in range(T):
            if t == 0:
                continue

            frame_accumulated_score = np.zeros((H, W), dtype=np.float32)
            for c in range(C):
                effective_c = c % 24

                nonce_t = t.to_bytes(8, "big") + effective_c.to_bytes(8, "big")
                inv_perm_t = self.get_inverse_permutation(self.key, nonce_t, length)

                flat_scores = raw_scores[c, t].flatten()
                scores_at_t0_state = flat_scores[inv_perm_t]

                nonce_0 = (0).to_bytes(8, "big") + effective_c.to_bytes(8, "big")
                inv_perm_0 = self.get_inverse_permutation(self.key, nonce_0, length)
                recovered_flat = scores_at_t0_state[inv_perm_0]

                frame_accumulated_score += recovered_flat.reshape(H, W)

            frame_mean_score = frame_accumulated_score / max(C, 1)
            frame_group_score = np.zeros((h, w), dtype=np.float32)
            for i in range(h):
                for j in range(w):
                    vals = [
                        float(frame_mean_score[i, j]),
                        float(frame_mean_score[i, j + w]),
                        float(frame_mean_score[i + h, j]),
                        float(frame_mean_score[i + h, j + w]),
                    ]
                    frame_group_score[i, j] = sum(vals) / 4.0

            frame_group_scores.append(torch.from_numpy(frame_group_score))

        if not frame_group_scores:
            empty_shape = (0, h, w)
            return torch.empty(empty_shape, dtype=torch.float32, device=self.device)

        return torch.stack(frame_group_scores, dim=0).to(self.device)

    def extract_watermark_with_confidence(self, watermarked_latent):
        """
        从潜在空间噪声中提取水印
        watermarked_latent: (1, 48, T, H, W) 的 Tensor
        """
        frame_scores = self._extract_framewise_group_scores(watermarked_latent)
        if frame_scores.shape[0] == 0:
            empty_shape = (watermarked_latent.shape[-2] // 2, watermarked_latent.shape[-1] // 2)
            return (
                torch.empty(empty_shape, dtype=torch.uint8, device=self.device),
                torch.empty(empty_shape, dtype=torch.float32, device=self.device),
            )

        aggregate_score, confidence = self._aggregate_scores(frame_scores)
        extracted = (aggregate_score >= 0.0).to(torch.uint8)
        return extracted, confidence

    def _extract_framewise_group_scores_grouped(
        self,
        watermarked_latent,
        group_count,
        unique_channels_per_group,
    ):
        raw_scores = watermarked_latent.detach().float().squeeze(0).cpu().numpy()

        C, T, H, W = raw_scores.shape
        if C != 48:
            raise ValueError(f"expected 48 latent channels, got {C}")

        length = H * W
        h, w = H // 2, W // 2
        unique_channel_count, _, physical_channels_per_group = self._resolve_grouped_channel_layout(
            group_count=group_count,
            unique_channels_per_group=unique_channels_per_group,
        )

        print(
            f"开始逆向置乱与聚合(group_count={group_count}, "
            f"unique_channels_per_group={unique_channels_per_group})..."
        )

        frame_group_scores = []
        for t in range(T):
            if t == 0:
                continue

            group_accumulated_score = np.zeros((group_count, H, W), dtype=np.float32)
            for c in range(C):
                effective_c = c % unique_channel_count
                effective_group = effective_c // unique_channels_per_group

                nonce_t = t.to_bytes(8, "big") + effective_c.to_bytes(8, "big")
                inv_perm_t = self.get_inverse_permutation(self.key, nonce_t, length)

                flat_scores = raw_scores[c, t].flatten()
                scores_at_t0_state = flat_scores[inv_perm_t]

                nonce_0 = (0).to_bytes(8, "big") + effective_c.to_bytes(8, "big")
                inv_perm_0 = self.get_inverse_permutation(self.key, nonce_0, length)
                recovered_flat = scores_at_t0_state[inv_perm_0]

                group_accumulated_score[effective_group] += recovered_flat.reshape(H, W)

            group_accumulated_score = group_accumulated_score / float(physical_channels_per_group)
            frame_group_score = 0.25 * (
                group_accumulated_score[:, :h, :w]
                + group_accumulated_score[:, :h, w:]
                + group_accumulated_score[:, h:, :w]
                + group_accumulated_score[:, h:, w:]
            )
            frame_group_scores.append(torch.from_numpy(frame_group_score))

        if not frame_group_scores:
            empty_shape = (0, group_count, h, w)
            return torch.empty(empty_shape, dtype=torch.float32, device=self.device)

        return torch.stack(frame_group_scores, dim=0).to(self.device)

    def _extract_framewise_group_scores_8x(self, watermarked_latent):
        return self._extract_framewise_group_scores_grouped(
            watermarked_latent=watermarked_latent,
            group_count=8,
            unique_channels_per_group=3,
        )

    def _extract_framewise_group_scores_12x(self, watermarked_latent):
        return self._extract_framewise_group_scores_grouped(
            watermarked_latent=watermarked_latent,
            group_count=12,
            unique_channels_per_group=2,
        )

    def _extract_framewise_group_scores_16x(self, watermarked_latent):
        return self._extract_framewise_group_scores_grouped(
            watermarked_latent=watermarked_latent,
            group_count=16,
            unique_channels_per_group=3,
        )

    def extract_watermark_with_confidence_grouped(
        self,
        watermarked_latent,
        group_count,
        unique_channels_per_group,
    ):
        frame_scores = self._extract_framewise_group_scores_grouped(
            watermarked_latent=watermarked_latent,
            group_count=group_count,
            unique_channels_per_group=unique_channels_per_group,
        )
        if frame_scores.shape[0] == 0:
            empty_shape = (group_count, watermarked_latent.shape[-2] // 2, watermarked_latent.shape[-1] // 2)
            return (
                torch.empty(empty_shape, dtype=torch.uint8, device=self.device),
                torch.empty(empty_shape, dtype=torch.float32, device=self.device),
            )

        aggregate_score, confidence = self._aggregate_scores(frame_scores)
        extracted = (aggregate_score >= 0.0).to(torch.uint8)
        return extracted, confidence

    def extract_watermark_framewise_with_confidence_grouped(
        self,
        watermarked_latent,
        group_count,
        unique_channels_per_group,
    ):
        frame_scores = self._extract_framewise_group_scores_grouped(
            watermarked_latent=watermarked_latent,
            group_count=group_count,
            unique_channels_per_group=unique_channels_per_group,
        )
        if frame_scores.shape[0] == 0:
            empty_shape = (0, group_count, watermarked_latent.shape[-2] // 2, watermarked_latent.shape[-1] // 2)
            return (
                torch.empty(empty_shape, dtype=torch.uint8, device=self.device),
                torch.empty(empty_shape, dtype=torch.float32, device=self.device),
            )

        frame_bits = (frame_scores >= 0.0).to(torch.uint8)
        frame_confidence = torch.tanh(frame_scores.abs() * self.confidence_scale).clamp(0.0, 1.0)
        return frame_bits, frame_confidence

    def extract_watermark_with_confidence_8x(self, watermarked_latent):
        return self.extract_watermark_with_confidence_grouped(
            watermarked_latent=watermarked_latent,
            group_count=8,
            unique_channels_per_group=3,
        )

    def extract_watermark_with_confidence_12x(self, watermarked_latent):
        return self.extract_watermark_with_confidence_grouped(
            watermarked_latent=watermarked_latent,
            group_count=12,
            unique_channels_per_group=2,
        )

    def extract_watermark_with_confidence_16x(self, watermarked_latent):
        return self.extract_watermark_with_confidence_grouped(
            watermarked_latent=watermarked_latent,
            group_count=16,
            unique_channels_per_group=3,
        )

    def extract_watermark_framewise_with_confidence_8x(self, watermarked_latent):
        return self.extract_watermark_framewise_with_confidence_grouped(
            watermarked_latent=watermarked_latent,
            group_count=8,
            unique_channels_per_group=3,
        )

    def extract_watermark_framewise_with_confidence_12x(self, watermarked_latent):
        return self.extract_watermark_framewise_with_confidence_grouped(
            watermarked_latent=watermarked_latent,
            group_count=12,
            unique_channels_per_group=2,
        )

    def extract_watermark_framewise_with_confidence_16x(self, watermarked_latent):
        return self.extract_watermark_framewise_with_confidence_grouped(
            watermarked_latent=watermarked_latent,
            group_count=16,
            unique_channels_per_group=3,
        )

    def extract_watermark_framewise_with_confidence(self, watermarked_latent):
        """
        返回逐 latent 帧的水印提取结果与置信度，便于和首帧辅助通道做逐帧加权融合。

        返回:
            bits: [T-1, H/2, W/2]
            confidence: [T-1, H/2, W/2]
        """
        frame_scores = self._extract_framewise_group_scores(watermarked_latent)
        if frame_scores.shape[0] == 0:
            empty_shape = (0, watermarked_latent.shape[-2] // 2, watermarked_latent.shape[-1] // 2)
            return (
                torch.empty(empty_shape, dtype=torch.uint8, device=self.device),
                torch.empty(empty_shape, dtype=torch.float32, device=self.device),
            )

        frame_bits = (frame_scores >= 0.0).to(torch.uint8)
        frame_confidence = torch.tanh(frame_scores.abs() * self.confidence_scale).clamp(0.0, 1.0)
        return frame_bits, frame_confidence

    def extract_watermark(self, watermarked_latent):
        extracted, _ = self.extract_watermark_with_confidence(watermarked_latent)
        return extracted
