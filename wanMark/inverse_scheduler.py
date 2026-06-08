import torch
from typing import Optional, List, Union
from diffusers import FlowMatchEulerDiscreteScheduler



class Wan22InverseScheduler(FlowMatchEulerDiscreteScheduler):
    """
    专门为 Wan2.2 设计的反向调度器
    将时间步从 0 (图像/视频) 翻转至 1 (噪声)
    """
    _compatibles = ["FlowMatchEulerDiscreteScheduler"]

    def set_timesteps(
            self,
            num_inference_steps: Optional[int] = None,
            device: Union[str, torch.device] = None,
            sigmas: Optional[List[float]] = None,
            # Wan2.2 可能会用到 shift 参数来调整流轨迹
            shift: Optional[float] = None,
            **kwargs
    ):
        # 调用原始的 set_timesteps 生成 1.0 -> 0.0 的序列
        super().set_timesteps(
            num_inference_steps=num_inference_steps,
            device=device,
            sigmas=sigmas,
            shift=shift,
            **kwargs
        )

        # 核心翻转逻辑：从 0 (视频) 走到 1 (噪声)
        self.timesteps = torch.flip(self.timesteps, dims=[0]).contiguous()
        self.sigmas = torch.flip(self.sigmas, dims=[0]).contiguous()

        self._step_index = None
        self._begin_index = None