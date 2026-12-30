"""Live-frame adapter for the downloaded official EdgeTAM repository.

Model construction, prompting, memory attention, and mask prediction all use
EdgeTAM_Official/sam2. Only frame delivery and bounded history are adapted for
an indefinitely running camera instead of a finite video file.
"""
import contextlib
import sys
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from geometry import TargetMaskSelector


class EdgeTAM:
    def __init__(self, repo_dir, checkpoint, model_config='configs/edgetam.yaml',
                 precision='bf16', keep_frames=2, keep_history=32,
                 state_device='cuda', video_storage_device='cuda', *,
                 preprocess_device='cuda', cpu_threads=1, compile_model=True):
        import torch

        self.repo_dir = Path(repo_dir).resolve()
        self.checkpoint = Path(checkpoint).resolve()
        if not (self.repo_dir / 'sam2/build_sam.py').is_file():
            raise FileNotFoundError(f'Official EdgeTAM repository not found: {self.repo_dir}')
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f'Local EdgeTAM checkpoint not found: {self.checkpoint}')
        sys.path.insert(0, str(self.repo_dir))
        import sam2
        if Path(sam2.__file__).resolve().parent != self.repo_dir / 'sam2':
            raise RuntimeError(f'Wrong sam2 package imported: {sam2.__file__}')
        from sam2.build_sam import build_sam2_video_predictor
        from sam2.utils.transforms import SAM2Transforms

        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. Use the CUDA-enabled edge_env environment.')
        if precision not in ('bf16', 'fp16', 'fp32'):
            raise ValueError('PRECISION must be bf16, fp16, or fp32')
        if precision == 'bf16' and not torch.cuda.is_bf16_supported():
            raise ValueError('This GPU does not support BF16; set PRECISION = "fp16" or "fp32".')
        if keep_frames < 1 or keep_history < 16 or cpu_threads < 1:
            raise ValueError('KEEP_FRAMES >= 1, KEEP_HISTORY >= 16, and CPU_THREADS >= 1 are required')
        self.torch = torch
        self.device = torch.device('cuda:0')
        self.dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[precision]
        self.keep_frames, self.keep_history = keep_frames, keep_history
        self.state_device = torch.device(state_device)
        self.video_storage_device = torch.device(video_storage_device)
        self.preprocess_device = torch.device(preprocess_device)
        torch.set_num_threads(cpu_threads)
        cv2.setNumThreads(1)
        torch.backends.cudnn.benchmark = True

        print(f'[MODEL] Official local repository: {self.repo_dir}', flush=True)
        print(f'[MODEL] Local checkpoint: {self.checkpoint}', flush=True)
        print(f'[MODEL] Precision={precision}; GPU={torch.cuda.get_device_name(0)}', flush=True)
        # Disable the redundant ImageNet backbone download. The strict local
        # checkpoint load supplies all learned weights, including the backbone.
        self.model = build_sam2_video_predictor(
            model_config, str(self.checkpoint), device=str(self.device),
            apply_postprocessing=False,
            hydra_overrides_extra=[
                '++model.image_encoder.trunk.pretrained=false',
                '++model.compile_image_encoder=false',
                '++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true',
                '++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05',
                '++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98',
                '++model.binarize_mask_from_pts_for_mem_enc=true',
                '++model.fill_hole_area=0',
            ],
        )
        # Match the official inference recipe: FP32 weights, autocast inference.
        self.input_size = {'height': self.model.image_size, 'width': self.model.image_size}
        self.transforms = SAM2Transforms(self.model.image_size, mask_threshold=0.0)
        print(f'[INPUT] Official transforms: {self.model.image_size}x{self.model.image_size}; '
              f'preprocessing={self.preprocess_device}', flush=True)
        self.compiled_components = []
        if compile_model:
            # Shared attention forward methods have several parameter shapes.
            # Allow their fixed variants instead of hitting the default limit
            # of eight and silently falling back during prompt/track warmup.
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
            # Keep native memory attention eager: PyTorch 2.5's dynamic-shape
            # compiler fails on its rotary-position sqrt/complex operations.
            for name in ('image_encoder', 'memory_encoder', 'spatial_perceiver',
                         'sam_mask_decoder'):
                module = getattr(self.model, name)
                module.forward = torch.compile(module.forward, mode='default', dynamic=False)
                self.compiled_components.append(name)
            print('[COMPILE] Enabled for ' + ', '.join(self.compiled_components), flush=True)
        self.state = None
        self.frame_idx = 0
        self.preprocess_ms = 0.0
        self._target_mask = TargetMaskSelector()
        torch.cuda.reset_peak_memory_stats(self.device)

    def _autocast(self):
        if self.dtype == self.torch.float32:
            return contextlib.nullcontext()
        return self.torch.autocast('cuda', dtype=self.dtype)

    def reset(self):
        self.state = None
        self.frame_idx = 0
        self._target_mask.reset()
        self.torch.cuda.empty_cache()

    def _prepare(self, frame_bgr):
        self._prepare_started = time.perf_counter()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # Equivalent to the official ToTensor + Resize + Normalize pipeline,
        # with the resize and normalization executed on the chosen device.
        tensor = self.torch.from_numpy(rgb).permute(2, 0, 1).to(self.preprocess_device)
        tensor = tensor.float().div_(255.0)
        # Resize can preserve HWC strides when the source is already 1024 square.
        # Use one layout so dummy warmup and real camera frames share graphs.
        return self.transforms.transforms(tensor).contiguous().to(self.video_storage_device)

    def _new_state(self, image, original_shape):
        """The official predictor state, backed by a bounded frame dictionary."""
        height, width = original_shape[:2]
        return {
            'images': {0: image}, 'num_frames': 1,
            'offload_video_to_cpu': self.video_storage_device.type == 'cpu',
            'offload_state_to_cpu': self.state_device.type == 'cpu',
            'video_height': height, 'video_width': width,
            'device': self.device, 'storage_device': self.state_device,
            'point_inputs_per_obj': {}, 'mask_inputs_per_obj': {},
            'cached_features': {}, 'constants': {},
            'obj_id_to_idx': OrderedDict(), 'obj_idx_to_id': OrderedDict(), 'obj_ids': [],
            'output_dict': {'cond_frame_outputs': {}, 'non_cond_frame_outputs': {}},
            'output_dict_per_obj': {}, 'temp_output_dict_per_obj': {},
            'consolidated_frame_inds': {'cond_frame_outputs': set(), 'non_cond_frame_outputs': set()},
            'tracking_has_started': False, 'frames_already_tracked': {},
        }

    def start(self, frame_bgr, xyxy=None, *, point=None):
        """Start a fresh target from an original-image box or positive click."""
        if (xyxy is None) == (point is None):
            raise ValueError('Provide exactly one box or point to select a target.')
        if point is not None:
            point = np.asarray(point, dtype=np.float32)
            height, width = frame_bgr.shape[:2]
            if (point.shape != (2,) or not np.isfinite(point).all()
                    or not (0 <= point[0] < width and 0 <= point[1] < height)):
                raise ValueError('Selection point must be inside the original image.')
            prompt = dict(points=point[None, :], labels=[1])
        else:
            prompt = dict(box=xyxy)
        self.reset()
        self._target_mask.reset(point=point, box=xyxy)
        with self.torch.inference_mode(), self._autocast():
            image = self._prepare(frame_bgr)
            self.state = self._new_state(image, frame_bgr.shape)
            started = self._inference_start()
            _, _, video_masks = self.model.add_new_points_or_box(
                self.state, frame_idx=0, obj_id=1, **prompt,
            )
            # Encode and retain the prompted frame as the conditioning memory.
            self.model.propagate_in_video_preflight(self.state)
            self.state['frames_already_tracked'][0] = {'reverse': False}
            return self._finish(video_masks, started)

    def update(self, frame_bgr):
        if self.state is None:
            raise RuntimeError('Click an object or press S to select a target first.')
        if tuple(frame_bgr.shape[:2]) != (self.state['video_height'], self.state['video_width']):
            raise ValueError('Video resolution changed; reset and select the target again.')
        with self.torch.inference_mode(), self._autocast():
            image = self._prepare(frame_bgr)
            self.state['images'][self.frame_idx] = image
            self.state['num_frames'] = self.frame_idx + 1
            started = self._inference_start()
            # This is the forward-frame branch of the official
            # propagate_in_video, without a finite-file loop or per-frame tqdm.
            output, masks = self.model._run_single_frame_inference(
                inference_state=self.state, output_dict=self.state['output_dict'],
                frame_idx=self.frame_idx, batch_size=1, is_init_cond_frame=False,
                point_inputs=None, mask_inputs=None, reverse=False, run_mem_encoder=True,
            )
            key = 'non_cond_frame_outputs'
            self.state['output_dict'][key][self.frame_idx] = output
            self.model._add_output_per_object(self.state, self.frame_idx, output, key)
            self.state['frames_already_tracked'][self.frame_idx] = {'reverse': False}
            _, video_masks = self.model._get_orig_video_res_output(self.state, masks)
            return self._finish(video_masks, started)

    def _inference_start(self):
        self.torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        self.preprocess_ms = (now - self._prepare_started)*1000
        return now

    def _finish(self, video_masks, started):
        mask = (video_masks[0, 0] > 0).cpu().numpy()
        # The largest mask component is not always the selected target.
        # Keep the rectangle *and displayed mask* attached to the prompted
        # component; reject unexpected jumps instead of steering toward them.
        # This postprocessing does not alter EdgeTAM's prediction/memory.
        box, mask = self._target_mask.select(mask)
        self._prune_session_history(self.frame_idx)
        self.frame_idx += 1
        ms = (time.perf_counter() - started)*1000
        used = self.torch.cuda.memory_allocated(self.device)/2**30
        peak = self.torch.cuda.max_memory_allocated(self.device)/2**30
        return box, mask, ms, used, peak

    def _prune_session_history(self, current_idx):
        state = self.state
        for idx in list(state['images']):
            if idx < current_idx - self.keep_frames + 1:
                del state['images'][idx]
        minimum = current_idx - self.keep_history + 1
        for store in [state['output_dict'], *state['output_dict_per_obj'].values()]:
            recent = store['non_cond_frame_outputs']
            for idx in list(recent):
                if idx < minimum:
                    del recent[idx]
        for idx in list(state['frames_already_tracked']):
            if idx != 0 and idx < minimum:
                del state['frames_already_tracked'][idx]
        # Conditioning outputs, prompt inputs, and their indices retain frame 0.

    def history_info(self):
        if self.state is None:
            return 0, 0
        return len(self.state['images']), len(self.state['output_dict']['non_cond_frame_outputs'])

    def warmup(self):
        if not self.compiled_components:
            return
        print('[COMPILE] Warming up the local model before opening video/control connections...', flush=True)
        size = self.model.image_size
        frame = np.zeros((size, size, 3), dtype=np.uint8)
        started = time.perf_counter()
        # Point and box prompts use different token counts. Warm both so the
        # first mouse selection does not trigger compilation during tracking.
        self.start(frame, point=(size//2, size//2))
        self.start(frame, (size//4, size//4, 3*size//4, 3*size//4))
        for _ in range(max(20, self.model.max_obj_ptrs_in_encoder + 1)):
            self.update(frame)
        self.reset()
        self.torch.cuda.reset_peak_memory_stats(self.device)
        print(f'[COMPILE] Warmup finished in {time.perf_counter()-started:.1f}s', flush=True)