"""GRV-SAM3 inference core: concept extraction, SAM3-DMS recall, candidate tubes and verification.

The pieces are used by grv_sam3.pipeline.runner, which adds the Ground word, the response-map
point seeds and dataset I/O on top of GRVSAM3Pipeline.
"""

import os
import re
import sys
import json
import glob
import uuid
import numpy as np
from PIL import Image
from typing import List, Dict, Tuple, Any, Optional
from contextlib import contextmanager
import torch
import cv2

from grv_sam3.paths import CONFIG_DIR, REPO_ROOT, SAM3_DMS_DIR

SUPPORTED_MODEL_TYPES = ("qwen3",)


def contains_color_attribute(expression: str) -> bool:
    """
    Detect if the referring expression contains color attributes.

    When color attributes are present, we MUST use bbox visualization instead of mask,
    because mask overlay will hide the original color information that MLLM needs to judge.

    Args:
        expression: Referring expression string

    Returns:
        True if expression contains color words, False otherwise
    """
    # Common color words (English)
    color_words = {
        "black",
        "white",
        "red",
        "blue",
        "green",
        "yellow",
        "orange",
        "purple",
        "pink",
        "brown",
        "gray",
        "grey",
        "silver",
        "golden",
        "dark",
        "light",
        "bright",
        "pale",
        "deep",
        "navy",
        "maroon",
        "olive",
        "cyan",
        "magenta",
        "beige",
        "tan",
        "cream",
        "ivory",
        "colored",
        "colour",
        "color",
    }

    # Convert to lowercase and split into words
    words = expression.lower().split()

    # Check if any color word appears
    for word in words:
        # Remove punctuation for matching
        clean_word = word.strip(".,!?;:()[]{}\"'-")
        if clean_word in color_words:
            return True

    return False


class SharedMLLMBackend:
    """One Qwen3-VL instance shared by the counting prompt (adapter off) and the verifier (adapter on)."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        model_type: str = "qwen3",
        base_model_path: Optional[str] = None,
        adapter_path: Optional[str] = None,
    ):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.model_type = model_type.lower()
        if self.model_type not in SUPPORTED_MODEL_TYPES:
            raise ValueError(f"unsupported model_type {model_type!r}; this release runs Qwen3-VL")
        if adapter_path and not base_model_path:
            raise ValueError("base_model_path is required when adapter_path is given")
        load_path = base_model_path or model_path
        if not load_path:
            raise ValueError("either model_path or base_model_path must be given")
        self.has_adapter = bool(base_model_path and adapter_path)

        print(f"[MLLM] loading {load_path}", flush=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            load_path,
            dtype="auto",
            device_map="auto",
            local_files_only=True,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(load_path, local_files_only=True)
        if self.has_adapter:
            from peft import PeftModel

            print(f"[MLLM] attaching adapter {adapter_path}", flush=True)
            model = PeftModel.from_pretrained(model, adapter_path, local_files_only=True).eval()
        self.model = model
        self.device = self._resolve_device(model)

    @staticmethod
    def _resolve_device(model):
        device = getattr(model, "device", None)
        if device is not None:
            return device
        try:
            return next(model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @contextmanager
    def mode(self, use_adapter: bool):
        """Run the block with the LoRA adapter enabled or disabled."""
        disable_adapter = getattr(self.model, "disable_adapter", None)
        if use_adapter or not self.has_adapter or disable_adapter is None:
            yield self.model
            return
        with disable_adapter():
            yield self.model


def normalize_concept(phrase) -> str:
    """Lower-case a concept word and strip everything but letters, digits, spaces and hyphens."""
    if phrase is None:
        return ""
    text = str(phrase).strip().lower()
    text = re.sub(r"[\n\r\t]+", " ", text)
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip(" -")


def evenly_spaced(items: List[Any], n: int) -> List[Any]:
    """n items spread evenly over the list, first and last included."""
    if n <= 0:
        raise ValueError("n must be > 0")
    if len(items) <= n:
        return list(items)
    if n == 1:
        return [items[0]]
    idx = sorted({round(i * (len(items) - 1) / (n - 1)) for i in range(n)})
    return [items[i] for i in idx]


def _first_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Parse the first balanced {...} block of a model response (tolerates trailing commas)."""
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, escape, end = 0, False, False, -1
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end < 0:
        end = text.rfind("}")
    if end <= start:
        return None
    try:
        out = json.loads(re.sub(r",(\s*[}\]])", r"\1", text[start : end + 1]))
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


class ConceptExtractor:
    """Counting prompt on the frozen backbone: concept word and number of targets N.

    The concept word is replaced by the Ground word when a category cache is given
    (records with video_id, expression and pred_category); N always comes from the prompt.
    """

    def __init__(
        self,
        mllm_path: Optional[str] = None,
        model_type: str = "qwen3",
        category_prompt_path: Optional[str] = None,
        backend: Optional[SharedMLLMBackend] = None,
        num_frames: int = 3,
        category_override_cache_path: Optional[str] = None,
    ):
        self.backend = backend or SharedMLLMBackend(model_path=mllm_path, model_type=model_type)
        self.processor = self.backend.processor
        self.num_frames = int(num_frames)
        category_prompt_path = category_prompt_path or str(CONFIG_DIR / "prompts" / "counting.txt")
        with open(category_prompt_path, "r", encoding="utf-8") as f:
            self.system_prompt = f.read().strip()
        self.category_override_cache = self._load_category_cache(category_override_cache_path)
        if self.category_override_cache:
            print(
                f"[Concept] {len(self.category_override_cache)} Ground words from {category_override_cache_path}"
            )

    @staticmethod
    def _load_category_cache(cache_path: Optional[str]) -> Dict[Tuple[str, str], Dict[str, Any]]:
        if not cache_path:
            return {}
        if not os.path.exists(cache_path):
            raise FileNotFoundError(f"category cache not found: {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        records = payload.get("records", []) if isinstance(payload, dict) else payload
        cache = {}
        for rec in records:
            if not isinstance(rec, dict):
                continue
            video_id = str(rec.get("video_id", "")).strip()
            expression = str(rec.get("expression", "")).strip()
            if video_id and expression and normalize_concept(rec.get("pred_category") or rec.get("category")):
                cache[(video_id, expression)] = rec
        return cache

    def _lookup_category(self, video_path: Optional[str], expression: str) -> Optional[Dict[str, Any]]:
        if not self.category_override_cache or not video_path:
            return None
        parts = os.path.normpath(video_path).split(os.sep)
        # Video ids are flat (Ref-YouTube-VOS, DAVIS) or nested such as OVIS/train/00e92ab4 (ReVOS).
        for start in range(len(parts) - 1, -1, -1):
            record = self.category_override_cache.get(("/".join(parts[start:]), str(expression).strip()))
            if record is not None:
                return record
        return None

    def _messages(self, frame_paths: List[str], expression: str) -> List[Dict[str, Any]]:
        content = [{"type": "image", "image": p} for p in frame_paths]
        content.append({"type": "text", "text": f"Expression: {expression}\nReturn one JSON object only."})
        return [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {"role": "user", "content": content},
        ]

    def extract_category(
        self, referring_expression: str, video_path: Optional[str] = None
    ) -> Tuple[str, int, Dict]:
        """Return (concept word, N, info) for an expression, looking at evenly spaced frames."""
        frames = sorted(glob.glob(os.path.join(video_path, "*.jpg"))) if video_path else []
        messages = self._messages(
            evenly_spaced(frames, self.num_frames) if frames else [], referring_expression
        )
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            do_sample_frames=False,
        ).to(self.backend.device)
        with torch.no_grad(), self.backend.mode(use_adapter=False) as model:
            output_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        response = self.processor.batch_decode(
            [out[len(inp) :] for inp, out in zip(inputs["input_ids"], output_ids)],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        result = _first_json_object(response)
        if result is None:
            m = re.search(r"[\"']category[\"']\s*:\s*[\"']([^\"']+)[\"']", response)
            n = re.search(r"[\"']num_targets[\"']\s*:\s*(\d+)", response)
            result = {"category": m.group(1) if m else None, "num_targets": int(n.group(1)) if n else 1}
            rule = "unparsed"
        else:
            reasoning = result.get("reasoning")
            rule = reasoning.get("final_rule_applied", "N/A") if isinstance(reasoning, dict) else "N/A"
        reasoning = result.get("reasoning")
        sub_conditions = reasoning.get("sub_conditions", []) if isinstance(reasoning, dict) else []

        category = normalize_concept(result.get("category"))
        if not category:
            category = normalize_concept(
                referring_expression.split()[0] if referring_expression else "object"
            )
        record = self._lookup_category(video_path, referring_expression)
        if record is not None:
            ground_word = normalize_concept(record.get("pred_category") or record.get("category"))
            if ground_word:
                category, rule = ground_word, f"ground_word; prompt_rule={rule}"
        num_targets = result.get("num_targets", 1)
        if num_targets == 0:
            num_targets = 1  # an expression refers to at least one object
        print(f"[Concept] '{referring_expression}' -> '{category}', N={num_targets}")
        return category, num_targets, {"sub_conditions": sub_conditions, "final_rule_applied": rule}


@contextmanager
def _prepend_sys_path(path: str):
    path = os.path.abspath(path)
    added = path not in sys.path
    if added:
        sys.path.insert(0, path)
    try:
        yield
    finally:
        if added:
            try:
                sys.path.remove(path)
            except ValueError:
                pass


def _parse_gpus_to_use(value) -> List[int]:
    if value is None:
        return [0]
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]
    text = str(value).strip()
    if not text:
        return [0]
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def _budget(value: Any) -> Optional[int]:
    """A positive candidate budget, or None (= no limit) for null / 0 / negative values."""
    if value is None or value is False:
        return None
    value = int(value)
    return value if value > 0 else None


def resolve_candidate_recall_top_k(num_targets: Any, recall_cfg: Optional[Dict] = None) -> Optional[int]:
    """How many instances SAM3-DMS may track from the concept prompt (max_num_objects)."""
    return _budget((recall_cfg or {}).get("candidate_recall_top_k", 24))


def resolve_candidate_keep_top_k(num_targets: Any, recall_cfg: Optional[Dict] = None) -> Optional[int]:
    """How many recalled tubes are kept, ranked by the sum of SAM3's per-frame scores."""
    return _budget((recall_cfg or {}).get("candidate_keep_top_k", 7))


class DMSConceptRecall:
    """Concept recall with SAM3-DMS: every instance the concept word prompts, tracked through the video."""

    def __init__(
        self,
        dms_repo: str,
        checkpoint_path: str,
        gpus_to_use: Optional[List[int]] = None,
        async_loading_frames: bool = False,
        video_loader_type: str = "cv2",
        max_frame_num_to_track: int = None,
        offload_video_to_cpu: bool = False,
        offload_output_to_cpu_for_eval: bool = False,
        trim_past_non_cond_mem_for_eval: bool = False,
    ):
        self.dms_repo = os.path.abspath(dms_repo)
        self.checkpoint_path = checkpoint_path
        self.gpus_to_use = [0] if gpus_to_use is None else gpus_to_use
        self.async_loading_frames = bool(async_loading_frames)
        self.video_loader_type = video_loader_type
        self.max_frame_num_to_track = max_frame_num_to_track
        self.offload_video_to_cpu = bool(offload_video_to_cpu)
        self.offload_output_to_cpu_for_eval = bool(offload_output_to_cpu_for_eval)
        self.trim_past_non_cond_mem_for_eval = bool(trim_past_non_cond_mem_for_eval)

        if not os.path.isdir(self.dms_repo):
            raise FileNotFoundError(f"SAM3-DMS repo not found: {self.dms_repo}")
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"SAM3 checkpoint not found: {self.checkpoint_path}")

        print(f"[SAM3DMSRecall] Loading SAM3-DMS from {self.dms_repo}")
        with _prepend_sys_path(self.dms_repo):
            from sam3.model_builder import build_sam3_video_predictor

            self.predictor = build_sam3_video_predictor(
                gpus_to_use=self.gpus_to_use,
                checkpoint_path=self.checkpoint_path,
            )
        self.predictor.async_loading_frames = self.async_loading_frames
        self.predictor.video_loader_type = self.video_loader_type
        self.predictor.offload_video_to_cpu = self.offload_video_to_cpu
        tracker = getattr(self.predictor.model, "tracker", None)
        if tracker is not None:
            tracker.offload_output_to_cpu_for_eval = self.offload_output_to_cpu_for_eval
            tracker.trim_past_non_cond_mem_for_eval = self.trim_past_non_cond_mem_for_eval
        if self.offload_video_to_cpu:
            print("[SAM3DMSRecall] offload_video_to_cpu=True")
        if self.offload_output_to_cpu_for_eval:
            print("[SAM3DMSRecall] offload_output_to_cpu_for_eval=True")
        if self.trim_past_non_cond_mem_for_eval:
            print("[SAM3DMSRecall] trim_past_non_cond_mem_for_eval=True")
        print("[SAM3DMSRecall] SAM3-DMS loaded successfully")

    @staticmethod
    def _to_numpy_mask(mask) -> np.ndarray:
        if torch.is_tensor(mask):
            mask = mask.detach().cpu().numpy()
        arr = np.asarray(mask)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        return (arr > 0).astype(np.uint8)

    def recall_all_instances_stream(
        self,
        video_path: str,
        category: str,
        session_id: str = None,
        max_frame_num_to_track: int = None,
        candidate_top_k: int = None,
    ):
        print(f"\n[SAM3DMSRecall] Recalling all instances of category: '{category}'")
        print(f"[SAM3DMSRecall] Video path: {video_path}")
        session_id = session_id or f"dms_recall_{uuid.uuid4().hex}"
        started = False
        original_max_num_objects = None
        budget_top_k = None
        effective_max_frames = (
            max_frame_num_to_track if max_frame_num_to_track is not None else self.max_frame_num_to_track
        )
        try:
            response = self.predictor.handle_request(
                dict(
                    type="start_session",
                    resource_path=video_path,
                    session_id=session_id,
                    offload_video_to_cpu=self.offload_video_to_cpu,
                )
            )
            session_id = response.get("session_id", session_id)
            started = True
            print(f"[SAM3DMSRecall] Session started: {session_id}")

            if candidate_top_k is not None:
                try:
                    budget_top_k = int(candidate_top_k)
                except (TypeError, ValueError):
                    budget_top_k = None
                if budget_top_k is not None and budget_top_k > 0 and hasattr(self.predictor, "model"):
                    model_max_num_objects = getattr(self.predictor.model, "max_num_objects", None)
                    if model_max_num_objects is not None:
                        original_max_num_objects = model_max_num_objects
                        self.predictor.model.max_num_objects = budget_top_k
                        print(
                            f"[SAM3DMSRecall] Candidate budgeting enabled: "
                            f"max_num_objects={budget_top_k} (score-based top-k)"
                        )

            add_prompt_response = self.predictor.handle_request(
                dict(type="add_prompt", session_id=session_id, frame_index=0, text=category)
            )
            initial_outputs = add_prompt_response.get("outputs", {}) or {}
            initial_obj_ids = initial_outputs.get("out_obj_ids", [])
            if torch.is_tensor(initial_obj_ids):
                initial_obj_ids = initial_obj_ids.detach().cpu().numpy()
            initial_obj_ids = [int(x) for x in np.asarray(initial_obj_ids).reshape(-1).tolist()]
            if budget_top_k is not None and budget_top_k > 0:
                print(f"[SAM3DMSRecall] Candidate budgeting after prompt: kept={initial_obj_ids}")

            request = dict(type="propagate_in_video", session_id=session_id, propagation_direction="both")
            if effective_max_frames is not None:
                request["max_frame_num_to_track"] = int(effective_max_frames)
            for response in self.predictor.handle_stream_request(request):
                frame_idx = int(response["frame_index"])
                outputs = response.get("outputs", {}) or {}
                obj_ids = outputs.get("out_obj_ids", [])
                masks = outputs.get("out_binary_masks", None)
                probs = outputs.get("out_probs", None)
                if masks is None or len(obj_ids) == 0:
                    continue
                if torch.is_tensor(obj_ids):
                    obj_ids = obj_ids.detach().cpu().numpy()
                if torch.is_tensor(probs):
                    probs = probs.detach().cpu().numpy()
                obj_ids = np.asarray(obj_ids).reshape(-1).tolist()
                probs = None if probs is None else np.asarray(probs).reshape(-1).tolist()
                if probs is None or len(probs) != len(obj_ids):
                    raise RuntimeError(
                        "SAM3-DMS propagation output is missing aligned out_probs; "
                        "native-score candidate filtering cannot continue."
                    )
                frame_masks = {}
                frame_scores = {}
                for i, obj_id in enumerate(obj_ids):
                    obj_id = int(obj_id)
                    mask_np = self._to_numpy_mask(masks[i])
                    native_score = float(probs[i])
                    frame_masks[obj_id] = mask_np
                    frame_scores[obj_id] = native_score
                if frame_masks:
                    yield frame_idx, frame_masks, frame_scores

        finally:
            if original_max_num_objects is not None and hasattr(self.predictor, "model"):
                self.predictor.model.max_num_objects = original_max_num_objects
            if started:
                self.predictor.handle_request(dict(type="close_session", session_id=session_id))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def recall_all_instances(
        self,
        video_path: str,
        category: str,
        session_id: str = None,
        max_frame_num_to_track: int = None,
        candidate_top_k: int = None,
    ) -> Dict[int, Dict[int, np.ndarray]]:
        all_masks: Dict[int, Dict[int, np.ndarray]] = {}
        for frame_idx, frame_masks, _frame_scores in self.recall_all_instances_stream(
            video_path=video_path,
            category=category,
            session_id=session_id,
            max_frame_num_to_track=max_frame_num_to_track,
            candidate_top_k=candidate_top_k,
        ):
            all_masks[int(frame_idx)] = frame_masks
        return all_masks


def build_sam3_recall_backend(sam3_checkpoint: str, recall_cfg: Optional[Dict] = None):
    recall_cfg = dict(recall_cfg or {})
    backend = str(recall_cfg.get("backend") or "dms").strip().lower()
    if backend not in {"dms", "sam3_dms", "sam3-dms"}:
        raise ValueError(f"Unsupported sam3_recall backend: {backend!r} (only SAM3-DMS is supported)")
    dms_repo = recall_cfg.get("dms_repo") or str(SAM3_DMS_DIR)
    if not os.path.isabs(dms_repo):
        dms_repo = str(REPO_ROOT / dms_repo)
    return DMSConceptRecall(
        dms_repo=dms_repo,
        checkpoint_path=recall_cfg.get("checkpoint_path") or sam3_checkpoint,
        gpus_to_use=_parse_gpus_to_use(recall_cfg.get("gpus_to_use")),
        async_loading_frames=bool(recall_cfg.get("async_loading_frames", False)),
        video_loader_type=str(recall_cfg.get("video_loader_type", "cv2")),
        max_frame_num_to_track=recall_cfg.get("max_frame_num_to_track"),
        offload_video_to_cpu=bool(recall_cfg.get("offload_video_to_cpu", False)),
        offload_output_to_cpu_for_eval=bool(recall_cfg.get("offload_output_to_cpu_for_eval", False)),
        trim_past_non_cond_mem_for_eval=bool(recall_cfg.get("trim_past_non_cond_mem_for_eval", False)),
    )


class VisualTubeBuilder:
    """Draw each candidate tube on ``num_keyframes`` frames sampled evenly from the frames it covers.

    Styles: "mask" (semi-transparent green overlay) or "bbox" (box around the largest component; used when
    the expression names a colour, so the overlay does not hide it). Annotated frames are also written as
    JPEGs under ``temp_dir`` for the verifier.
    """

    STYLES = ("mask", "bbox")

    def __init__(
        self, num_keyframes: int = 4, temp_dir: str = "visual_tubes_temp", visualization_style: str = "mask"
    ):
        if visualization_style not in self.STYLES:
            raise ValueError(
                f"unknown visualization_style: {visualization_style!r} (expected one of {self.STYLES})"
            )
        self.num_keyframes = num_keyframes
        self.temp_dir = temp_dir
        self.visualization_style = visualization_style
        os.makedirs(temp_dir, exist_ok=True)
        print(
            f"[VisualTube] {num_keyframes} frames per tube, style={visualization_style}, temp dir {temp_dir}"
        )

    def sample_frames(self, frames_with_obj: List[int]) -> List[int]:
        if len(frames_with_obj) <= self.num_keyframes:
            return frames_with_obj
        step = len(frames_with_obj) // self.num_keyframes
        return [frames_with_obj[i * step] for i in range(self.num_keyframes)]

    def build_tubes(
        self, video_path: str, all_masks: Dict[int, Dict[int, np.ndarray]], referring_expression: str = None
    ) -> Dict[int, Dict[str, Any]]:
        """all_masks: Dict[frame_idx][obj_id] -> binary mask.

        Returns Dict[obj_id] -> {'frame_arrays', 'frame_paths', 'frame_indices'} (annotated RGB frames,
        their JPEG paths, and their indices in the video)."""
        frame_files = sorted(glob.glob(os.path.join(video_path, "*.jpg")))
        obj_ids = sorted({obj_id for frame_masks in all_masks.values() for obj_id in frame_masks})
        print(f"\n[VisualTube] Building tubes for {len(obj_ids)} objects")
        visual_tubes = {}
        for obj_id in obj_ids:
            frames_with_obj = [t for t in sorted(all_masks) if obj_id in all_masks[t]]
            if not frames_with_obj:
                continue
            obj_temp_dir = os.path.join(self.temp_dir, f"obj_{obj_id}")
            os.makedirs(obj_temp_dir, exist_ok=True)
            arrays, paths, indices = [], [], []
            for frame_idx in self.sample_frames(frames_with_obj):
                if frame_idx >= len(frame_files):
                    continue
                frame = np.array(Image.open(frame_files[frame_idx]).convert("RGB"))
                mask = all_masks[frame_idx][obj_id]
                if self.visualization_style == "bbox":
                    annotated = self._draw_bbox(frame, mask)
                else:
                    annotated = self._draw_mask(frame, mask)
                path = os.path.join(obj_temp_dir, f"frame_{frame_idx:05d}.jpg")
                Image.fromarray(annotated).save(path)
                arrays.append(annotated)
                paths.append(path)
                indices.append(frame_idx)
            visual_tubes[obj_id] = {"frame_arrays": arrays, "frame_paths": paths, "frame_indices": indices}
            print(
                f"[VisualTube] Object {obj_id}: {len(arrays)} frames "
                f"(lifespan: {frames_with_obj[0]}-{frames_with_obj[-1]}), indices: {indices}"
            )
        return visual_tubes

    @staticmethod
    def _draw_mask(frame: np.ndarray, mask: np.ndarray, alpha: float = 0.25) -> np.ndarray:
        out = frame.copy()
        mask_bool = mask > 0
        overlay_color = np.array([0, 220, 0], dtype=np.uint8)
        out[mask_bool] = (out[mask_bool] * (1 - alpha) + overlay_color * alpha).astype(np.uint8)
        return out

    @staticmethod
    def _draw_bbox(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8) if frame.max() <= 1.0 else frame.astype(np.uint8)
        canvas = frame.copy()
        contours, _ = cv2.findContours(
            (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[-2:]
        if contours:
            x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 0, 255), 4)
        return canvas


class SemanticDiscriminator:
    """Verify: score every candidate tube with the verifier (P(Yes)) and keep the best num_targets."""

    def __init__(
        self,
        mllm_path: Optional[str] = None,
        prompt_template_path: Optional[str] = None,
        prompt_type: str = "yesno_images",
        model_type: str = "qwen3",
        backend: Optional[SharedMLLMBackend] = None,
    ):
        """
        Args:
            mllm_path: Path to a Qwen3-VL model (when no shared backend is given)
            prompt_template_path: Path to discrimination prompt template file
            prompt_type: "yesno" (tube frames as a video) or "yesno_images" (each frame
                as a separate image, as in verifier training). The score is P(yes).
            model_type: MLLM family; only "qwen3" is supported
            backend: Shared MLLM backend; scoring runs with the verifier adapter enabled.
        """
        if prompt_type not in ("yesno", "yesno_images"):
            raise ValueError(f"unknown prompt_type: {prompt_type!r}")
        self.prompt_type = prompt_type
        if prompt_template_path is None:
            prompt_template_path = str(CONFIG_DIR / "prompts" / f"verify_{prompt_type}.txt")
        self.prompt_template_path = prompt_template_path
        self.backend = backend or SharedMLLMBackend(model_path=mllm_path, model_type=model_type)
        self.processor = self.backend.processor
        self.device = self.backend.device

        with open(prompt_template_path, "r", encoding="utf-8") as f:
            self.prompt_template = f.read()
        # Prompt for colour expressions (tubes drawn as boxes); None = same prompt as masks.
        self.bbox_prompt_template = None
        print(f"[Discriminator] prompt {prompt_template_path} ({prompt_type})")

    def score_and_filter(
        self,
        visual_tubes: Dict[int, Dict[str, any]],
        referring_expression: str,
        num_targets: int,
        return_details: bool = False,
        visualization_style: str = None,
    ) -> tuple:
        """
        Score each Visual Tube and return Top-K object IDs.

        Args:
            visual_tubes: Dict[obj_id] -> {'frame_arrays': [...], 'frame_paths': [...]}
            referring_expression: Original complex expression
            num_targets: Number of targets to keep
            return_details: If True, return detailed scores for each candidate
            visualization_style: Visualization style used ('bbox', 'mask', etc.) for prompt selection

        Returns:
            If return_details=False:
                selected_obj_ids: List of Top-K object IDs
            If return_details=True:
                (selected_obj_ids, detailed_scores)
                where detailed_scores is Dict[obj_id] -> {'score': float, 'prob_yes': float, ...}
        """
        print(
            f"\n[Discriminator] Scoring {len(visual_tubes)} candidates for '{referring_expression}', keep {num_targets}"
        )
        if visualization_style == "bbox" and self.bbox_prompt_template is not None:
            prompt_template = self.bbox_prompt_template
        else:
            prompt_template = self.prompt_template

        scores, detailed_scores = {}, {}
        for obj_id, tube_data in visual_tubes.items():
            frame_paths = tube_data.get("frame_paths", [])
            # The Qwen3-VL video processor needs at least 2 frames; separate images work with one.
            if len(frame_paths) < 2 and self.prompt_type != "yesno_images":
                detailed_scores[obj_id] = {
                    "score": None,
                    "prediction": "SKIPPED",
                    "skipped": True,
                    "skip_reason": f"insufficient_frames({len(frame_paths)})",
                    "num_frames": len(frame_paths),
                }
                print(f"[Discriminator] Object {obj_id}: skipped ({len(frame_paths)} frame)")
                continue
            result = self._score_tube_yesno(obj_id, frame_paths, referring_expression, prompt_template)
            scores[obj_id] = result["score"]
            detailed_scores[obj_id] = result

        sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
        selected_ids = sorted_ids[:num_targets]
        for obj_id in sorted_ids:
            print(f"  Object {obj_id}: {scores[obj_id]:.3f} {'selected' if obj_id in selected_ids else ''}")
        if return_details:
            return selected_ids, detailed_scores
        return selected_ids

    def _score_tube_yesno(
        self, obj_id: int, tube_frame_paths: List[str], referring_expression: str, prompt_template: str = None
    ) -> Dict[str, float]:
        """
        Score a single Visual Tube using MLLM with Yes/No logits (score = P(Yes)).

        Args:
            obj_id: Object ID
            tube_frame_paths: List of paths to annotated frames (in temporal order)
            referring_expression: Target expression
            prompt_template: Prompt template to use (if None, use self.prompt_template)

        Returns:
            dict: {'score', 'prob_yes', 'prob_no', 'prediction'}
        """
        if prompt_template is None:
            prompt_template = self.prompt_template

        prompt = prompt_template.format(referring_expression=referring_expression)

        if self.prompt_type == "yesno_images":
            visual_content = [{"type": "image", "image": frame_path} for frame_path in tube_frame_paths]
        else:
            visual_content = [{"type": "video", "video": tube_frame_paths}]

        messages = [
            {
                "role": "user",
                "content": visual_content + [{"type": "text", "text": prompt}],
            }
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            do_sample_frames=False,
        ).to(self.device)

        yes_token_id = self.processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
        no_token_id = self.processor.tokenizer.encode("No", add_special_tokens=False)[0]

        with torch.no_grad(), self.backend.mode(use_adapter=True) as model:
            outputs = model.generate(
                **inputs, max_new_tokens=1, return_dict_in_generate=True, output_scores=True, do_sample=False
            )

        first_token_logits = outputs.scores[0][0]
        yes_logit = first_token_logits[yes_token_id].item()
        no_logit = first_token_logits[no_token_id].item()

        import torch.nn.functional as F

        yes_no_logits = torch.tensor([yes_logit, no_logit])
        yes_no_probs = F.softmax(yes_no_logits, dim=0)
        prob_yes = yes_no_probs[0].item()
        prob_no = yes_no_probs[1].item()
        score = prob_yes

        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], outputs.sequences)
        ]
        response = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        pred = "Yes" if prob_yes >= prob_no else "No"

        print(
            f"[Discriminator] Object {obj_id}: Response='{response}', "
            f"Probs=[Yes:{prob_yes:.3f}, No:{prob_no:.3f}], Pred={pred}, Score={score:.3f}"
        )

        return {"score": score, "prob_yes": prob_yes, "prob_no": prob_no, "prediction": response}


class GRVSAM3Pipeline:
    """Concept recall with SAM3, candidate tubes, and verification with the trained verifier."""

    def __init__(
        self,
        mllm_path: Optional[str],
        sam3_checkpoint: str,
        num_tube_frames: int = 8,
        visualization_style: str = "mask",
        visual_tube_temp_dir: str = "visual_tubes_temp",
        prompt_type: str = "yesno_images",
        prompt_template_path: Optional[str] = None,
        model_type: str = "qwen3",
        concept_config: Dict = None,
        base_mllm_path: Optional[str] = None,
        mllm_adapter_path: Optional[str] = None,
        sam3_recall_cfg: Optional[Dict] = None,
    ):
        """
        Args:
            mllm_path: Path to a merged MLLM (alternative to base_mllm_path + mllm_adapter_path)
            sam3_checkpoint: Path to the SAM3 checkpoint
            num_tube_frames: Frames per candidate tube
            visualization_style: How a candidate is drawn ("mask"; "bbox" is used for colour expressions)
            visual_tube_temp_dir: Directory for the annotated frames given to the verifier
            prompt_type: "yesno" (frames as a video) or "yesno_images" (frames as separate images)
            prompt_template_path: Verifier prompt file
            model_type: MLLM family ("qwen3")
            concept_config: Concept extraction options (category_prompt_path, num_frames,
                category_override_cache_path = Ground words)
            base_mllm_path: Base model shared by the counting prompt and the verifier
            mllm_adapter_path: Verifier LoRA adapter, enabled only while scoring candidates
            sam3_recall_cfg: SAM3-DMS recall options and candidate budget
        """
        # Colour words switch the tube drawing to bboxes for one expression; this is the style to restore.
        self._original_visualization_style = visualization_style
        concept_config = concept_config or {}

        self.shared_mllm = SharedMLLMBackend(
            model_path=mllm_path,
            model_type=model_type,
            base_model_path=base_mllm_path,
            adapter_path=mllm_adapter_path,
        )
        self.concept_extractor = ConceptExtractor(
            None,
            model_type=model_type,
            category_prompt_path=concept_config.get(
                "category_prompt_path", str(CONFIG_DIR / "prompts" / "counting.txt")
            ),
            backend=self.shared_mllm,
            category_override_cache_path=concept_config.get("category_override_cache_path"),
            num_frames=int(concept_config.get("num_frames", 3)),
        )
        self.sam3_recall_cfg = dict(sam3_recall_cfg or {})
        self.sam3_recall = build_sam3_recall_backend(sam3_checkpoint, self.sam3_recall_cfg)
        print(
            f"[GRV-SAM3] recall: candidate_recall_top_k={resolve_candidate_recall_top_k(1, self.sam3_recall_cfg)}, "
            f"candidate_keep_top_k={resolve_candidate_keep_top_k(1, self.sam3_recall_cfg)}"
        )
        self.tube_builder = VisualTubeBuilder(
            num_tube_frames,
            temp_dir=visual_tube_temp_dir,
            visualization_style=visualization_style,
        )
        self.discriminator = SemanticDiscriminator(
            None,
            prompt_template_path,
            prompt_type,
            model_type,
            backend=self.shared_mllm,
        )
        print("[GRV-SAM3] pipeline ready")

    def recall(self, video_path: str, category: str, num_targets: int):
        """Run SAM3-DMS with the concept word and keep the candidates with the largest score sums.

        Returns (masks, score_sums, recall_top_k, keep_top_k); masks is Dict[frame_idx][obj_id] -> mask.
        """
        recall_top_k = resolve_candidate_recall_top_k(num_targets, self.sam3_recall_cfg)
        keep_top_k = resolve_candidate_keep_top_k(num_targets, self.sam3_recall_cfg)
        masks, score_sums = {}, {}
        for frame_idx, frame_masks, frame_scores in self.sam3_recall.recall_all_instances_stream(
            video_path,
            category,
            candidate_top_k=recall_top_k,
        ):
            if not frame_masks:
                continue
            masks[int(frame_idx)] = frame_masks
            for obj_id in frame_masks:
                if obj_id not in frame_scores:
                    raise RuntimeError(f"missing SAM3 score for frame={frame_idx}, obj_id={obj_id}")
                score_sums[int(obj_id)] = score_sums.get(int(obj_id), 0.0) + float(frame_scores[obj_id])
        if keep_top_k is not None and int(keep_top_k) > 0 and len(score_sums) > int(keep_top_k):
            kept = set(sorted(score_sums, key=lambda o: (-float(score_sums[o]), int(o)))[: int(keep_top_k)])
            masks = {f: {int(o): m for o, m in fm.items() if int(o) in kept} for f, fm in masks.items()}
            masks = {f: fm for f, fm in masks.items() if fm}
            score_sums = {o: s for o, s in score_sums.items() if o in kept}
        return masks, score_sums, recall_top_k, keep_top_k

    def predict(self, video_path: str, referring_expression: str, return_details: bool = False) -> tuple:
        """Segment the referent(s) of an expression in a frame folder.

        Returns (final_masks, visual_tubes) or, with return_details, also a dict with
        'category', 'num_targets', 'all_candidates', 'selected_candidates', 'scores',
        'candidate_score_sums' and 'all_masks'.
        """
        print(f"[GRV-SAM3] {video_path}: '{referring_expression}'")
        has_color = contains_color_attribute(referring_expression)
        if has_color:
            # Filled masks hide the colour the expression refers to; draw boxes instead.
            self.tube_builder.visualization_style = "bbox"

        category, num_targets, reasoning = self.concept_extractor.extract_category(
            referring_expression, video_path
        )
        all_masks, score_sums, recall_top_k, keep_top_k = self.recall(video_path, category, num_targets)
        details = {
            "category": category,
            "num_targets": num_targets,
            "candidate_recall_top_k": recall_top_k,
            "candidate_keep_top_k": keep_top_k,
            "candidate_score_sums": {int(k): float(v) for k, v in sorted(score_sums.items())},
            "sub_conditions": reasoning.get("sub_conditions", []),
            "final_rule_applied": reasoning.get("final_rule_applied", "N/A"),
            "all_candidates": [],
            "selected_candidates": [],
            "scores": {},
            "all_masks": all_masks,
        }
        n_objects = len({o for fm in all_masks.values() for o in fm})
        print(f"[GRV-SAM3] concept '{category}', N={num_targets}, {n_objects} candidates")
        if not all_masks:
            self.tube_builder.visualization_style = self._original_visualization_style
            return ({}, {}, details) if return_details else ({}, {})

        visual_tubes = self.tube_builder.build_tubes(video_path, all_masks, referring_expression)
        selected, scores = self.discriminator.score_and_filter(
            visual_tubes,
            referring_expression,
            num_targets,
            return_details=True,
            visualization_style=self.tube_builder.visualization_style,
        )
        if has_color:
            self.tube_builder.visualization_style = self._original_visualization_style

        final_masks = {f: {o: m for o, m in fm.items() if o in selected} for f, fm in all_masks.items()}
        print(f"[GRV-SAM3] selected {selected}")
        if not return_details:
            return final_masks, visual_tubes
        details.update(
            all_candidates=sorted(visual_tubes.keys()), selected_candidates=selected, scores=scores
        )
        return final_masks, visual_tubes, details


def compute_j_score(pred_mask, gt_mask):
    """Compute J-score (IoU) between prediction and ground truth"""
    pred_binary = (pred_mask > 0).astype(np.uint8)
    gt_binary = (gt_mask > 0).astype(np.uint8)

    intersection = np.logical_and(pred_binary, gt_binary).sum()
    union = np.logical_or(pred_binary, gt_binary).sum()

    if union == 0:
        return 1.0 if intersection == 0 else 0.0

    return intersection / union
