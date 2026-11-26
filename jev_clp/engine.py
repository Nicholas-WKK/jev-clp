"""Contextual candidate/decide readout matching the v7 training prompt."""
from pathlib import Path
import hashlib
import platform

from decision_index.engines import Engine, Unsupported
from decision_index.vision import images
from decision_index.vision.engines import answer, single_choice

QUERY_INSTRUCTION = "Represent the image and question to match the correct answer."
REFERENCE = str(Path(__file__).with_name("collator.py"))
MIN_PIXELS = 28 * 28

from .collator import (
    TrainCollator, STATE_START, QUESTION_START, OPTION_START, OPTION_END,
    DECIDE, escape_control_tokens,
)
from .modeling_wemm_embedding import WeMMEmbedding
from . import MODEL_NAME


def format_message(text, image_inputs=(), options=(), instruction=QUERY_INSTRUCTION):
    content = [{"type": "text", "text": STATE_START}]
    content.extend({"type": "image", "image": image} for image in image_inputs)
    content.append({
        "type": "text",
        "text": QUESTION_START + escape_control_tokens(instruction) + "\n"
                + escape_control_tokens(text),
    })
    content.append({
        "type": "text",
        "text": "\n" + "".join(
            OPTION_START + escape_control_tokens(option) + OPTION_END
            for option in options
        ) + DECIDE,
    })
    return [{"role": "user", "content": content}]


class VisionEngine(Engine):
    latency = "Batch wall time / rows including image IO and the contextual backbone forward; throughput, not serial latency certification."

    def __init__(self, model, image_root=".", max_pixels=1638400, device="cuda:0", revision=None, **options):
        import torch
        import transformers
        from transformers import AutoProcessor
        if options:
            raise TypeError(f"Unknown engine options: {sorted(options)}")
        if max_pixels != 1638400:
            raise ValueError("This submitted configuration requires max_pixels=1638400")
        source = model
        if not Path(model).is_dir():
            from huggingface_hub import snapshot_download
            model = snapshot_download(model, revision=revision)
        self.torch, self.root, self.model_path = torch, image_root, model
        self.max_pixels = max_pixels
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.processor = AutoProcessor.from_pretrained(
            model, padding_side="right", min_pixels=MIN_PIXELS, max_pixels=max_pixels)
        self.model = WeMMEmbedding.from_pretrained(
            model, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa").to(self.device).eval()
        self.context_limit = self.model.config.text_config.max_position_embeddings
        self.collator = TrainCollator(self.processor, "/unused-eph-prefix")
        # Evaluation only: MMMU-Pro has up to 12 image-rendered choices.
        self.collator.max_options = 12
        self.provenance = {
            "kind": "jev-clp-contextual-candidate-decide", "model": source, "revision": revision, "model_name": MODEL_NAME, "context_limit": self.context_limit, "max_options": 12, "max_images": 8,
            "training_collator": REFERENCE,
            "training_collator_sha256": hashlib.sha256(Path(REFERENCE).read_bytes()).hexdigest(),
            "custom_model_sha256": hashlib.sha256(Path(__file__).with_name("modeling_wemm_embedding.py").read_bytes()).hexdigest(),
            "query_instruction": QUERY_INSTRUCTION,
            "option_instruction": None, "padding_side": "right",
            "truncation": False, "max_pixels": max_pixels, "min_pixels": MIN_PIXELS,
            "processor_image_budget": dict(self.processor.image_processor.size),
            "image_resize": "Official kit per-image cap, then model processor at the same cap.",
            "policy": "Training state/question/option/decide markers and control-token escaping; ordered images without Image N labels; all candidates in the same user prompt, original order and no letter prefixes; training collator tokenization and readout positions; normalized candidate-end and decide hidden states; native-dtype dot products, no candidate deduplication; image-only options use official letter criteria.",
            "readout_policy": "Candidate-end and decide hidden states from one backbone forward; no generation.",
            "torch": torch.__version__, "transformers": transformers.__version__,
        }

    def runtime(self):
        return {"python": platform.python_version(), "gpu": self.torch.cuda.get_device_name(self.device)}

    def encode(self, conversations):
        processed = self.collator._tokenize(conversations, [
            sum(item["type"] == "image" for turn in turns for item in turn["content"])
            for turns in conversations
        ])
        if (processed["attention_mask"].sum(-1) > self.context_limit).any():
            raise Unsupported(f"Request exceeds context limit {self.context_limit}; no truncation")
        self.last_input_lengths = processed["attention_mask"].sum(-1).tolist()
        grid = processed.get("image_grid_thw")
        positions = processed["readout_positions"].to(self.device)
        inputs = {
            key: value.to(self.device) for key, value in processed.items()
            if key not in {"readout_positions", "num_images_per_sample"}
        }
        with self.torch.no_grad():
            self.model.model.rope_deltas = None
            hidden = self.model.model(**inputs).last_hidden_state
            batch = self.torch.arange(hidden.shape[0], device=hidden.device)[:, None]
            embeddings = self.torch.nn.functional.normalize(hidden[batch, positions], dim=-1)
        return embeddings, grid

    def batch(self, payloads):
        try:
            return self._batch(payloads)
        except Exception as exc:
            self.torch.cuda.empty_cache()
            if len(payloads) == 1:
                return [exc]
            mid = len(payloads)//2
            return self.batch(payloads[:mid]) + self.batch(payloads[mid:])

    def _batch(self, payloads):
        conversations, info = [], []
        for p in payloads:
            key, q, keys = single_choice(p["questions"])
            if p.get("state"):
                raise Unsupported("This vision engine requires empty state")
            if not 2 <= len(keys) <= self.collator.max_options:
                raise Unsupported("Between 2 and 12 answer choices supported; options are never filtered")
            if len(p.get("images", [])) > 8:
                raise Unsupported("At most 8 images per request supported")
            imgs = [images.pil(ref, self.root, self.max_pixels).convert("RGB") for ref in p.get("images", [])]
            question = q["instructions"].strip()
            options = [str(q["criteria"][k]).strip() for k in keys]
            conversations.append(format_message(question, imgs, options, QUERY_INSTRUCTION))
            info.append((key, keys, len(imgs)))
        embeddings, grid = self.encode(conversations)
        result, image_pos = [], 0
        grids = grid.tolist() if grid is not None else []
        patch = self.processor.image_processor.patch_size
        merge = self.processor.image_processor.merge_size
        for i, (key, keys, nimgs) in enumerate(info):
            # Match training: normalized decide and contextual candidate-end vectors.
            scores = self.torch.mm(embeddings[i, -1].unsqueeze(0), embeddings[i, :len(keys)].t()).squeeze(0)
            if not self.torch.isfinite(scores).all():
                raise ValueError("Non-finite embedding similarities")
            choice = keys[int(self.torch.argmax(scores).item())]
            gs = grids[image_pos:image_pos+nimgs]
            px = [t*h*w*patch*patch for t,h,w in gs]
            if len(gs) != nimgs or any(p > self.max_pixels for p in px):
                raise ValueError("Missing image grid or over benchmark pixel cap")
            result.append((answer(key, keys, choice, scores.float().softmax(-1).cpu().tolist(), MODEL_NAME), {
                "input_tokens": int(self.last_input_lengths[i]),
                "similarity_scores": dict(zip(keys, scores.float().cpu().tolist())),
                "image_pixels": px, "image_tokens": sum(t*h*w//(merge*merge) for t,h,w in gs),
                "query_instruction": QUERY_INSTRUCTION, "readout": (payloads[i].get("prompt") or {}).get("readout"),
            }))
            image_pos += nimgs
        self.torch.cuda.synchronize(self.device)
        return result

    def __call__(self, state, questions, images=(), prompt=None):
        result = self.batch([dict(state=state, questions=questions, images=images, prompt=prompt)])[0]
        if isinstance(result, Exception):
            raise result
        return result
