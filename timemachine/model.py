"""Load TimeMachine and combine text, age-text, identity, and age conditions."""
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionInpaintPipeline

from .attention import LoRAAttnProcessor, LoRAIPAttnProcessor


class EmbeddingProjection(torch.nn.Module):
    """The projection names/shapes match the released checkpoint exactly."""

    def __init__(self, input_dim, output_dim=768, num_tokens=16):
        super().__init__()
        self.num_tokens = num_tokens
        self.proj = torch.nn.Sequential(
            torch.nn.Linear(input_dim, input_dim * 2),
            torch.nn.GELU(),
            torch.nn.Linear(input_dim * 2, output_dim * num_tokens),
        )
        self.norm = torch.nn.LayerNorm(output_dim)

    def forward(self, embedding):
        return self.norm(self.proj(embedding).reshape(-1, self.num_tokens, 768))


class TimeMachine:
    """One loaded pipeline, reused across all identities and ages."""

    def __init__(self, model_root: Path, device="cuda:0"):
        if not torch.cuda.is_available() or not device.startswith("cuda"):
            raise RuntimeError("Inference requires an NVIDIA GPU with CUDA.")
        self.device = torch.device(device)
        self.dtype = torch.float16
        scheduler = DDIMScheduler(
            num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
            beta_schedule="scaled_linear", clip_sample=False,
            set_alpha_to_one=False, steps_offset=1,
        )
        vae = AutoencoderKL.from_pretrained(
            model_root / "external_models/sd-vae-ft-mse",
            torch_dtype=self.dtype, local_files_only=True,
        )
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            model_root / "external_models/stable-diffusion-v1-5",
            vae=vae, scheduler=scheduler, torch_dtype=self.dtype,
            feature_extractor=None, safety_checker=None, local_files_only=True,
        ).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self._install_attention()
        self.identity_projection = EmbeddingProjection(512).to(self.device, self.dtype)
        self.age_projection = EmbeddingProjection(384).to(self.device, self.dtype)

        state = torch.load(model_root / "ckpt/Time Machine.bin", map_location="cpu", weights_only=True)
        self.identity_projection.load_state_dict(state["image_proj"], strict=True)
        self.age_projection.load_state_dict(state["age_proj"], strict=True)
        processors = torch.nn.ModuleList(self.pipe.unet.attn_processors.values())
        processors.load_state_dict(state["ip_adapter"], strict=True)
        self.codebook = torch.load(model_root / "ckpt/age_codebook.pt", map_location="cpu", weights_only=True)

    def _install_attention(self):
        unet = self.pipe.unet
        processors = {}
        for name in unet.attn_processors:
            if name.startswith("mid_block"):
                hidden = unet.config.block_out_channels[-1]
            elif name.startswith("up_blocks"):
                hidden = list(reversed(unet.config.block_out_channels))[int(name.split(".")[1])]
            else:
                hidden = unet.config.block_out_channels[int(name.split(".")[1])]
            if name.endswith("attn1.processor"):
                processor = LoRAAttnProcessor(hidden_size=hidden, rank=128)
            else:
                processor = LoRAIPAttnProcessor(
                    hidden_size=hidden, cross_attention_dim=unet.config.cross_attention_dim,
                    rank=128, ip_num_tokens=16, age_num_tokens=16, age_text_num_tokens=8,
                )
            processors[name] = processor.to(self.device, self.dtype)
        unet.set_attn_processor(processors)

    def _age_text(self, text):
        # Age text has its own eight-token branch; it is not appended to the caption.
        tokens = self.pipe.tokenizer(
            text, padding="max_length", max_length=8,
            truncation=True, return_tensors="pt",
        )
        attention_mask = None
        if getattr(self.pipe.text_encoder.config, "use_attention_mask", False):
            attention_mask = tokens.attention_mask.to(self.device)
        encoded = self.pipe.text_encoder(
            tokens.input_ids.to(self.device), attention_mask=attention_mask,
        )[0].to(self.device, self.dtype)
        return encoded

    @torch.inference_mode()
    def generate(self, image, mask, identity, age, prompt, negative_prompt, parameters):
        """Generate one age from the unchanged input, with a freshly seeded generator."""
        cfg = parameters
        for processor in self.pipe.unet.attn_processors.values():
            processor.lora_scale = cfg["lora_scale"]
            if isinstance(processor, LoRAIPAttnProcessor):
                for key in ("ip_scale", "age_scale", "age_text_scale"):
                    setattr(processor, key, cfg[key])
        identity = identity.to(self.device, self.dtype)
        age_embedding = self.codebook[age].to(self.device, self.dtype)
        identity_tokens = self.identity_projection(identity)
        null_identity = self.identity_projection(torch.zeros_like(identity))
        age_tokens = self.age_projection(age_embedding)
        null_age = self.age_projection(torch.zeros_like(age_embedding))
        caption, negative_caption = self.pipe.encode_prompt(
            [prompt], device=self.device, num_images_per_prompt=1,
            do_classifier_free_guidance=True, negative_prompt=[negative_prompt],
        )
        conditional = torch.cat(
            [caption, self._age_text(f"{age} years old"), identity_tokens, age_tokens], dim=1,
        )
        unconditional = torch.cat(
            [negative_caption, self._age_text(""), null_identity, null_age], dim=1,
        )
        generator = torch.Generator(self.device).manual_seed(cfg["seed"])
        (result,) = self.pipe(
            image=image, mask_image=mask, prompt_embeds=conditional,
            negative_prompt_embeds=unconditional, generator=generator,
            guidance_scale=cfg["guidance_scale"], strength=cfg["strength"],
            num_inference_steps=cfg["steps"],
        ).images
        return result
