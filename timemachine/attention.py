"""TimeMachine attention branches, preserving checkpoint names and historical math.

Adapted from IP-Adapter / Diffusers.
Only the eager attention processors used by the published examples are retained.
"""
import torch
from torch import nn
from diffusers.models.lora import LoRALinearLayer


class LoRAAttnProcessor(nn.Module):
    """Self-attention with the checkpoint-compatible LoRA projections."""

    def __init__(
        self,
        hidden_size=None,
        cross_attention_dim=None,
        rank=4,
        network_alpha=None,
        lora_scale=1.0,
    ):
        super().__init__()

        self.rank = rank
        self.lora_scale = lora_scale
        
        self.to_q_lora = LoRALinearLayer(hidden_size, hidden_size, rank, network_alpha)
        self.to_k_lora = LoRALinearLayer(cross_attention_dim or hidden_size, hidden_size, rank, network_alpha)
        self.to_v_lora = LoRALinearLayer(cross_attention_dim or hidden_size, hidden_size, rank, network_alpha)
        self.to_out_lora = LoRALinearLayer(hidden_size, hidden_size, rank, network_alpha)

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        temb=None,
        *args,
        **kwargs,
    ):
        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states) + self.lora_scale * self.to_q_lora(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states) + self.lora_scale * self.to_k_lora(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states) + self.lora_scale * self.to_v_lora(encoder_hidden_states)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attention_probs = attn.get_attention_scores(query, key, attention_mask)
        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        hidden_states = attn.to_out[0](hidden_states) + self.lora_scale * self.to_out_lora(hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states

class LoRAIPAttnProcessor(nn.Module):
    """Cross-attention with separate caption, age-text, identity, and age branches."""

    def __init__(self, hidden_size, cross_attention_dim=None, rank=4, network_alpha=None, lora_scale=1.0, ip_scale=1.0, age_scale=1.0, age_text_scale=1.0,ip_num_tokens=16, age_num_tokens=16,age_text_num_tokens=8):
        super().__init__()

        self.rank = rank
        self.lora_scale = lora_scale
        
        self.to_q_lora = LoRALinearLayer(hidden_size, hidden_size, rank, network_alpha)
        self.to_k_lora = LoRALinearLayer(cross_attention_dim or hidden_size, hidden_size, rank, network_alpha)
        self.to_v_lora = LoRALinearLayer(cross_attention_dim or hidden_size, hidden_size, rank, network_alpha)
        self.to_out_lora = LoRALinearLayer(hidden_size, hidden_size, rank, network_alpha)

        self.hidden_size = hidden_size
        self.cross_attention_dim = cross_attention_dim

        self.ip_scale = ip_scale
        self.ip_num_tokens = ip_num_tokens

        self.age_scale = age_scale
        self.age_num_tokens = age_num_tokens

        self.age_text_scale = age_text_scale
        self.age_text_num_tokens = age_text_num_tokens

        self.to_k_ip = nn.Linear(cross_attention_dim or hidden_size, hidden_size, bias=False)
        self.to_v_ip = nn.Linear(cross_attention_dim or hidden_size, hidden_size, bias=False)

        self.to_k_age = nn.Linear(cross_attention_dim or hidden_size, hidden_size, bias=False)
        self.to_v_age = nn.Linear(cross_attention_dim or hidden_size, hidden_size, bias=False)

        self.to_k_age_text = nn.Linear(cross_attention_dim or hidden_size, hidden_size, bias=False)
        self.to_v_age_text = nn.Linear(cross_attention_dim or hidden_size, hidden_size, bias=False)

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        temb=None,
        *args,
        **kwargs,
    ):
        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states) + self.lora_scale * self.to_q_lora(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        else:
            prompt_pos = encoder_hidden_states.shape[1] - self.age_text_num_tokens - self.ip_num_tokens - self.age_num_tokens
            age_text_pos = prompt_pos + self.age_text_num_tokens
            ip_pos = age_text_pos + self.ip_num_tokens
            encoder_hidden_states, age_text_hidden_states, ip_hidden_states, age_hidden_states = (
                encoder_hidden_states[:, :prompt_pos, :],
                encoder_hidden_states[:, prompt_pos:age_text_pos, :],
                encoder_hidden_states[:, age_text_pos:ip_pos, :],
                encoder_hidden_states[:, ip_pos:, :],
            )
            if attn.norm_cross:
                encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states) + self.lora_scale * self.to_k_lora(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states) + self.lora_scale * self.to_v_lora(encoder_hidden_states)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attention_probs = attn.get_attention_scores(query, key, attention_mask)
        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        ip_key = self.to_k_ip(ip_hidden_states)
        ip_value = self.to_v_ip(ip_hidden_states)

        ip_key = attn.head_to_batch_dim(ip_key)
        ip_value = attn.head_to_batch_dim(ip_value)

        ip_attention_probs = attn.get_attention_scores(query, ip_key, None)
        ip_hidden_states = torch.bmm(ip_attention_probs, ip_value)
        ip_hidden_states = attn.batch_to_head_dim(ip_hidden_states)

        age_key = self.to_k_age(age_hidden_states)
        age_value = self.to_v_age(age_hidden_states)

        age_key = attn.head_to_batch_dim(age_key)
        age_value = attn.head_to_batch_dim(age_value)

        age_attention_probs = attn.get_attention_scores(query, age_key, None)
        age_hidden_states = torch.bmm(age_attention_probs, age_value)
        age_hidden_states = attn.batch_to_head_dim(age_hidden_states)

        age_text_key = self.to_k_age_text(age_text_hidden_states)
        age_text_value = self.to_v_age_text(age_text_hidden_states)

        age_text_key = attn.head_to_batch_dim(age_text_key)
        age_text_value = attn.head_to_batch_dim(age_text_value)

        age_text_attention_probs = attn.get_attention_scores(query, age_text_key, None)
        age_text_hidden_states = torch.bmm(age_text_attention_probs, age_text_value)
        age_text_hidden_states = attn.batch_to_head_dim(age_text_hidden_states)

        hidden_states = hidden_states + self.ip_scale * ip_hidden_states + self.age_scale * age_hidden_states + self.age_text_scale * age_text_hidden_states

        hidden_states = attn.to_out[0](hidden_states) + self.lora_scale * self.to_out_lora(hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states
