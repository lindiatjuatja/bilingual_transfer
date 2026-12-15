import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from typing import Optional, Union

from src.tokenizer import CustomTokenizer

# GPT-2's c_attn output order
ATTN_PROJECTIONS = ["query", "key", "value"]

def load_tokenizer(model_path: str):
    """Tokenizer saved with a checkpoint (falls back to the repo's whitespace
    CustomTokenizer, which AutoTokenizer can't load)."""
    try:
        return AutoTokenizer.from_pretrained(model_path)
    except Exception:
        return CustomTokenizer.from_pretrained(model_path)


class HiddenRepExtractor:
    def __init__(self, model, tokenizer):
        """
        Args:
            model: Pre-loaded Hugging Face model (should support output_hidden_states=True)
            tokenizer: Pre-loaded Hugging Face tokenizer
        """
        self.tokenizer = tokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Move model to device and set to eval mode
        self.model = model.to(self.device)
        self.model.eval()
        
    @classmethod
    def from_pretrained(cls, model_name: str):
        # Create a HiddenStateExtractor from a pre-trained model name or path.
        # Loads model with fp16 if available.
        tokenizer = load_tokenizer(model_name)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model = AutoModel.from_pretrained(model_name, output_hidden_states=True, dtype=dtype)
        return cls(model, tokenizer)
    
    def extract_hidden_states(
        self,
        input_sequence: str,
        target_positions: Optional[Union[list[int], int]] = None,
        layers: Optional[Union[list[int], int]] = None
    ) -> dict[str, np.ndarray]:
        """
        Extract hidden representations of tokens at specific positions from each layer.

        Args:
            input_sequence (str): Input text sequence
            target_positions: Int or list of position indices of target tokens.
                              If None, extracts for all positions.
            layers : Specific layer(s) to extract from. If None, extracts from all layers.

        Returns:
            Dict[str, np.ndarray]: Dictionary with layer names as keys and hidden states as values.
                                    Format: {"layer_0": array, ...}, where array shape is
                                    (num_positions, hidden_dim)

        Raises:
            ValueError: If target positions are out of bounds or if invalid layer indices are specified
        """
        # Validate layer indices if provided
        max_layers = self.model.config.num_hidden_layers + 1  # +1 for embedding layer
        if layers is not None:
            if isinstance(layers, int):
                layers = [layers]
            for layer_idx in layers:
                if layer_idx < 0 or layer_idx >= max_layers:
                    raise ValueError(f"Layer index {layer_idx} is out of bounds. Model has {max_layers} layers (0 to {max_layers-1})")

        # Tokenize the input sequence
        tokens = self.tokenizer.encode(input_sequence, return_tensors="pt").to(self.device)
        seq_len = tokens.size(1)

        # Determine target positions
        if target_positions is None:
            positions_to_extract = list(range(seq_len))
        else:
            for pos in target_positions:
                if pos < 0 or pos >= seq_len:
                    raise ValueError(f"Target position {pos} is out of bounds for sequence length {seq_len}")
            positions_to_extract = target_positions

        # Forward pass
        with torch.no_grad():
            outputs = self.model(tokens)

        # Extract hidden states for all layers
        hidden_states = outputs.hidden_states  # Tuple of (batch_size, seq_len, hidden_dim)

        # Determine which layers to extract
        if layers is None:
            layers_to_extract = range(len(hidden_states))
        else:
            layers_to_extract = layers

        # Extract the target tokens' hidden states from specified layers
        target_hidden_states = {}

        for layer_idx in layers_to_extract:
            layer_hidden_state = hidden_states[layer_idx]  # (batch_size, seq_len, hidden_dim) batch_size is 1 since we process one sequence at a time
            layer_hidden_state = layer_hidden_state[0, positions_to_extract, :].cpu().numpy()  # (num_positions, hidden_dim)
            target_hidden_states[f"layer_{layer_idx}"] = layer_hidden_state

        return target_hidden_states

    def extract_attn_projections(
        self,
        input_sequence: str,
        components: list[str] = ATTN_PROJECTIONS,
        layers: Optional[Union[list[int], int]] = None,
    ) -> dict[str, np.ndarray]:
        """
        Extract each token's attention query / key / value vectors (LN1(h) W_Q,
        W_K, W_V, all heads concatenated, before attention mixes tokens) in
        each layer, all from one forward pass.

        Layer L (1..n_layer) is block L-1, the block whose output is hidden
        layer L in extract_hidden_states. GPT-2 computes q, k, v with one
        projection (c_attn), whose output is [q, k, v].

        Returns:
            {"<component>_<L>": array of shape (seq_len, hidden_dim), ...}
        """
        for component in components:
            if component not in ATTN_PROJECTIONS:
                raise ValueError(f"Unknown attention projection {component!r} (expected one of {ATTN_PROJECTIONS})")
        num_layers = self.model.config.num_hidden_layers
        if layers is None:
            layers = list(range(1, num_layers + 1))
        elif isinstance(layers, int):
            layers = [layers]
        for layer_idx in layers:
            if layer_idx < 1 or layer_idx > num_layers:
                raise ValueError(f"Attention layer {layer_idx} is out of bounds (1 to {num_layers})")

        embed_dim = self.model.config.hidden_size
        captured = {}
        hooks = []
        for layer_idx in layers:
            c_attn = self.model.h[layer_idx - 1].attn.c_attn

            def _hook(module, inputs, output, layer_idx=layer_idx):
                captured[layer_idx] = output[0]

            hooks.append(c_attn.register_forward_hook(_hook))

        tokens = self.tokenizer.encode(input_sequence, return_tensors="pt").to(self.device)
        try:
            with torch.no_grad():
                self.model(tokens)
        finally:
            for hook in hooks:
                hook.remove()

        out = {}
        for layer_idx in layers:
            for component in components:
                i = ATTN_PROJECTIONS.index(component)
                out[f"{component}_{layer_idx}"] = captured[layer_idx][:, i * embed_dim:(i + 1) * embed_dim].cpu().numpy()
        return out

    def extract_value_vectors(
        self,
        input_sequence: str,
        layers: Optional[Union[list[int], int]] = None,
    ) -> dict[str, np.ndarray]:
        """Attention value vectors per layer (see extract_attn_projections).

        Returns:
            {"value_<L>": array of shape (seq_len, hidden_dim), ...}
        """
        return self.extract_attn_projections(input_sequence, components=["value"], layers=layers)
