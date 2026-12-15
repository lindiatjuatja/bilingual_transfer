from transformers import GPT2Config

def get_model_config(model: str, vocab_size: int, tokenizer):
    configs = {
        # non-embedding params: ~2.3M
        "xxsmall": GPT2Config(
            vocab_size=vocab_size,
            n_embd=256,
            n_layer=3,
            n_head=4,
            n_inner=1024,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        ),

        # ~19M
        "xsmall": GPT2Config(
            vocab_size=vocab_size,
            n_embd=512,
            n_layer=6,
            n_head=8,
            n_inner=2048,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        ),
        # ~85M
        "small": GPT2Config(
            vocab_size=vocab_size,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        ),
        # ~302M
        "medium": GPT2Config(
            vocab_size=vocab_size,
            n_embd=1024,
            n_layer=24,
            n_head=16,
            n_inner=4096,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        ),
    }
    assert model in configs.keys(), f"{model} not supported. Options available are: {configs.keys()}"
    return configs[model]
