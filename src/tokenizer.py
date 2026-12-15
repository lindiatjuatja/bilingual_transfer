import json
import os

from transformers import PreTrainedTokenizer

class CustomTokenizer(PreTrainedTokenizer):
    def __init__(self, vocab, **kwargs):
        # Add special tokens to vocab if they don't exist
        special_tokens = ['<pad>', '<eos>', '<unk>']
        for token in special_tokens:
            if token not in vocab:
                vocab[token] = len(vocab)
        
        self.vocab = vocab
        self.id_to_token = {i: token for token, i in vocab.items()}
        self.token_to_id = vocab
        
        super().__init__(
            pad_token='<pad>',
            eos_token='<eos>',
            unk_token='<unk>',
            **kwargs
        )
        
        # Set the token IDs for special tokens
        self.pad_token_id = self.token_to_id['<pad>']
        self.eos_token_id = self.token_to_id['<eos>']
        self.unk_token_id = self.token_to_id['<unk>']
    
    def _tokenize(self, text):
        """Required method for PreTrainedTokenizer"""
        return text.split()
    
    def _convert_token_to_id(self, token):
        """Required method for PreTrainedTokenizer"""
        return self.token_to_id.get(token, self.unk_token_id)
    
    def _convert_id_to_token(self, index):
        """Required method for PreTrainedTokenizer"""
        return self.id_to_token.get(index, '<unk>')
    
    def get_vocab(self):
        """Required method for PreTrainedTokenizer"""
        return self.token_to_id.copy()
    
    @property
    def vocab_size(self):
        return len(self.vocab)

    def save_vocabulary(self, save_directory, filename_prefix=None):
        vocab_file = f"{save_directory}/vocab.json"
        with open(vocab_file, 'w') as f:
            json.dump(self.vocab, f, indent=2)
        return (vocab_file,)
    
    @classmethod
    def from_pretrained(cls, save_directory, **kwargs):
        """Load tokenizer from saved directory"""
        vocab_file = os.path.join(save_directory, "vocab.json")
        
        if not os.path.exists(vocab_file):
            raise FileNotFoundError(f"Vocabulary file not found: {vocab_file}")
        
        with open(vocab_file, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        
        return cls(vocab, **kwargs)