import collections
import json
import os

class SimpleBPE:
    def __init__(self, vocab_size=4096):
        self.vocab_size = vocab_size
        self.merges = {}
        self.vocab = {bytes([i]): i for i in range(256)}
        self.inverse_vocab = {i: bytes([i]) for i in range(256)}
        
    def train(self, data: bytes):
        """Train BPE on raw bytes."""
        print(f"Training BPE Tokenizer to vocab size {self.vocab_size}...")
        tokens = list(data)
        
        while len(self.vocab) < self.vocab_size:
            stats = collections.defaultdict(int)
            for pair in zip(tokens, tokens[1:]):
                stats[pair] += 1
                
            if not stats:
                break
                
            best_pair = max(stats, key=stats.get)
            new_id = len(self.vocab)
            self.merges[best_pair] = new_id
            
            # Combine bytes
            new_byte_val = self.inverse_vocab[best_pair[0]] + self.inverse_vocab[best_pair[1]]
            self.vocab[new_byte_val] = new_id
            self.inverse_vocab[new_id] = new_byte_val
            
            # Replace in tokens
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) == best_pair:
                    new_tokens.append(new_id)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
            
            if len(self.vocab) % 500 == 0:
                print(f"  Vocab size: {len(self.vocab)}")
                
        print(f"BPE Training complete. Final vocab size: {len(self.vocab)}")

    def encode(self, text: bytes) -> list[int]:
        tokens = list(text)
        while len(tokens) >= 2:
            stats = collections.defaultdict(int)
            for i in range(len(tokens) - 1):
                stats[(tokens[i], tokens[i+1])] += 1
                
            # Find the pair to merge that was learned earliest (lowest ID)
            pair_to_merge = None
            min_id = float('inf')
            for pair in stats:
                if pair in self.merges and self.merges[pair] < min_id:
                    min_id = self.merges[pair]
                    pair_to_merge = pair
                    
            if not pair_to_merge:
                break
                
            new_id = self.merges[pair_to_merge]
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) == pair_to_merge:
                    new_tokens.append(new_id)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        return tokens

    def decode(self, tokens: list[int]) -> bytes:
        result = bytearray()
        for t in tokens:
            result.extend(self.inverse_vocab[t])
        return bytes(result)
        
    def save(self, path: str):
        # Convert tuples to string keys for JSON
        merges_str = {f"{p[0]},{p[1]}": v for p, v in self.merges.items()}
        with open(path, "w") as f:
            json.dump({"vocab_size": self.vocab_size, "merges": merges_str}, f)
            
    def load(self, path: str):
        with open(path, "r") as f:
            data = json.load(f)
        self.vocab_size = data["vocab_size"]
        self.merges = {tuple(map(int, k.split(","))): v for k, v in data["merges"].items()}
        
        self.vocab = {bytes([i]): i for i in range(256)}
        self.inverse_vocab = {i: bytes([i]) for i in range(256)}
        for pair, v in self.merges.items():
            new_byte_val = self.inverse_vocab[pair[0]] + self.inverse_vocab[pair[1]]
            self.vocab[new_byte_val] = v
            self.inverse_vocab[v] = new_byte_val
