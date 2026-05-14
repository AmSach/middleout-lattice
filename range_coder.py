import sys
import numpy as np
import constriction

class RangeEncoder:
    def __init__(self, filepath):
        self.filepath = filepath
        self.encoder = constriction.stream.queue.RangeEncoder()

    def encode(self, symbols, cumfreq):
        freqs = np.diff(cumfreq)
        probs = freqs.astype(np.float32) / freqs.sum()
        model = constriction.stream.model.Categorical(probs, perfect=False)
        for symbol in symbols:
            self.encoder.encode(symbol, model)

    def close(self):
        compressed = self.encoder.get_compressed()
        if sys.byteorder != 'little':
            compressed.byteswap(inplace=True)
        compressed.tofile(self.filepath)

class RangeDecoder:
    def __init__(self, filepath):
        compressed_read = np.fromfile(filepath, dtype=np.uint32)
        if sys.byteorder != 'little':
            compressed_read.byteswap(inplace=True)
        self.decoder = constriction.stream.queue.RangeDecoder(compressed_read)

    def decode(self, num_symbols, cumfreq):
        freqs = np.diff(cumfreq)
        probs = freqs.astype(np.float32) / freqs.sum()
        model = constriction.stream.model.Categorical(probs, perfect=False)
        symbols = []
        for _ in range(num_symbols):
            symbols.append(self.decoder.decode(model))
        return symbols

    def close(self):
        pass
