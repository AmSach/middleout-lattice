import numpy as np

def bwt(data: bytes) -> tuple[bytes, int]:
    """
    Burrows-Wheeler Transform
    Returns the transformed data and the primary index required for reversal.
    """
    assert isinstance(data, bytes)
    if not data:
        return b"", 0
        
    # Create all cyclic rotations of the data
    n = len(data)
    rotations = [data[i:] + data[:i] for i in range(n)]
    
    # Sort the rotations lexicographically
    rotations.sort()
    
    # The BWT is the last column of the sorted rotations
    bwt_data = bytes(r[-1] for r in rotations)
    
    # Find the row that contains the original unrotated data
    primary_idx = rotations.index(data)
    
    return bwt_data, primary_idx

def ibwt(bwt_data: bytes, primary_idx: int) -> bytes:
    """
    Inverse Burrows-Wheeler Transform
    """
    if not bwt_data:
        return b""
        
    n = len(bwt_data)
    table = [b""] * n
    
    for _ in range(n):
        # Add the BWT string as the first column
        table = [bytes([b]) + t for b, t in zip(bwt_data, table)]
        # Sort the rows
        table.sort()
        
    return table[primary_idx]

# A fast implementation for larger chunks using numpy argsort
def fast_bwt(data: bytes) -> tuple[bytes, int]:
    if not data:
        return b"", 0
    n = len(data)
    # Using memoryviews/bytearrays for faster slicing
    # Note: For production on MB chunks, a true Suffix Array algorithm (SA-IS) is needed.
    # This is optimized for our 512-1024 byte chunk sizes.
    data_dbl = data + data
    rotations = [data_dbl[i:i+n] for i in range(n)]
    sorted_indices = sorted(range(n), key=lambda i: rotations[i])
    
    bwt_data = bytes(data_dbl[i + n - 1] for i in sorted_indices)
    primary_idx = sorted_indices.index(0)
    
    return bwt_data, primary_idx

def fast_ibwt(bwt_data: bytes, primary_idx: int) -> bytes:
    if not bwt_data:
        return b""
        
    n = len(bwt_data)
    
    # Standard linear time IBWT using LF-mapping
    # Count frequencies
    counts = np.zeros(256, dtype=np.int32)
    for b in bwt_data:
        counts[b] += 1
        
    # Cumulative counts for offsets
    offsets = np.zeros(256, dtype=np.int32)
    total = 0
    for i in range(256):
        offsets[i] = total
        total += counts[i]
        
    # Build LF mapping
    lf = np.zeros(n, dtype=np.int32)
    for i, b in enumerate(bwt_data):
        lf[i] = offsets[b]
        offsets[b] += 1
        
    # Reconstruct
    output = bytearray(n)
    curr = primary_idx
    
    # We walk backwards
    for i in range(n - 1, -1, -1):
        output[i] = bwt_data[curr]
        curr = lf[curr]
        
    return bytes(output)

def mtf_encode(data: bytes) -> bytes:
    symbols = list(range(256))
    output = bytearray()
    for b in data:
        idx = symbols.index(b)
        output.append(idx)
        symbols.pop(idx)
        symbols.insert(0, b)
    return bytes(output)

def mtf_decode(data: bytes) -> bytes:
    symbols = list(range(256))
    output = bytearray()
    for idx in data:
        b = symbols[idx]
        output.append(b)
        symbols.pop(idx)
        symbols.insert(0, b)
    return bytes(output)

def rle_encode(data: bytes) -> bytes:
    output = bytearray()
    i = 0
    n = len(data)
    while i < n:
        if data[i] == 0:
            count = 0
            while i < n and data[i] == 0 and count < 255:
                count += 1
                i += 1
            output.extend([0, count])
        else:
            output.append(data[i])
            i += 1
    return bytes(output)

def rle_decode(data: bytes) -> bytes:
    output = bytearray()
    i = 0
    n = len(data)
    while i < n:
        if data[i] == 0:
            count = data[i+1]
            output.extend([0] * count)
            i += 2
        else:
            output.append(data[i])
            i += 1
    return bytes(output)
