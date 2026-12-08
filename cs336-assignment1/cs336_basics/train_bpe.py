import os
import re
import regex
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import BinaryIO
import heapq
from dataclasses import dataclass

@dataclass(slots=True)
class HeapItem:
    count: int
    pair: tuple[int, int]
    byte_pair: tuple[bytes, bytes]


    # 重写 __lt__()，按照bytes 字典序最大优先级进行排序
    def __lt__(self, other):
        # count越大，优先级越高
        if self.count != other.count:
            return self.count > other.count

        # count相同，bytes 字典序越大，优先级越高
        return self.byte_pair > other.byte_pair


def build_heap(pair_counts, vocab):
    heap = [
        HeapItem(
            count=count,
            pair=pair,
            byte_pair=(vocab[pair[0]], vocab[pair[1]])
        )
        for pair, count in pair_counts.items()
        if count > 0
    ]

    heapq.heapify(heap)

    return heap

# 在弹出堆顶时与pair_count数据判断其是否仍然有效
def pop_valid_pair(heap, pair_counts):
    while heap:
        item = heapq.heappop(heap)

        current_count = pair_counts.get(item.pair, 0)

        if current_count > 0 and current_count == item.count:
            return item.pair

    return None

# 建立倒排索引
def build_pair_index(
    words: list[tuple[int, ...]],
    word_counts: list[int]
) -> tuple[
    Counter[tuple[int, int]],
    dict[tuple[int, int], set[int]]
]:
    pair_counts = Counter() # 每个 pair 的全局count
    pair_to_words = defaultdict(set) # 倒排索引：pair -> 包含该 pair 的 word_id 集合

    for word_id, indices in enumerate(words):
        count = word_counts[word_id]

        for pair in zip(indices, indices[1:]):
            pair_counts[pair] += count
            pair_to_words[pair].add(word_id)

    return pair_counts, pair_to_words

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def process_chunk(args):
    input_path, start, end, special_tokens = args
    special_pattern = "|".join(map(regex.escape, sorted(special_tokens, key=len, reverse=True)))
    local_counts = Counter()
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        # Run pre-tokenization on your chunk and store the counts for each pre-token
        pre_tokens = []
        parts = (
        regex.split(f"({special_pattern})", chunk)
        if special_pattern
        else [chunk]
    )
        for part in parts:
            if not part:
                continue
            if part in special_tokens:
                continue  # Skip special tokens
        
            for m in regex.finditer(PAT, part):
                token = m.group().encode("utf-8")
                local_counts[token] += 1
        
        return local_counts   
        
def parallel_pretokenize(input_path, boundaries, special_tokens):
    tasks = [
        (input_path, start, end, special_tokens)
        for start, end in zip(boundaries[:-1], boundaries[1:])
    ]

    pretoken_dict: Counter[bytes] = Counter()

    with ProcessPoolExecutor() as executor:
        for local_counts in executor.map(process_chunk, tasks):
            pretoken_dict.update(local_counts)

    return pretoken_dict


def merge_pair(
    indices: tuple[int, ...],
    pair: tuple[int, int],
    new_token_id: int
) -> tuple[int, ...]:

    new_indices = []
    i = 0
    n = len(indices)

    while i < n:
        if (
            i + 1 < n
            and indices[i] == pair[0]
            and indices[i + 1] == pair[1]
        ):
            new_indices.append(new_token_id)
            i += 2
        else:
            new_indices.append(indices[i])
            i += 1

    return tuple(new_indices)

def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Train a BPE tokenizer on the input file.
    vocab: dict[int, bytes]  The tokenizer vocabulary, a mapping from int (token ID in the 
    vocabulary) to bytes (token bytes).
    merges: list[tuple[bytes, bytes]]  A list of BPE merges produced from training. Each list 
    item is a tuple of bytes (<token1>, <token2>), representing that <token1> was merged with 
    <token2>. The merges should be ordered by order of creation.
    """
    # Implementation of BPE training logic goes here
    ## Usage
    vocab: dict[int, bytes] = {x: bytes([x]) for x in range(256)} #The tokenizer vocabulary, a mapping from int (token ID in the vocabulary) to bytes (token bytes)
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")

    if vocab_size <= len(vocab):
        raise ValueError("vocab size is too small")

    merges: list[tuple[int, int]] = []

    # pretokenize
    with open(input_path, "rb") as f:
        num_processes = 4
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

        # The following is a serial implementation, but you can parallelize this
        # by sending each start/end pair to a set of processes.
        raw_counts = parallel_pretokenize(input_path, boundaries, special_tokens) 

    # 为每种 pre-token 分配固定 word_id
    words: list[tuple[int, int]] = [] #pre-token bytes (108, 111, 119),(108, 111, 119, 101, 114)
    word_counts: list[int] = [] # 每种 pre-token 在语料中出现的次数

    for token, count in raw_counts.items():
        words.append(tuple(token))
        word_counts.append(count)

    del raw_counts

    # 初始化 pair count 和倒排索引, 避免每轮遍历全部 pre-token
    # pair_to_words: key: pair, value: set of word_ids that contain this pair 
    # (108, 111): {0, 1},
    # (111, 119): {0, 1},
    # (119, 101): {1},
    # (101, 114): {1},
    # (110, 101): {2}
    pair_counts, pair_to_words = build_pair_index(words, word_counts)

    # build maximum heap, 快速获取当前count最高的 pair，避免每轮调用 max(pair_counts),O((D+1)log H)
    heap = build_heap(pair_counts, vocab)    

    # BPE merge
    while heap and len(vocab) < vocab_size:

        # Find the most frequent pair
        most_frequent_pair = pop_valid_pair(
            heap, pair_counts
        )

        if most_frequent_pair is None:
            break


        # Merge the most frequent pair into a new token
        new_token_id = len(vocab)
        vocab[new_token_id] = (vocab[most_frequent_pair[0]] + vocab[most_frequent_pair[1]])

        merges.append(most_frequent_pair)

        # 通过倒排索引定位受影响的 word ids
        affected_words = list(pair_to_words[most_frequent_pair])

        # 记录本轮count发生变化的 pair
        changed_pairs: set[tuple[int, int]] = set()

        # 只遍历受影响的 word
        for word_id in affected_words:
            old_indices = words[word_id]
            count = word_counts[word_id]

            new_indices = merge_pair(old_indices, most_frequent_pair, new_token_id)

            # 统计合并前后的局部 pair count
            old_pairs = Counter(
                zip(old_indices, old_indices[1:])
            )

            new_pairs = Counter(
                zip(new_indices, new_indices[1:])
            )

            # 更新 word 序列
            words[word_id] = new_indices

            # 获取合并前后涉及的所有 pair
            all_pairs = old_pairs.keys() | new_pairs.keys()

            for pair in all_pairs:
                old_freq = old_pairs[pair]
                new_freq = new_pairs[pair]

                 # 增量更新全局 pair counts
                delta = (new_freq - old_freq) * count

                if delta != 0:
                    pair_counts[pair] += delta
                    changed_pairs.add(pair)

                # 更新倒排索引：删除旧word_id关联
                if old_freq > 0 and new_freq == 0:
                    pair_to_words[pair].remove(word_id)

                    if not pair_to_words[pair]:
                        del pair_to_words[pair]

                # 更新倒排索引：增加新word_id关联
                elif old_freq == 0 and new_freq > 0:
                    pair_to_words[pair].add(word_id)

        # 等所有倒排索引更新完，再将最终pair counts加入堆
        for pair in changed_pairs:

            count = pair_counts[pair]

            if count == 0:
                del pair_counts[pair]
                continue

            heapq.heappush(heap, HeapItem(count=count, pair=pair, byte_pair=(vocab[pair[0]], vocab[pair[1]])))   

        # 防止惰性删除导致堆无限膨胀
        if len(heap) > 4 * max(1, len(pair_counts)):
            heap = build_heap(pair_counts, vocab)

    # 将 int pair 转换为 bytes pair
    merges_bytes = [(vocab[a], vocab[b]) for a, b in merges]
                
    return vocab, merges_bytes  