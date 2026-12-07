import json
from collections import Counter


class BytePairTokenizer:
    def __init__(self) -> None:
        self.special_tokens = ["<EOS>", "<PAD>"]
        self.vocab: dict[bytes, int] = {b'<EOS>': 0, b'<PAD>': 1}
        self.merges: list[tuple[bytes, bytes]] = []  # порядок важен!
        self._prefill_vocab()

    def _prefill_vocab(self):
        for i in range(2, 256):
            self.vocab[i.to_bytes(1, "little")] = i

    def learn(self, corpus: str, num_merges: int = 1000):
        """
        Обучает BPE на всём корпусе целиком (без разбиения на слова).
        """
        b = corpus.encode("utf-8")
        seq: list[bytes] = [bytes([byte]) for byte in b]

        for _ in range(num_merges):
            pair_counts = Counter()
            for i in range(len(seq) - 1):
                pair_counts[(seq[i], seq[i + 1])] += 1

            if not pair_counts:
                break

            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break  # больше нет смысла сливать

            new_token = best_pair[0] + best_pair[1]
            if new_token not in self.vocab:
                new_id = len(self.vocab)
                self.vocab[new_token] = new_id

            self.merges.append(best_pair)
            seq = self._merge_pair(seq, best_pair, new_token)

    @staticmethod
    def _merge_pair(seq: list[bytes], pair: tuple[bytes, bytes], new_token: bytes) -> list[bytes]:
        merged = []
        i = 0
        while i < len(seq):
            if i < len(seq) - 1 and seq[i] == pair[0] and seq[i + 1] == pair[1]:
                merged.append(new_token)
                i += 2
            else:
                merged.append(seq[i])
                i += 1
        return merged

    def save_to_file(self, filepath):
        data = {
            "vocab": {tok.hex(): idx for tok, idx in self.vocab.items()},
            "merges": [[a.hex(), b.hex()] for a, b in self.merges],
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load_from_file(self, filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.vocab = {bytes.fromhex(tok): idx for tok, idx in data["vocab"].items()}
        self.merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in data["merges"]]

    def tokenize(self, text: str) -> list[int]:
        b = text.encode("utf-8")
        seq: list[bytes] = [bytes([byte]) for byte in b]

        # Применяем merges в том порядке, в котором они были выучены
        for pair in self.merges:
            new_token = pair[0] + pair[1]
            seq = self._merge_pair(seq, pair, new_token)

        return [self.vocab[token] for token in seq]

    def detokenize(self, token_arr: list[int]) -> str:
        id_to_token = {idx: tok for tok, idx in self.vocab.items()}
        byte_seq = b"".join(id_to_token[i] for i in token_arr if i in id_to_token)
        return byte_seq.decode("utf-8", errors="replace")

    @property
    def EOS_token(self):
        return 0

    @property
    def vocab_size(self):
        return len(self.vocab)


