import numpy as np
from typing import Any
import random

np.random.seed(0)


def layernorm_forward(x, alpha, beta, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    std = np.sqrt(var + eps)
    xhat = (x - mean) / std
    y = alpha * xhat + beta
    return y, (xhat, std, alpha)


def layernorm_backward(g, cache):
    xhat, std, alpha = cache
    dxhat = g * alpha
    m1 = dxhat.mean(axis=-1, keepdims=True)
    m2 = (dxhat * xhat).mean(axis=-1, keepdims=True)
    dx = (dxhat - m1 - xhat * m2) / std
    axes = tuple(range(g.ndim - 1))  # colsum по токенам
    dalpha = (g * xhat).sum(axis=axes)
    dbeta = g.sum(axis=axes)
    return dx, dalpha, dbeta


def attention_forward(x, W_qkv, scale, mask=None):
    """x: (L, d), W_qkv: (d, 3d) — слитые проекции Q/K/V."""
    d = W_qkv.shape[0]
    qkv = x @ W_qkv
    Q, K, V = qkv[:, :d], qkv[:, d : 2 * d], qkv[:, 2 * d :]
    S = Q @ K.T * scale
    if mask is not None:
        S = S + mask
    E = np.exp(S - S.max(axis=-1, keepdims=True))
    P = E / E.sum(axis=-1, keepdims=True)
    Att = P @ V
    return Att, (x, Q, K, V, P)


def attention_backward(G, cache, W_qkv, scale):
    """G: dE/dAtt. Возвращает (delta = dE/d(вход в attention), dW_qkv)."""
    x, Q, K, V, P = cache
    dP = G @ V.T
    dV = P.T @ G
    dS = P * (dP - (P * dP).sum(axis=-1, keepdims=True))
    dQ = dS @ K * scale
    dK = dS.T @ Q * scale
    dQKV = np.concatenate([dQ, dK, dV], axis=1)
    dW_qkv = x.T @ dQKV
    delta = dQKV @ W_qkv.T
    return delta, dW_qkv


class TransformerEncoderLayer:
    def __init__(self, embed_size: int, random_seed=0):
        rng = np.random.RandomState(random_seed)
        self.d = embed_size
        self.scale = 1.0 / np.sqrt(self.d)

        self.W_qkv = rng.randn(self.d, 3 * self.d) * 0.1

        self.alpha_1 = np.ones(self.d)
        self.beta_1 = np.zeros(self.d)

        self.W_1 = rng.randn(self.d, 4 * self.d) * 0.1
        self.b_1 = np.zeros(4 * self.d)
        self.W_2 = rng.randn(4 * self.d, self.d) * 0.1
        self.b_2 = np.zeros(self.d)

        self.alpha_2 = np.ones(self.d)
        self.beta_2 = np.zeros(self.d)

        self.cache = {}
        self.grads = {}

    def forward(self, Input):
        ln_1, carry_1 = layernorm_forward(Input, self.alpha_1, self.beta_1)
        Att, acache = attention_forward(ln_1, self.W_qkv, self.scale)
        X_1 = Input + Att

        ln_2, carry_2 = layernorm_forward(X_1, self.alpha_2, self.beta_2)
        z = ln_2 @ self.W_1 + self.b_1
        relu = np.maximum(0, z)
        f = relu @ self.W_2 + self.b_2
        Y = X_1 + f

        self.cache = {
            "ln_1": ln_1,
            "carry_1": carry_1,
            "acache": acache,
            "ln_2": ln_2,
            "carry_2": carry_2,
            "z": z,
            "relu": relu,
        }
        return Y

    def backward(self, grad):
        c = self.cache

        dW_2 = c["relu"].T @ grad
        db_2 = grad.sum(axis=0)
        g = (grad @ self.W_2.T) * (c["z"] > 0)
        db_1 = g.sum(axis=0)
        dW_1 = c["ln_2"].T @ g
        h = g @ self.W_1.T
        dLn_2, dalpha_2, dbeta_2 = layernorm_backward(h, c["carry_2"])

        dX_1 = grad + dLn_2

        delta, dW_qkv = attention_backward(dX_1, c["acache"], self.W_qkv, self.scale)
        dLn_1, dalpha_1, dbeta_1 = layernorm_backward(delta, c["carry_1"])

        dX = dX_1 + dLn_1

        self.grads = {
            "W_1": dW_1,
            "W_2": dW_2,
            "b_1": db_1,
            "b_2": db_2,
            "alpha_1": dalpha_1,
            "beta_1": dbeta_1,
            "alpha_2": dalpha_2,
            "beta_2": dbeta_2,
            "W_qkv": dW_qkv,
        }
        return dX

    def update_params(self, learning_rate):
        for name, dval in self.grads.items():
            param = getattr(self, name)
            param -= learning_rate * dval


class TransformerDecoderLayer:
    def __init__(self, embed_size: int, random_seed=0):
        rng = np.random.RandomState(random_seed)
        self.d = embed_size
        self.scale = 1.0 / np.sqrt(self.d)

        # столбцы [0:d] -> Q, [d:2d] -> K, [2d:3d] -> V
        self.W_qkv_1 = rng.randn(self.d, 3 * self.d) * 0.1
        self.W_qkv_2 = rng.randn(self.d, 3 * self.d) * 0.1

        self.alpha_1 = np.ones(self.d)
        self.beta_1 = np.zeros(self.d)

        self.alpha_2 = np.ones(self.d)
        self.beta_2 = np.zeros(self.d)

        self.alpha_3 = np.ones(self.d)
        self.beta_3 = np.zeros(self.d)

        self.W_1 = rng.randn(self.d, 4 * self.d) * 0.1
        self.b_1 = np.zeros(4 * self.d)
        self.W_2 = rng.randn(4 * self.d, self.d) * 0.1
        self.b_2 = np.zeros(self.d)

        self._mask_cache = (
            {}
        )  # L -> mask, чтобы не пересчитывать треугольник на каждый forward
        self.cache = {}
        self.grads = {}

    def _get_mask(self, L):
        if L not in self._mask_cache:
            self._mask_cache[L] = np.triu(np.full((L, L), -np.inf), k=1)
        return self._mask_cache[L]

    def forward(self, Input):
        L = Input.shape[0]
        mask = self._get_mask(L)

        ln_1, carry_1 = layernorm_forward(Input, self.alpha_1, self.beta_1)
        Att1, acache_1 = attention_forward(ln_1, self.W_qkv_1, self.scale, mask)
        X_1 = Input + Att1

        ln_2, carry_2 = layernorm_forward(X_1, self.alpha_2, self.beta_2)
        Att2, acache_2 = attention_forward(ln_2, self.W_qkv_2, self.scale)
        X_2 = X_1 + Att2

        ln_3, carry_3 = layernorm_forward(X_2, self.alpha_3, self.beta_3)
        z = ln_3 @ self.W_1 + self.b_1
        relu = np.maximum(0, z)
        f = relu @ self.W_2 + self.b_2
        Y = X_2 + f

        self.cache = {
            "ln_1": ln_1,
            "carry_1": carry_1,
            "acache_1": acache_1,
            "ln_2": ln_2,
            "carry_2": carry_2,
            "acache_2": acache_2,
            "ln_3": ln_3,
            "carry_3": carry_3,
            "z": z,
            "relu": relu,
        }
        return Y

    def backward(self, grad):
        c = self.cache

        dW_2 = c["relu"].T @ grad
        db_2 = grad.sum(axis=0)
        g = (grad @ self.W_2.T) * (c["z"] > 0)
        db_1 = g.sum(axis=0)
        dW_1 = c["ln_3"].T @ g
        h = g @ self.W_1.T
        dLn_3, dalpha_3, dbeta_3 = layernorm_backward(h, c["carry_3"])

        dX_2 = grad + dLn_3

        delta_2, dW_qkv_2 = attention_backward(
            dX_2, c["acache_2"], self.W_qkv_2, self.scale
        )
        dLn_2, dalpha_2, dbeta_2 = layernorm_backward(delta_2, c["carry_2"])

        dX_1 = dX_2 + dLn_2

        delta_1, dW_qkv_1 = attention_backward(
            dX_1, c["acache_1"], self.W_qkv_1, self.scale
        )
        dLn_1, dalpha_1, dbeta_1 = layernorm_backward(delta_1, c["carry_1"])

        dX = dX_1 + dLn_1

        self.grads = {
            "W_1": dW_1,
            "W_2": dW_2,
            "b_1": db_1,
            "b_2": db_2,
            "alpha_1": dalpha_1,
            "beta_1": dbeta_1,
            "alpha_2": dalpha_2,
            "beta_2": dbeta_2,
            "alpha_3": dalpha_3,
            "beta_3": dbeta_3,
            "W_qkv_1": dW_qkv_1,
            "W_qkv_2": dW_qkv_2,
        }
        return dX

    def update_params(self, learning_rate):
        for name, dval in self.grads.items():
            param = getattr(self, name)
            param -= learning_rate * dval


class LogitLayer:
    def __init__(self, embed_size, vocab_size, w_vocab=None, random_seed=0):
        rng = np.random.RandomState(random_seed)
        self.d = embed_size
        self.V = vocab_size
        if w_vocab is None:
            self.W_vocab = rng.randn(self.d, self.V) * 0.02
        else:
            self.W_vocab = w_vocab

        self.b_vocab = np.zeros(self.V)
        self.cache = {}
        self.grads = {}

    def forward(self, inp):
        logits = inp @ self.W_vocab + self.b_vocab

        self.cache = {"inp": inp}
        return logits

    def backward(self, dlogits):
        Y = self.cache["inp"]

        dW_vocab = Y.T @ dlogits
        db_vocab = dlogits.sum(axis=0)
        dY = dlogits @ self.W_vocab.T

        self.grads = {"W_vocab": dW_vocab, "b_vocab": db_vocab}
        return dY

    def update_params(self, learning_rate):
        for name, dval in self.grads.items():
            param = getattr(self, name)
            param -= learning_rate * dval


class LayerNormLayer:
    def __init__(self, embed_size, random_seed=0):
        rng = np.random.RandomState(random_seed)
        self.alpha = rng.randn(embed_size)
        self.beta = rng.randn(embed_size)
        self.cache = None
        self.grads = {}

    def forward(self, inp):
        res, self.cache = layernorm_forward(inp, self.alpha, self.beta)
        return res

    def backward(self, grad):
        dx, dalpha, dbeta = layernorm_backward(grad, self.cache)
        self.grads = {"alpha": dalpha, "beta": dbeta}
        return dx

    def update_params(self, learning_rate):
        for name, dval in self.grads.items():
            param = getattr(self, name)
            param -= learning_rate * dval


class EmbeddingLayer:
    def __init__(self, vocab_size: int, embedding_size: int, random_seed) -> None:
        rng = np.random.RandomState(random_seed)
        self.W_emb = rng.randn(vocab_size, embedding_size) * 0.02
        self.grads = {}
        self.cache = {}

    def forward(self, inp):
        self.cache["inp"] = inp
        return self.W_emb[inp]

    def backward(self, grad):
        inp = self.cache["inp"]
        dW_emb = np.zeros_like(self.W_emb)
        np.add.at(dW_emb, inp, grad)

        self.grads = {"W_emb": dW_emb}
        return None

    def update_params(self, learning_rate):
        self.W_emb -= learning_rate * self.grads["W_emb"]


class CrossEntropyLoss:
    def __init__(self):
        self.cache = {}

    def forward(self, logits, targets):
        L = logits.shape[0]

        # log-softmax для численной стабильности
        shifted = logits - logits.max(axis=-1, keepdims=True)
        log_sum_exp = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
        log_probs = shifted - log_sum_exp
        P = np.exp(log_probs)

        loss = -log_probs[np.arange(L), targets].mean()

        self.cache = {"P": P, "targets": targets, "L": L}
        return loss

    def backward(self):
        P, targets, L = self.cache["P"], self.cache["targets"], self.cache["L"]
        dlogits = P.copy()
        dlogits[np.arange(L), targets] -= 1.0
        dlogits /= L
        return dlogits


class Network:
    def __init__(self, layers: list[Any], loss: Any) -> None:
        self.layers = layers
        self.loss = loss

    def forward(self, inp):
        out = inp
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def result(self, inp, targets=None):
        pred = self.forward(inp)
        loss_val = self.loss.forward(pred, targets) if targets is not None else None
        return pred, loss_val

    def backward(self):
        gr = self.loss.backward()
        for i in range(len(self.layers) - 1, -1, -1):
            gr = self.layers[i].backward(gr)
        return gr

    def update_params(self, learning_rate):
        for layer in self.layers:
            layer.update_params(learning_rate)

    def train(self, dataset, tokenizer, learning_rate=1e-3, epochs=1, log_every=50):
        step = 0
        running_loss = 0.0
        for epoch in range(epochs):
            random.shuffle(dataset)
            for line in dataset:
                token_ids = tokenizer.tokenize(line) + [tokenizer.EOS_token]
                if len(token_ids) < 2:
                    continue
                inputs = np.array(token_ids[:-1])
                targets = np.array(token_ids[1:])

                _, loss_val = self.result(inputs, targets)
                self.backward()
                self.update_params(learning_rate)

                running_loss += loss_val
                step += 1
                if step % log_every == 0:
                    print(f"epoch {epoch} | step {step} | loss {running_loss/log_every:.4f}")
                    running_loss = 0.0


class ByteTokenizer:
    def __init__(self) -> None:
        self.special_tokens = ["<EOS>", "<PAD>"]
        self.vocab_size = 256

    def tokenize(self, text: str):
        return [int(i) for i in text.encode("utf-8")]

    def detokenize(self, token_arr: list[int]):
        return bytes(token_arr).decode("utf-8", errors="replace")

    @property
    def EOS_token(self):
        return 0

class BytePairTokenizer:
    def __init__(self) -> None:
        self.special_tokens = ["<EOS>", "<PAD>"]
        self.vocab:dict[bytes, int] = {b'<EOS>': 0, b'<PAD>': 1}

    def _prefill_vocab(self):
        for i in range(2, 256):
            self.vocab[i.to_bytes()] = i

    # TODO
    def learn(self, corpus: str):
        raise NotImplementedError()

    # TODO
    def save_to_file(self, filepath):
        raise NotImplementedError()
    
    # TODO
    def load_from_file(self, filepath):
        raise NotImplementedError()

    # TODO
    def tokenize(self, text: str):
        raise NotImplementedError()
        
    
    # TODO
    def detokenize(self, token_arr: list[int]):
        raise NotImplementedError()

    @property
    def EOS_token(self):
        return 0
    
    @property
    def vocab_size(self):
        return len(self.vocab)
    


if __name__ == "__main__":

    tokenizer = ByteTokenizer()
    # tokenizer.load_from_file("tokens.json")

    EMBED_SIZE = 64
    VOCAB_SIZE = tokenizer.vocab_size

    embedding_layer = EmbeddingLayer(VOCAB_SIZE, EMBED_SIZE, 22)

    network = Network(
        [
            embedding_layer,
            TransformerDecoderLayer(EMBED_SIZE, 1),
            TransformerDecoderLayer(EMBED_SIZE, 2),
            TransformerDecoderLayer(EMBED_SIZE, 3),
            LayerNormLayer(EMBED_SIZE, 8),
            LogitLayer(
                EMBED_SIZE, VOCAB_SIZE, w_vocab=embedding_layer.W_emb.T, random_seed=4
            ),
        ],
        loss=CrossEntropyLoss(),
    )

    text = input()
    token_ids = tokenizer.tokenize(text)
    generated = list(token_ids)

    def predict_next_token(network, token_ids):
        logits = network.result(token_ids)  # logits: (L, vocab_size)
        next_logits = logits[-1]
        return int(np.argmax(next_logits))

    MAX_LEN = 100
    while True:
        next_token = predict_next_token(network, generated)
        if next_token == tokenizer.EOS_token or len(generated) >= MAX_LEN:
            break
        generated.append(next_token)

    print(tokenizer.detokenize(generated))
