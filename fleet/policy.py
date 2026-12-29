"""NumPy inference for Unitree's G1 policy (LSTM 47->64, then 64->32->12).
Reads the weights straight from the TorchScript file, so PyTorch is not needed."""
import collections
import pickle
import zipfile

import numpy as np


class _Module:
    def __setstate__(self, state):
        self.__dict__.update(state)


def _tensor(storage, offset, shape, stride, *_):
    n = int(np.prod(shape))
    return storage[offset:offset + n].reshape(shape).copy()


def _load(path) -> "_Module":
    with zipfile.ZipFile(path) as z:
        root = z.namelist()[0].split("/")[0]

        class Reader(pickle.Unpickler):
            def find_class(self, module, name):
                # Only these names are allowed, so the file cannot run code.
                if module.startswith("__torch__"):
                    return _Module
                if (module, name) == ("torch.jit._pickle", "restore_type_tag"):
                    return lambda obj, _type: obj
                if (module, name) == ("torch.jit._pickle", "build_tensorlist"):
                    return list
                if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return _tensor
                if (module, name) == ("torch", "FloatStorage"):
                    return np.float32
                if (module, name) == ("collections", "OrderedDict"):
                    return collections.OrderedDict
                raise pickle.UnpicklingError(f"unexpected object {module}.{name}")

            def persistent_load(self, pid):
                return np.frombuffer(z.read(f"{root}/data/{pid[2]}"), np.float32)

        with z.open(f"{root}/data.pkl") as f:
            return Reader(f).load()


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class G1Policy:
    def __init__(self, path):
        net = _load(path)
        self.lstm = net.memory
        self.l1, self.l2 = getattr(net.actor, "0"), getattr(net.actor, "2")
        self.reset()

    def reset(self):
        self.h = np.zeros(64, np.float32)
        self.c = np.zeros(64, np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        m = self.lstm
        z = m.weight_ih_l0 @ obs + m.bias_ih_l0 + m.weight_hh_l0 @ self.h + m.bias_hh_l0
        i, f, g, o = np.split(z, 4)
        self.c = _sigmoid(f) * self.c + _sigmoid(i) * np.tanh(g)
        self.h = _sigmoid(o) * np.tanh(self.c)
        x = self.l1.weight @ self.h + self.l1.bias
        x = np.where(x > 0, x, np.expm1(x))                  # ELU
        return self.l2.weight @ x + self.l2.bias
