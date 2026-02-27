import torch
import glob
from torch.utils.data import Dataset

class ChessDataset(Dataset):
    def __init__(self, shard_dir, augment=False):
        self.shard_paths = sorted(glob.glob(f"{shard_dir}/shard_*.pt"))
        assert self.shard_paths, "No shards found"

        self.augment = augment
        self.shard_sizes = []
        self.cum_sizes = []

        total = 0
        for p in self.shard_paths:
            d = torch.load(p, map_location="cpu")
            size = d["boards"].shape[0]
            self.shard_sizes.append(size)
            total += size
            self.cum_sizes.append(total)
            del d  # 🔥 free memory

        self.total_size = total
        self._cache = None
        self._cache_idx = None

    def __len__(self):
        return self.total_size

    def _load_shard(self, shard_idx):
        if self._cache_idx != shard_idx:
            self._cache = torch.load(
                self.shard_paths[shard_idx],
                map_location="cpu"
            )
            self._cache_idx = shard_idx

    def __getitem__(self, idx):
        shard_idx = next(i for i, c in enumerate(self.cum_sizes) if idx < c)
        local_idx = idx if shard_idx == 0 else idx - self.cum_sizes[shard_idx - 1]

        self._load_shard(shard_idx)
        d = self._cache

        return (
            d["boards"][local_idx],
            d["policy"][local_idx],
            d["value"][local_idx],
            d["quality"][local_idx],
            d["legal_mask"][local_idx],
        )