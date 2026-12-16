"""Deterministic Sa2VA-style video visits, flattened into expression samples."""

import hashlib
import json
from collections import defaultdict
import numpy as np
from torch.utils.data import Dataset


class VideoBalancedDataset(Dataset):
    def __init__(self, dataset, repeats, expressions_per_visit=5, seed=42):
        self.dataset = dataset
        self.seed = int(seed)
        self.k = int(expressions_per_visit)
        assert self.k > 0
        self.groups = []
        offset = 0
        for ds in dataset.datasets:
            name = ds.dataset_name
            r = int(repeats[name])
            assert r > 0 and hasattr(ds, "_samples"), "Use raw datasets with repeats=1"
            videos = defaultdict(list)
            for i, sample in enumerate(ds._samples):
                videos[str(sample["video_id"])].append((str(sample["exp_id"]), offset + i))
            for vid, entries in sorted(videos.items()):
                self.groups.append((name, vid, r, sorted(entries)))
            offset += len(ds)
        self.identity = hashlib.sha256(
            json.dumps([self.groups, self.seed, self.k], sort_keys=True).encode()
        ).hexdigest()
        self.set_epoch(0)

    def set_epoch(self, epoch):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(epoch)]))
        indices = []
        stats = {}
        for name, video, r, entries in self.groups:
            pool = [idx for _, idx in entries]
            drawn = rng.choice(pool, size=r * self.k, replace=True).tolist()
            indices.extend(drawn)
            st = stats.setdefault(name, dict(videos=0, expressions=0, visits=0, unique_sampled=0))
            st["videos"] += 1
            st["expressions"] += len(pool)
            st["visits"] += len(drawn)
            st["unique_sampled"] += len(set(drawn))
        self.indices = indices
        self.stats = stats

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]
