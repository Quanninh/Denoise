import os
import random
from typing import Optional, Tuple, Iterator
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

try:
    from .dataset_generator import DynamicMixingDataset
except (ImportError, ValueError):
    from code.DuoFilter_V5.data.dataset_generator import DynamicMixingDataset

# Default Hyperparameters & Paths
batch_size = 64
clean_dir = "/kaggle/input/datasets/quanninhhoang/dns-cleanspeech-dataset/train"
noise_dir = "/kaggle/input/datasets/quanninhhoang/dns-noise-dataset/train"
rir_dir = "/kaggle/input/datasets/quanninhhoang/dns-impulse-dataset/train"

val_clean_dir = "/kaggle/input/datasets/quanninhhoang/dns-cleanspeech-dataset/val"
val_noise_dir = "/kaggle/input/datasets/quanninhhoang/dns-noise-dataset/val"
val_rir_dir = "/kaggle/input/datasets/quanninhhoang/dns-impulse-dataset/val"


class VirtualEpochSampler(Sampler[int]):
    """
    Infinite ring-buffer sampler that decouples physical dataset size from epoch definition.
    Allows exact arbitrary virtual epoch sizes (e.g. 256,000 audio samples/epoch)
    while maintaining a continuous, non-repeating cursor across virtual epochs.
    """
    def __init__(self, data_source: Dataset, samples_per_virtual_epoch: int, shuffle: bool = True, seed: int = 42):
        super().__init__()
        self.data_source = data_source
        self.samples_per_virtual_epoch = samples_per_virtual_epoch
        self.num_physical_samples = len(data_source)
        self.shuffle = shuffle
        self._rng = random.Random(seed)
        # Persistent ring buffer state
        self._pool = list(range(self.num_physical_samples))
        if self.shuffle:
            self._rng.shuffle(self._pool)
        self._cursor = 0

    def __iter__(self) -> Iterator[int]:
        emitted = 0
        while emitted < self.samples_per_virtual_epoch:
            if self._cursor >= self.num_physical_samples:
                if self.shuffle:
                    self._rng.shuffle(self._pool)
                self._cursor = 0

            yield self._pool[self._cursor]
            self._cursor += 1
            emitted += 1

    def __len__(self) -> int:
        return self.samples_per_virtual_epoch

    def state_dict(self) -> dict:
        return {
            "pool": list(self._pool),
            "cursor": self._cursor,
            "rng_state": self._rng.getstate(),
            "num_physical_samples": self.num_physical_samples,
        }

    def load_state_dict(self, state: dict) -> None:
        if state.get("num_physical_samples") == self.num_physical_samples:
            self._pool = list(state["pool"])
            self._cursor = int(state["cursor"])
            self._rng.setstate(state["rng_state"])
        else:
            # Dataset size changed between runs; advance RNG to avoid repeating epoch 0
            self._rng.setstate(state["rng_state"])
            if self.shuffle:
                self._rng.shuffle(self._pool)
            self._cursor = 0


def worker_init_fn(worker_id: int):
    torch.set_num_threads(1)


def get_dataloaders(
    clean_dir: str = clean_dir,
    noise_dir: str = noise_dir,
    rir_dir: Optional[str] = rir_dir,
    val_clean_dir: str = val_clean_dir,
    val_noise_dir: str = val_noise_dir,
    val_rir_dir: Optional[str] = val_rir_dir,
    batch_size: int = batch_size,
    samples_per_virtual_epoch: Optional[int] = None,
    num_workers: int = 4,
    seed: int = 42
) -> Tuple[Optional[DataLoader], Optional[DataLoader]]:
    """Builds and returns training and validation DataLoaders if paths exist."""
    if not (os.path.exists(clean_dir) and os.path.exists(noise_dir)):
        print(f"Dataset path '{clean_dir}' or '{noise_dir}' not found on local disk.")
        return None, None

    train_dataset = DynamicMixingDataset(
        clean_dir=clean_dir,
        noise_dir=noise_dir,
        rir_dir=rir_dir
    )

    val_dataset = DynamicMixingDataset(
        clean_dir=val_clean_dir,
        noise_dir=val_noise_dir,
        rir_dir=val_rir_dir,
        flag=True
    )

    if samples_per_virtual_epoch is not None:
        train_sampler = VirtualEpochSampler(
            data_source=train_dataset,
            samples_per_virtual_epoch=samples_per_virtual_epoch,
            shuffle=True,
            seed=seed
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False,
            prefetch_factor=2 if num_workers > 0 else None,
            worker_init_fn=worker_init_fn
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False,
            prefetch_factor=2 if num_workers > 0 else None,
            worker_init_fn=worker_init_fn
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        worker_init_fn=worker_init_fn
    )

    return train_loader, val_loader
