# From: https://github.com/stepjam/YARR/blob/main/yarr/replay_buffer/wrappers/pytorch_replay_buffer.py

from threading import Lock, Thread

import os
import torch
import torch.distributed as dist
from torch.utils.data import IterableDataset, DataLoader

from abc import ABC, abstractmethod
from typing import Tuple, List, Any


class ReplayElement(object):
    def __init__(self, name, shape, type, is_observation=False):
        self.name = name
        self.shape = shape
        self.type = type
        self.is_observation = is_observation


class ReplayBuffer(ABC):

    def replay_capacity(self):
        pass

    def batch_size(self):
        pass

    def get_storage_signature(self) -> Tuple[List[ReplayElement],
                                             List[ReplayElement]]:
        pass

    def add(self, action, reward, terminal, timeout, **kwargs):
        pass

    def add_final(self, **kwargs):
        pass

    def is_empty(self):
        pass

    def is_full(self):
        pass

    def cursor(self):
        pass

    def set_cursor(self):
        pass

    def get_range(self, array, start_index, end_index):
        pass

    def get_range_stack(self, array, start_index, end_index, terminals=None):
        pass

    def get_terminal_stack(self, index):
        pass

    def is_valid_transition(self, index):
        pass

    def sample_index_batch(self, batch_size):
        pass

    def unpack_transition(self, transition_tensors, transition_type):
        pass

    def sample_transition_batch(self, batch_size=None, indices=None,
                                pack_in_dict=True):
        pass

    def get_transition_elements(self, batch_size=None):
        pass

    def shutdown(self):
        pass

    def using_disk(self):
        pass


class WrappedReplayBuffer(ABC):

    def __init__(self, replay_buffer: ReplayBuffer):
        """Initializes WrappedReplayBuffer.

        Raises:
          ValueError: If update_horizon is not positive.
          ValueError: If discount factor is not in [0, 1].
        """
        self._replay_buffer = replay_buffer

    @property
    def replay_buffer(self):
        return self._replay_buffer

    @abstractmethod
    def dataset(self) -> Any:
        pass


class PyTorchIterableReplayDataset(IterableDataset):

    def __init__(self, replay_buffer: ReplayBuffer, sample_mode, sample_distribution_mode = 'transition_uniform'):
        self._replay_buffer = replay_buffer
        self._sample_mode = sample_mode
        if self._sample_mode == 'enumerate':
            self._num_samples = self._replay_buffer.prepare_enumeration()
        self._sample_distribution_mode = sample_distribution_mode

    def _generator(self):
        while True:
            if self._sample_mode == 'random':
                yield self._replay_buffer.sample_transition_batch(pack_in_dict=True, distribution_mode = self._sample_distribution_mode)
            elif self._sample_mode == 'enumerate':
                yield self._replay_buffer.enumerate_next_transition_batch(pack_in_dict=True)

    def __iter__(self):
        return iter(self._generator())

    def __len__(self): # enumeration will throw away the last incomplete batch
        return self._num_samples // self._replay_buffer._batch_size


class PyTorchReplayBuffer(WrappedReplayBuffer):
    """Wrapper of OutOfGraphReplayBuffer with an in graph sampling mechanism.

    Usage:
      To add a transition:  call the add function.

      To sample a batch:    Construct operations that depend on any of the
                            tensors is the transition dictionary. Every sess.run
                            that requires any of these tensors will sample a new
                            transition.
      sample_mode: the mode to sample data, choose from ['random', 'enumerate']
    """

    def __init__(self, replay_buffer: ReplayBuffer, num_workers: int = 2, sample_mode = 'random', sample_distribution_mode = 'transition_uniform'):
        super(PyTorchReplayBuffer, self).__init__(replay_buffer)
        self._num_workers = num_workers
        self._sample_mode = sample_mode
        self._sample_distribution_mode = sample_distribution_mode

    def dataset(self) -> DataLoader:
        d = PyTorchIterableReplayDataset(self._replay_buffer, self._sample_mode, self._sample_distribution_mode)

        # Batch size None disables automatic batching
        return DataLoader(d, batch_size=None, pin_memory=True,
                          num_workers=self._num_workers)