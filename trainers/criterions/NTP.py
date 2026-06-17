import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["NTPLoss"]


class NTPLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, labels: torch.Tensor):
        """
        logits: [batch_size, seq_len, vocab_size]
        labels: [batch_size, seq_len]
        """
        logits, labels = logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1)
        loss = self.criterion(logits, labels)
        return loss


# #
# class CrossEntropyFunction(F)

# def forward(self, logits: torch.Tensor, labels: torch.Tensor):
#     """
#     logits: [batch_size, seq_len, vocab_size]
#     labels: [batch_size, seq_len]
#     """
#     if torch.distributed.get_rank() == 0:
#         print("before logit reshape: ", torch.cuda.memory_allocated() /1024**3)
#     logits, labels = logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1)
#     if torch.distributed.get_rank() == 0:
#         print("after logit reshape: ", torch.cuda.memory_allocated() /1024**3)
#     loss=  self.criterion(logits, labels)
#     if torch.distributed.get_rank() == 0:
#         print("after criterion: ", torch.cuda.memory_allocated() /1024**3)
#     return loss
