from chess_dataset import ChessDataset
from torch.utils.data import DataLoader

dataset = ChessDataset("encoded_data_final")

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0,   # IMPORTANT
)

batch = next(iter(loader))
boards, policy, value, quality, legal_mask = batch

print(boards.shape)
print(policy.shape)
print(value.shape)
print(quality.shape)
print(legal_mask.shape)