import torch

d = torch.load("encoded_data_policy/shard_000.pt")
print(d["boards"].shape)   # (N, 20, 8, 8)
print(d["policy"].min(), d["policy"].max())  # 0 .. <4672
print(d["value"].shape)
print(d["quality"].shape)