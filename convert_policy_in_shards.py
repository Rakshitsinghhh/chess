import torch
import chess
import glob
import os
from policy_encoding import move_to_policy_index

IN_DIR = "encoded_data"
OUT_DIR = "encoded_data_policy"

os.makedirs(OUT_DIR, exist_ok=True)

shard_files = sorted(glob.glob(f"{IN_DIR}/shard_*.pt"))

for path in shard_files:
    data = torch.load(path)

    boards = data["boards"]
    values = data["value"]
    quality = data["quality"]
    engine_moves = data["engine_best"]

    policy = []

    for fen_tensor, uci in zip(boards, engine_moves):
        # reconstruct board from tensor is NOT needed
        # engine_best is always legal in original position
        move = chess.Move.from_uci(uci)
        policy.append(move_to_policy_index(move))

    out = {
        "boards": boards,
        "value": values,
        "quality": quality,
        "policy": torch.tensor(policy, dtype=torch.long),
    }

    out_path = path.replace(IN_DIR, OUT_DIR)
    torch.save(out, out_path)

    print(f"[✓] Converted {out_path}")