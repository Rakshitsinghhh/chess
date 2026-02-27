import os
import pandas as pd
import torch
import chess
from tqdm import tqdm
from policy_encoding import move_to_policy_index
from preencode_dataset import board_to_tensor, LABEL_MAP

# =========================
# CONFIG
# =========================

INPUT_CSV = "labeled_chess_moves.csv"
OUT_DIR = "encoded_data_final"

SHARD_SIZE = 10_000
CSV_CHUNK_SIZE = 10

os.makedirs(OUT_DIR, exist_ok=True)

# =========================
# Shard saving
# =========================

def save_shard(idx, boards, policy, value, quality, legal_masks):
    path = os.path.join(OUT_DIR, f"shard_{idx:03d}.pt")
    torch.save({
        "boards": torch.stack(boards),
        "policy": torch.tensor(policy, dtype=torch.long),
        "value": torch.tensor(value, dtype=torch.float32),
        "quality": torch.tensor(quality, dtype=torch.long),
        "legal_mask": torch.stack(legal_masks),
    }, path)
    print(f"[✓] Saved {path} ({len(boards)} samples)")


# =========================
# Main pipeline
# =========================

def main():
    shard_idx = 0
    boards, policy, value, quality, legal_masks = [], [], [], [], []
    total = 0

    total_rows = sum(1 for _ in open(INPUT_CSV)) - 1
    pbar = tqdm(total=total_rows, desc="Generating legal masks", unit="rows")

    for chunk in pd.read_csv(INPUT_CSV, chunksize=CSV_CHUNK_SIZE):
        for _, row in chunk.iterrows():
            try:
                board = chess.Board(row["fen"])

                # --- board tensor ---
                boards.append(board_to_tensor(row["fen"]))

                # --- policy target ---
                best_move = chess.Move.from_uci(row["engine_best"])
                policy.append(move_to_policy_index(best_move))

                # --- value ---
                v = max(min(row["eval_after"] / 10.0, 1.0), -1.0)
                value.append(v)

                # --- quality ---
                quality.append(LABEL_MAP[row["label"]])

                # --- legal mask ---
                mask = torch.zeros(4672, dtype=torch.bool)
                for move in board.legal_moves:
                    idx = move_to_policy_index(move)
                    mask[idx] = True
                legal_masks.append(mask)

                total += 1
                pbar.update(1)

                if len(boards) >= SHARD_SIZE:
                    save_shard(shard_idx, boards, policy, value, quality, legal_masks)
                    shard_idx += 1
                    boards, policy, value, quality, legal_masks = [], [], [], [], []

            except Exception:
                pbar.update(1)
                continue

    if boards:
        save_shard(shard_idx, boards, policy, value, quality, legal_masks)

    pbar.close()
    print(f"\n✅ Done. Total processed samples: {total}")


if __name__ == "__main__":
    main()