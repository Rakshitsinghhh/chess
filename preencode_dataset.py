import os
import pandas as pd
import torch
import chess
from tqdm import tqdm

# =========================
# CONFIG
# =========================

INPUT_CSV = "labeled_chess_moves.csv"
OUT_DIR = "encoded_data"

SHARD_SIZE = 10_000        # samples per shard
CSV_CHUNK_SIZE = 50_000   # rows per pandas chunk

TEST_MODE = False          # 🔁 CHANGE THIS
TEST_ROWS = 10            # used only if TEST_MODE = True

# =========================
# Board → Tensor
# =========================

PIECE_PLANES = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
    chess.KING: 5,
}

def board_to_tensor(fen: str) -> torch.Tensor:
    board = chess.Board(fen)
    tensor = torch.zeros((20, 8, 8), dtype=torch.float32)

    for square, piece in board.piece_map().items():
        row = 7 - chess.square_rank(square)
        col = chess.square_file(square)
        base = 0 if piece.color == chess.WHITE else 6
        plane = base + PIECE_PLANES[piece.piece_type]
        tensor[plane, row, col] = 1.0

    tensor[12, :, :] = 1.0 if board.turn == chess.WHITE else 0.0
    tensor[13, :, :] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
    tensor[14, :, :] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
    tensor[15, :, :] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
    tensor[16, :, :] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0

    tensor[17, :, :] = min(board.fullmove_number / 100.0, 1.0)
    tensor[18, :, :] = min(board.halfmove_clock / 100.0, 1.0)
    tensor[19, :, :] = 0.0

    return tensor


# =========================
# Label encoding
# =========================

LABEL_MAP = {
    "best": 0,
    "inaccuracy": 1,
    "mistake": 2,
    "blunder": 3,
}


# =========================
# Shard saving
# =========================

def save_shard(shard_idx, boards, values, qualities, engine_moves):
    path = os.path.join(OUT_DIR, f"shard_{shard_idx:03d}.pt")
    torch.save({
        "boards": torch.stack(boards),
        "value": torch.tensor(values, dtype=torch.float32),
        "quality": torch.tensor(qualities, dtype=torch.long),
        "engine_best": engine_moves,   # still strings for now
    }, path)
    print(f"\n[✓] Saved {path} ({len(boards)} samples)")


# =========================
# Main pipeline
# =========================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    shard_idx = 0
    boards, values, qualities, engine_moves = [], [], [], []
    total_processed = 0

    # Count total rows for progress bar (fast, no load)
    total_rows = sum(1 for _ in open(INPUT_CSV)) - 1  # minus header

    if TEST_MODE:
        total_rows = min(TEST_ROWS, total_rows)
        print(f"🧪 TEST MODE: processing only {total_rows} rows\n")
    else:
        print(f"🚀 FULL MODE: processing {total_rows} rows\n")

    pbar = tqdm(total=total_rows, desc="Encoding moves", unit="rows")

    for chunk in pd.read_csv(INPUT_CSV, chunksize=CSV_CHUNK_SIZE):
        for _, row in chunk.iterrows():

            if TEST_MODE and total_processed >= TEST_ROWS:
                pbar.close()
                print("\n🧪 Test run completed.")
                break

            try:
                board_tensor = board_to_tensor(row["fen"])

                value = max(min(row["eval_after"] / 10.0, 1.0), -1.0)
                quality = LABEL_MAP[row["label"]]
                engine_best = row["engine_best"]

                boards.append(board_tensor)
                values.append(value)
                qualities.append(quality)
                engine_moves.append(engine_best)

                total_processed += 1
                pbar.update(1)

                if len(boards) >= SHARD_SIZE:
                    save_shard(shard_idx, boards, values, qualities, engine_moves)
                    shard_idx += 1
                    boards, values, qualities, engine_moves = [], [], [], []

            except Exception:
                # skip bad rows safely
                pbar.update(1)
                continue

    # Save remaining samples
    if boards:
        save_shard(shard_idx, boards, values, qualities, engine_moves)

    pbar.close()
    print(f"\n✅ Done. Total encoded samples: {total_processed}")


if __name__ == "__main__":
    main()