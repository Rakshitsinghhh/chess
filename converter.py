import pandas as pd
import chess
import chess.engine

STOCKFISH_PATH = "/usr/games/stockfish"  # change if needed
ENGINE_DEPTH = 12

# ---------- helper functions ----------

def get_eval(engine, board):
    info = engine.analyse(board, chess.engine.Limit(depth=ENGINE_DEPTH))
    score = info["score"].white().score(mate_score=10000)
    best_move = info["pv"][0].uci()
    return score, best_move


def classify_move(eval_loss):
    if eval_loss < 0.2:
        return "best"
    elif eval_loss < 0.5:
        return "inaccuracy"
    elif eval_loss < 1.5:
        return "mistake"
    else:
        return "blunder"


# ---------- main pipeline ----------

def label_chess_dataset(input_csv, output_csv, max_games=None):
    df = pd.read_csv(input_csv)

    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)

    labeled_rows = []

    for idx, row in df.iterrows():
        if max_games and idx >= max_games:
            break

        game_id = row["id"]
        moves_str = row["moves"]

        if pd.isna(moves_str):
            continue

        board = chess.Board()
        moves = moves_str.split()

        for move_number, san in enumerate(moves, start=1):
            try:
                fen_before = board.fen()

                eval_before, engine_best = get_eval(engine, board)

                human_move = board.parse_san(san)
                board.push(human_move)

                eval_after, _ = get_eval(engine, board)

                eval_loss = abs(eval_before - eval_after)
                label = classify_move(eval_loss)

                labeled_rows.append({
                    "game_id": game_id,
                    "move_number": move_number,
                    "fen": fen_before,
                    "human_move": human_move.uci(),
                    "engine_best": engine_best,
                    "eval_before": eval_before,
                    "eval_after": eval_after,
                    "eval_loss": eval_loss,
                    "label": label,
                    "white_rating": row["white_rating"],
                    "black_rating": row["black_rating"],
                    "winner": row["winner"],
                    "opening": row["opening_name"],
                })

            except Exception as e:
                # illegal SAN, corrupted move, etc.
                break

    engine.quit()

    out_df = pd.DataFrame(labeled_rows)
    out_df.to_csv(output_csv, index=False)

    print(f"Saved {len(out_df)} labeled moves to {output_csv}")


# ---------- run ----------

label_chess_dataset(
    input_csv="games.csv",
    output_csv="labeled_chess_moves.csv",
    # max_games=100  # start small
)
