import chess
import chess.engine

engine = chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish")

board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2")

result = engine.analyse(
    board,
    chess.engine.Limit(depth=15)
)

print(result["score"])
print(result["pv"][0])

engine.quit()

