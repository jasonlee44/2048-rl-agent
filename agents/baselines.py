import numpy as np
import random

class RandomAgent:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def select_action(self, state, valid_actions):
        if len(valid_actions) == 0:
            raise ValueError("No valid actions available")

        return self.rng.choice(valid_actions)

class HeuristicAgent:
    def __init__(self, empty_weight=10.0, merge_weight=1.0, corner_weight=5.0):
        self.empty_weight = empty_weight
        self.merge_weight = merge_weight
        self.corner_weight = corner_weight

    def select_action(self, state, valid_actions):
        if len(valid_actions) == 0:
            raise ValueError("No valid actions available")

        board = self.decode_state(state)

        best_action = None
        best_score = float("-inf")

        for action in valid_actions:
            next_board, reward = self.simulate_move(board, action)
            score = self.evaluate_board(next_board, reward)

            if score > best_score:
                best_score = score
                best_action = action

        return best_action

    @staticmethod
    def decode_state(state):
        observation = state.reshape(4, 4, 16)
        exponents = np.argmax(observation, axis=-1)

        return np.where(exponents == 0, 0, 2 ** exponents)

    @staticmethod
    def merge_left(board):
        new_board = np.zeros_like(board)
        reward = 0

        for i, row in enumerate(board):
            tiles = row[row != 0]
            merged = []
            j = 0

            while j < len(tiles):
                if j + 1 < len(tiles) and tiles[j] == tiles[j + 1]:
                    new_tile = int(tiles[j]) * 2
                    merged.append(new_tile)
                    reward += new_tile
                    j += 2
                else:
                    merged.append(tiles[j])
                    j += 1

            new_board[i, :len(merged)] = merged

        return new_board, reward

    def simulate_move(self, board, action):
        if action == 0:  # up
            result, reward = self.merge_left(board.T)
            return result.T, reward

        elif action == 1:  # right
            result, reward = self.merge_left(np.fliplr(board))
            return np.fliplr(result), reward

        elif action == 2:  # down
            result, reward = self.merge_left(np.fliplr(board.T))
            return np.fliplr(result).T, reward

        elif action == 3:  # left
            return self.merge_left(board)

        raise ValueError(f"Invalid action: {action}")

    def evaluate_board(self, board, reward):
        # heuristic 1: empty tiles - prefer board with more empty space
        empty_tiles = np.count_nonzero(board == 0)

        # heuristic 2: merge reward - prefer moves that combine tiles
        merge_score = np.log2(1 + reward)

        # heuristic 3: corner strategy - prefer keeping the largest tile in the corner
        max_tile = board.max()

        corners = [
            board[0, 0],
            board[0, -1],
            board[-1, 0],
            board[-1, -1]
        ]

        corner_score = int(max_tile > 0 and max_tile in corners)

        return (
            self.empty_weight * empty_tiles
            + self.merge_weight * merge_score
            + self.corner_weight * corner_score
        )
