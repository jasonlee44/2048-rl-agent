import gymnasium as gym
import numpy as np

class GameEnv:
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3
    def __init__(self, render_mode=None):
        self.env = gym.make("gymnasium_2048:gymnasium_2048/TwentyFortyEight-v0", render_mode=render_mode)
        self.observation = None
        self.info = None
        self.score = 0
        self.state_size = int(np.prod(self.env.observation_space.shape))
        self.action_size = int(self.env.action_space.n)

    @staticmethod
    def preprocess_state(observation):
        # flatten observation from (4,4,16) to (256,)
        return observation.flatten().astype(np.float32)

    def reset(self, seed=None):
        self.observation, self.info = self.env.reset(seed=seed)
        self.score = 0

        state = self.preprocess_state(self.observation)

        return state, self.info

    def step(self, action):
        # 0 - up    1 - right   2 - down    3 left
        self.observation, reward, terminated, truncated, self.info = (self.env.step(action))
        self.score = self.info["total_score"]
        state = self.preprocess_state(self.observation)

        return state, reward, terminated, truncated, self.info

    def decode_board(self):
        board = self.info["board"].astype(np.int64)

        return np.where(board == 0, 0, 2 ** board)
    
    def get_highest_tile(self):
        exponent = int(self.info["max"])

        return 2 ** exponent if exponent > 0 else 0

    @staticmethod
    def can_move_left(board):
        for row in board:
            tiles = row[row != 0]

            # check if tiles can slide left
            if not np.array_equal(row[:len(tiles)], tiles):
                return True

            # check if adjacent tiles can merge
            if np.any(tiles[:-1] == tiles[1:]):
                return True

        return False

    def get_valid_actions(self):
    # transforms board so every direction is checked using can_move_left()

        board = self.info["board"]
        valid_actions = []

        if self.can_move_left(board.T):
            valid_actions.append(self.UP)

        if self.can_move_left(np.fliplr(board)):
            valid_actions.append(self.RIGHT)

        if self.can_move_left(np.fliplr(board.T)):
            valid_actions.append(self.DOWN)

        if self.can_move_left(board):
            valid_actions.append(self.LEFT)

        return valid_actions

    def get_action_mask(self):
    # converts the valid action list into boolean numpy array

        mask = np.zeros(self.action_size, dtype=bool)
        mask[self.get_valid_actions()] = True

        return mask

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()

if __name__ == "__main__":
    game = GameEnv()
    state, info = game.reset(seed=42)

    print("Initial board:")
    print(game.decode_board())

    print("State size:", game.state_size)
    print("Action size:", game.action_size)
    print("State shape:", state.shape)
    print("Highest tile:", game.get_highest_tile())
    print("Valid actions:", game.get_valid_actions())
    print("Action mask:", game.get_action_mask())

    state, reward, terminated, truncated, info = game.step(GameEnv.UP)

    print("\nBoard after moving up:")
    print(game.decode_board())

    print("Reward:", reward)
    print("Score:", game.score)
    print("Highest tile:", game.get_highest_tile())
    print("Valid actions:", game.get_valid_actions())
    print("Action mask:", game.get_action_mask())
    print("Terminated:", terminated)
    print("Truncated:", truncated)

    game.close()