"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        return random_move(board, reserves, player)
    
    def search(self, board, reserves, player, opponent, valid_moves, depth, best_move):
        """ Iteratively searches the root.
            Tries the best prev move first. 
            Runs min max search with alpha/beta pruning.
        """
        alpha = -float("inf")
        beta = float("inf")
        moves_in_order = [best_move]
        moves_in_order += [move for move in valid_moves if move != best_move]
        for move in moves_in_order:
            board_copy, reserves_copy = copy_state(board, reserves)
            execute_move(board_copy, reserves_copy, player, move)
            winner = check_winner(board_copy, player)
            if winner == player:
                result = None # winning score
            elif winner == opponent:
                result = None # - winning score
            else:
                result = self.minimax(board_copy, reserves_copy, player, opponent, depth - 1, alpha, beta, ply = 1, max_turn = True)
            if result > alpha:
                alpha = result
                best_move = move
        return best_move, alpha
    
    def minimax(self, board, reserves, player, opponent, depth, alpha, beta, ply, max_turn):
        # add OutOfTime Exception if time.perf_counter() > our STEP_TIME_LIMIT - margin
        if depth == 0:
            return self.evaluate(board, reserves, player, opponent)
        turn = player if max_turn else opponent
        value = -float("inf") if max_turn else float("inf")
        valid_moves = get_valid_moves(board, reserves, turn)
        for move in valid_moves:
            board_copy, reserves_copy = copy_state(board, reserves)
            execute_move(board_copy, reserves_copy, turn, move)
            winner = check_winner(board_copy, turn)
            if winner == player:
                score = None # winning score - ply
            elif winner == opponent:
                score = None # - winning score + ply for opponent
            else:
                score = self.minimax(board_copy, reserves_copy, player, opponent, depth - 1, alpha, beta, ply + 1, not max_turn)
            if max_turn:
                value = max(value, score)
                if value >= beta:
                    return value
                alpha = max (value, alpha)
            else:
                value = min(value, score)
                if value <= alpha:
                    return value
                beta = min (value, beta)
        return value
    
    def evaluate(self, board, reserves, player, opponent):
        """Return a numeric evaluation of the position from the perspective of 'player'.
        Higher numbers are better for 'player', lower numbers are better for 'opponent'.
        This is called by your search to evaluate leaf nodes.
        """