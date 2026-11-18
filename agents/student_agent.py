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
        # Leave a 0.2-second safety margin before the move time limit
        self.deadline = time.perf_counter() + STEP_TIME_LIMIT - 0.2

        # Get all legal moves. The framework calls step only when one exists
        moves = get_valid_moves(board, reserves, player)

        # Keep a legal fallback in case the first search runs out of time
        best_move = moves[0]
        depth = 1

        # Iterative deepening: search one level deeper each time
        while time.perf_counter() < self.deadline:
            try:
                # Search at this depth, trying the previous best move first
                # Search helpers must check self.deadline and raise OutOfTime
                candidate, score = self.search(board, reserves, player, opponent, moves, depth, best_move)
            except TimeoutError:
                # Keep the result from the last fully completed search
                break

            # Update the best move only after the search finishes successfully
            best_move = candidate
            depth += 1

        # Return the best completed result, or the fallback if none completed
        return best_move
    
    def search(self, board, reserves, player, opponent, valid_moves, depth, best_move):
        """ Iteratively searches the root.
            Tries the best prev move first. 
            Runs min max search with alpha/beta pruning.
        """

        # For step function
        if time.perf_counter() >= self.deadline:
            raise TimeoutError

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
        # add TimeOut Exception if time.perf_counter() > our STEP_TIME_LIMIT - margin
        # For step function
        if time.perf_counter() >= self.deadline:
            raise TimeoutError
        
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