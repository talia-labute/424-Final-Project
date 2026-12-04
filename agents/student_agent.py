"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, state_key)
from constants import *
import numpy as np
import time
import constants
from helpers import LINES

WIN_SCORE = 1000000 # increased from 10 000 to 1 000 000 since if eval came too close to 10k, search would not be able to differentiate between a real win and a good position on the board
LINE_WEIGHTS = (0, 1, 10, 100, 1000) # scoring weights used
PENALTY = 50 # penalty for choosing moves that result in previous boards (score the same) to break ties

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.pruning_moves = {} # remember the moves that caused pruning to let us search deeper the good moves
        self.calls = 0 # how many times we have called step() in a game
        self.seen_positions = set()

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        # Leave a 0.4-second safety margin before the move time limit
        self.deadline = time.perf_counter() + STEP_TIME_LIMIT - 0.4 # changed from 0.2 and 0.3s to stay well within the time limit

        # Using the README's definition of k-th ply, we obtain how many plys have already been played
        self.game_ply = 2 * self.calls + player - 1
        self.calls += 1

        # record the position of the board during the step
        self.seen_positions.add(state_key(board, reserves, player))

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
            # if search already returns a score, no need to search further
            if abs(score) >= WIN_SCORE - 100: # Subtracting 100 because max plies is 100
              break
            depth += 1

        # after the move, record the position of the board as well
        new_board, new_reserves = copy_state(board, reserves)
        execute_move(new_board, new_reserves, player, best_move)
        self.seen_positions.add(state_key(new_board, new_reserves, opponent))
            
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

        # set alpha and beta to -INF and INF to run the minimax algorithm and pruning
        alpha = -float("inf")
        beta = float("inf")
        
        # sorts the valid moves based on the history heuristic
        ordered  = sorted(valid_moves,key=lambda m: self.move_score(player, m), reverse=True)

        # starts by the best move from previous round, then adds sorted valid moves
        moves_in_order = [best_move]
        moves_in_order += [move for move in ordered if move != best_move]

        for move in moves_in_order:

            # copies the board and reserves to then execute the move on the copy itself
            board_copy, reserves_copy = copy_state(board, reserves)
            execute_move(board_copy, reserves_copy, player, move)
            winner = check_winner(board_copy, player)   # checks if the given board results already in a win

            # if winner is player (us), no need to apply minimax
            if winner == player:
                return move, WIN_SCORE # play a win immediatelly instead of searching further
            # if the opponent wins, no need to apply minimax
            elif winner == opponent:
                result = -WIN_SCORE
            # otherwise, no winner, must apply minimax
            else:
                result = self.minimax(board_copy, reserves_copy, player, opponent, depth - 1, alpha, beta, ply = 1, max_turn = False)
                
                # apply the penalty rule to discourage the agent from repeating a position and move already done before in the game
                if state_key(board_copy, reserves_copy, opponent) in self.seen_positions:
                    result -= PENALTY
                    
            # if the result is bigger than alpha, then alpha gets updated and we know that for a given ply, that is the best move
            if result > alpha:
                alpha = result
                best_move = move
        return best_move, alpha
   
    def move_score(self, turn, move): # returns a move's score if the move caused cut-offs, otherwise 0 if it never caused any
        return self.pruning_moves.get((turn,move), 0)
    
    def minimax(self, board, reserves, player, opponent, depth, alpha, beta, ply, max_turn):
        # in case our deadline exceeds the time allowed exception
        if time.perf_counter() >= self.deadline:
            raise TimeoutError
        
        # in case we explore a move that would happen after 100 plies
        if self.game_ply + ply >= MAX_PLIES:
            return 0 # the game ends in draw in that case and no more moves are possible or worth computing
        
        if depth == 0:
            return self.evaluate(board, reserves, player, opponent)
        
        # serves as a switch to either apply min or max given whose turn it is
        turn = player if max_turn else opponent

        # values that will be updated based on outcomes
        value = -float("inf") if max_turn else float("inf") 

        valid_moves = get_valid_moves(board, reserves, turn)
        
        # in case of no valid moves for a given player, return the opposite's score
        if not valid_moves:
            if max_turn:
                return -WIN_SCORE + ply
            else:
                return WIN_SCORE - ply

        # sorts valid moves based on the history heuristic         
        valid_moves.sort(key=lambda m: self.move_score(turn, m), reverse=True)

        for move in valid_moves:
            # copies the board and reserves to then execute the move on the copy
            board_copy, reserves_copy = copy_state(board, reserves)
            execute_move(board_copy, reserves_copy, turn, move)

            winner = check_winner(board_copy, turn) # also applies the uncovering rule

            # game is over, player wins, we're using a score instead of eval() so real win always beats a good-looking move
            if winner == player:
                score = WIN_SCORE - ply

            # game is over, opponent wins, we're using a score instead of eval() so real win always beats a good-looking move
            # we delay the loss (i.e. the agent chooses the move where loss comes later)
            elif winner == opponent:
                score = - WIN_SCORE + ply
            
            else:
                # game continutes, but for the opposite player
                score = self.minimax(board_copy, reserves_copy, player, opponent, depth - 1, alpha, beta, ply + 1, not max_turn)
            
            if max_turn:
                # the player's turn where the best score is kept that we can reach
                value = max(value, score)

                # pruning:  the opponent would not let the game get past, remaining moves cannot change the decision
                if value >= beta:
                    self.pruning_moves[(turn, move)] = self.pruning_moves.get((turn,move), 0) + depth # adds move's score into the pruning_moves dict each time it results in pruning
                    # adding depth as extra constant to the score -> pruning deeper branches save the most time and thus rise to the top of ordering faster
                    return value
                alpha = max (value, alpha)
            
            else:
                # the opponent's turn, where they pick the worst outcome for us
                value = min(value, score)
                
                # alpha cut-off
                if value <= alpha:
                    self.pruning_moves[(turn, move)] = self.pruning_moves.get((turn,move), 0) + depth # adds move's score into the pruning_moves each time it results in pruning
                    # adding depth as extra constant to the score -> pruning deeper branches save the most time and thus rise to the top of ordering faster
                    return value
                beta = min (value, beta)
        return value
    
    def evaluate(self, board, reserves, player, opponent):
        score = 0

        owners, sizes = top_view(board)
        
        #largest pieces each player can use to cover opponent pieces
        our_max, opponent_max = self.get_max_sizes(
            reserves, player, opponent, owners, sizes
        )

        #reserve score
        our_reserve = self.score_reserves(reserves, player)
        opponent_reserve = self.score_reserves(reserves, opponent)

        score += our_reserve - opponent_reserve

        # evaluating potential wining lines for both players
        for line in LINES[constants.WIN_LENGTH]:
            our_counts, opponent_counts = self.count_line(
                line, owners, sizes, player, opponent,
                our_max, opponent_max
            )
            score += self.score_line(our_counts) - self.score_line(opponent_counts)

        return score

    @staticmethod
    def count_line(line, owners, sizes, player, opponent,
                our_max, opponent_max):
        #count controlled, empty, coverable and blocked spaces for both players and total size of their pieces on the line

        ours = 0
        theirs = 0
        empty = 0

        our_cover = 0
        opponent_cover = 0

        our_blocked = 0
        opponent_blocked = 0

        our_size_sum = 0
        opponent_size_sum = 0

        for row, col in line:
            owner = owners[row, col]
            size = sizes[row, col]

            #line containing obstacle can't be completed
            if owner == OBSTACLE:
                return None, None

            if owner == EMPTY:
                empty += 1

            elif owner == player:
                ours += 1
                our_size_sum += size + 1

                # Our piece is an obstacle for the opponent
                if size < opponent_max:
                    opponent_cover += 1
                else:
                    opponent_blocked += 1

            elif owner == opponent:
                theirs += 1
                opponent_size_sum += size + 1

                # Opponent's piece is an obstacle for us
                if size < our_max:
                    our_cover += 1
                else:
                    our_blocked += 1

        our_counts = (ours, empty, our_cover, our_blocked, our_size_sum)
        opponent_counts = (theirs, empty, opponent_cover,
                        opponent_blocked, opponent_size_sum)

        return our_counts, opponent_counts

    @staticmethod
    def score_line(counts):
        #assignmen score based on how close player is able to complete a line
        if counts is None:
            return 0

        ours, empty, coverable, blocked, size_sum = counts

        #how many pieces we control

        base_score = LINE_WEIGHTS[ours]

        if ours == 0:
            return 0

        #size of pieces
        average_size = size_sum / ours if ours > 0 else 0
        stability = 1 + 0.5 * (average_size - 1) #rewards larger pieces with a bump (adjust as needed)

        #how difficult the line is to finish
        completion = (0.6 ** coverable) * (0.1 ** blocked)

        #useful positions bonus score
        positional_bonus = 1 * ours

        return base_score * stability * completion + positional_bonus
    
    @staticmethod
    def get_max_sizes(reserves, player, opponent, owners, sizes):
        #find largest piece each player has available either in reserve or on the board 
        our_max = -1
        opponent_max = -1

        #check in reserves
        for size in (LARGE, MEDIUM, SMALL):
            if our_max == -1 and reserves[player, size] > 0:
                our_max = size

            if opponent_max == -1 and reserves[opponent, size] > 0:
                opponent_max = size

        #check on board
        if constants.ALLOW_MOVES:
            for row in range(BOARD_SIZE):
                for col in range(BOARD_SIZE):
                    owner = owners[row, col]
                    size = int(sizes[row, col])

                    if owner == player and size > our_max:
                        our_max = size

                    elif owner == opponent and size > opponent_max:
                        opponent_max = size

        return our_max, opponent_max
    
    @staticmethod
    def score_reserves(reserves, player):
        score = 0

        score += 1 * reserves[player, SMALL]
        score += 2 * reserves[player, MEDIUM]
        score += 4 * reserves[player, LARGE]

        return score

    
    
