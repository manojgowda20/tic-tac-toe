from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import os
import sys
import random

# Setting recursion limit high is a safeguard.
sys.setrecursionlimit(50000) 

app = Flask(__name__)
CORS(app)

# Constants
X = -1  # AI Player (Agent's Symbol)
O = 1   # Human Player
TOTAL_STATES = 3 ** 9 # 19683

V_TABLE_FILENAME = 'v_table.npy'

class Agent:
    """Agent that uses a pre-calculated state-value function (V) to make moves."""
    def __init__(self, symbol):
        self.symbol = symbol
        self.V = None
        self.env = Environment()

    def best_move(self, current_board, difficulty):
        """Chooses a move based on the specified difficulty."""
        temp_env = Environment(board=current_board)
        possible_moves = temp_env.empty_moves()

        if not possible_moves:
            return None # No moves left

        if difficulty == 'easy':
            # --- Easy Mode: Choose a random move ---
            move = random.choice(possible_moves)
            print(f"DIAGNOSTIC: AI (Easy) selected move {move}")
            return move

        else: # 'hard' or any other difficulty defaults to optimal
            # --- Hard Mode: Use the optimal V-table ---
            best_value = -float('inf')
            best_move = None
            
            for i, j in possible_moves:
                temp_env.board[i][j] = self.symbol
                state_key = temp_env.state()
                temp_env.board[i][j] = 0  # Undo the move

                move_value = self.V[state_key] 

                if move_value > best_value:
                    best_value = move_value
                    best_move = (i, j)
            
            print(f"DIAGNOSTIC: AI (Hard) selected move {best_move} with value {best_value}")
            return best_move


class Environment:
    """Represents the Tic-Tac-Toe game environment."""
    def __init__(self, board=None):
        if board is None:
            self.board = np.zeros((3, 3), dtype=int)
        else:
            self.board = np.array(board, dtype=int)
            
        self.x = X
        self.o = O
        self.max_states = TOTAL_STATES

    def empty_moves(self):
        return [(i, j) for i in range(3) for j in range(3) if self.board[i][j] == 0]

    def state(self):
        """Converts the board to a single integer state representation (base-3)."""
        s = 0
        p = 0
        for i in range(3):
            for j in range(3):
                v = 0
                if self.board[i][j] == self.x: v = 1
                if self.board[i][j] == self.o: v = 2
                s += (3 ** p) * v
                p += 1
        return s
    
    def game_over(self):
        for p in [self.x, self.o]:
            for i in range(3):
                if self.board[i].sum() == p * 3 or self.board[:, i].sum() == p * 3:
                    return p, True
            if self.board.trace() == p * 3 or np.fliplr(self.board).trace() == p * 3:
                return p, True
        
        if not (self.board == 0).any():
            return 0, True
        return None, False

# --- V-Table Calculation Functions (Unmodified) ---

def initialize_V_table(triples):
    V = np.zeros(TOTAL_STATES)
    for s, winner, ended in triples:
        if ended:
            V[s] = 1 if winner == X else 0
        else:
            V[s] = 0.5 
    return V

def generate_all_states_iterative():
    """Generates all 3^9 board states using an iterative method to ensure stability."""
    all_triples = []
    stack = [((0,) * 9, 0)] 
    
    while stack:
        board_tuple, idx = stack.pop()
        board_list = list(board_tuple)
        
        for val in [0, X, O]:
            if idx < 9:
                board_list[idx] = val
                new_board_tuple = tuple(board_list)
                
                if idx < 8:
                    stack.append((new_board_tuple, idx + 1))
                else:
                    board_3x3 = np.array(new_board_tuple).reshape((3, 3))
                    temp_env = Environment(board=board_3x3)
                    
                    state_key = temp_env.state()
                    winner, ended = temp_env.game_over()
                    
                    all_triples.append((state_key, winner, ended))
    return all_triples


# --- Global AI Initialization (Self-Checking) ---
ai_agent = Agent(symbol=X)

# Load or Calculate V-table
if os.path.exists(V_TABLE_FILENAME):
    print(f"--- Loading V-table from {V_TABLE_FILENAME} ---")
    try:
        ai_agent.V = np.load(V_TABLE_FILENAME)
        print("--- AI Initialization Complete. V-table loaded instantly. ---")
    except Exception as e:
        print(f"ERROR loading V-table: {e}. Recalculating...")
        os.remove(V_TABLE_FILENAME) 
        pass
        
if not os.path.exists(V_TABLE_FILENAME):
    print("--- V-table file not found. Starting NON-RECURSIVE calculation (5-15 seconds)... ---")
    try:
        all_states = generate_all_states_iterative() 
        V_table = initialize_V_table(all_states)
        np.save(V_TABLE_FILENAME, V_table)
        ai_agent.V = V_table
        print("--- AI Calculation and Initialization Complete. V-table saved. ---")
    except Exception as e:
        print(f"FATAL ERROR during V-table calculation: {e}")
        sys.exit(1)


# --- Flask Routes ---

@app.route("/move", methods=["POST"])
def move():
    """Receives board and difficulty, calculates move, and returns updated board."""
    data = request.json
    client_board = data.get("board")
    difficulty = data.get("difficulty", "hard") # Default to hard if not specified
    
    if not client_board:
        return jsonify({"error": "No board provided"}), 400
    
    print(f"\n--- RECEIVED MOVE from Client (O). Difficulty: {difficulty} ---")

    ai_move = ai_agent.best_move(client_board, difficulty)
    
    updated_board = np.array(client_board, dtype=int)
    if ai_move:
        r, c = ai_move
        updated_board[r][c] = X
    else:
        print("DIAGNOSTIC: AI found no move to make.")
        
    return jsonify({"board": updated_board.tolist()})

@app.route("/reset", methods=["POST"])
def reset():
    return jsonify({"status": "reset"})

if __name__ == "__main__":
    app.run(debug=True)