
import numpy as np
import random
import matplotlib.pyplot as plt

# ==================================================
# STEP 1: USER INPUT
# ==================================================

print("===== RL-GEP SYMBOLIC REGRESSION =====")

X = np.array(
    list(map(float, input("Enter X values: ").split()))
)

Y = np.array(
    list(map(float, input("Enter Y values: ").split()))
)

if len(X) != len(Y) or len(X) < 5:
    raise ValueError("Enter equal numbers of X and Y values (minimum 5).")

if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
    raise ValueError("Only finite numeric values are allowed.")

POP_SIZE = int(input("Population size: "))
GENERATIONS = int(input("Number of generations: "))

if POP_SIZE < 4 or GENERATIONS < 1:
    raise ValueError("Population must be >= 4 and generations >= 1.")

random.seed(42)
np.random.seed(42)

# ==================================================
# STEP 2: TRAIN-TEST SPLIT (MANUAL)
# ==================================================

indices = np.random.permutation(len(X))

split = int(0.8 * len(X))

train_idx = indices[:split]
test_idx = indices[split:]

X_train = X[train_idx]
y_train = Y[train_idx]

X_test = X[test_idx]
y_test = Y[test_idx]

# ==================================================
# STEP 3: GEP PARAMETERS
# ==================================================

HEAD = 8
TAIL = HEAD + 1
LENGTH = HEAD + TAIL

FUNCTIONS = ['+', '-', '*', '/']
TERMINALS = ['x', '0', '1', '2', '3']

HEAD_SYMBOLS = FUNCTIONS + TERMINALS

MUTATION_RATES = [0.02, 0.08, 0.15, 0.25]

# ==================================================
# STEP 4: INITIALIZE POPULATION
# ==================================================

def create_chromosome():

    head = [
        random.choice(HEAD_SYMBOLS)
        for _ in range(HEAD)
    ]

    tail = [
        random.choice(TERMINALS)
        for _ in range(TAIL)
    ]

    return head + tail


def initialize_population():

    return [
        create_chromosome()
        for _ in range(POP_SIZE)
    ]


# ==================================================
# STEP 5: DECODE CHROMOSOME
# ==================================================

def decode(chromosome):

    pos = [0]

    def build():

        if pos[0] >= LENGTH:
            return '0'

        symbol = chromosome[pos[0]]
        pos[0] += 1

        if symbol in FUNCTIONS:

            return (
                symbol,
                build(),
                build()
            )

        return symbol

    return build()


# ==================================================
# STEP 6: EVALUATE EXPRESSION
# ==================================================

def evaluate(tree, x):

    if isinstance(tree, str):

        if tree == 'x':
            return x

        return np.full_like(x, float(tree), dtype=float)

    op, left, right = tree

    a = evaluate(left, x)
    b = evaluate(right, x)

    with np.errstate(all='ignore'):

        if op == '+':
            result = a + b

        elif op == '-':
            result = a - b

        elif op == '*':
            result = a * b

        else:
            result = np.divide(
                a, b,
                out=np.full_like(a, 1e6),
                where=np.abs(b) > 1e-8
            )

    return np.nan_to_num(
        result,
        nan=1e6,
        posinf=1e6,
        neginf=-1e6
    )


# ==================================================
# STEP 7: FITNESS FUNCTION
# ==================================================

def fitness(chromosome):

    tree = decode(chromosome)

    pred = evaluate(tree, X_train)

    mse = np.mean((y_train - pred)**2)

    if not np.isfinite(mse):
        return 1e12

    return float(mse)


# ==================================================
# STEP 8: REINFORCEMENT LEARNING AGENT
# ==================================================

class RLAgent:

    def __init__(self):

        self.Q = np.zeros((2, len(MUTATION_RATES)))

        self.alpha = 0.2
        self.gamma = 0.9
        self.epsilon = 0.15

    def select_action(self, state):

        if random.random() < self.epsilon:
            return random.randrange(len(MUTATION_RATES))

        return int(np.argmax(self.Q[state]))

    def update(self, state, action, reward, next_state):

        self.Q[state, action] += self.alpha * (
            reward +
            self.gamma * np.max(self.Q[next_state]) -
            self.Q[state, action]
        )


# ==================================================
# STEP 9: SELECTION
# ==================================================

def selection(population, scores):

    candidates = random.sample(
        range(len(population)), 3
    )

    winner = min(
        candidates,
        key=lambda i: scores[i]
    )

    return population[winner].copy()


# ==================================================
# STEP 10: CROSSOVER
# ==================================================

def crossover(p1, p2):

    point = random.randint(1, LENGTH - 1)

    c1 = p1[:point] + p2[point:]
    c2 = p2[:point] + p1[point:]

    return c1, c2


# ==================================================
# STEP 11: MUTATION
# ==================================================

def mutate(chromosome, rate):

    child = chromosome.copy()

    for i in range(LENGTH):

        if random.random() < rate:

            if i < HEAD:
                child[i] = random.choice(HEAD_SYMBOLS)

            else:
                child[i] = random.choice(TERMINALS)

    return child


# ==================================================
# STEP 12: RL-GEP OPTIMIZATION
# ==================================================

def run_RL_GEP():

    population = initialize_population()

    agent = RLAgent()

    best_solution = None
    best_fitness = float('inf')

    previous_best = float('inf')
    stagnation = 0

    history = []
    mutation_history = []

    for generation in range(GENERATIONS):

        scores = [
            fitness(c)
            for c in population
        ]

        idx = int(np.argmin(scores))

        if scores[idx] < best_fitness:

            best_fitness = scores[idx]
            best_solution = population[idx].copy()

        state = 1 if stagnation >= 5 else 0

        action = agent.select_action(state)

        mutation_rate = MUTATION_RATES[action]

        new_population = [
            best_solution.copy()
        ]

        while len(new_population) < POP_SIZE:

            p1 = selection(population, scores)
            p2 = selection(population, scores)

            c1, c2 = crossover(p1, p2)

            c1 = mutate(c1, mutation_rate)
            c2 = mutate(c2, mutation_rate)

            new_population.append(c1)

            if len(new_population) < POP_SIZE:
                new_population.append(c2)

        population = new_population

        new_scores = [
            fitness(c)
            for c in population
        ]

        new_best = min(new_scores)

        reward = (
            previous_best - new_best
        ) / (abs(previous_best) + 1e-8)

        reward = float(np.clip(reward, -1, 1))

        if new_best < previous_best - 1e-10:
            stagnation = 0
        else:
            stagnation += 1

        next_state = 1 if stagnation >= 5 else 0

        agent.update(
            state,
            action,
            reward,
            next_state
        )

        previous_best = new_best

        history.append(best_fitness)
        mutation_history.append(mutation_rate)

        print(
            f"Generation {generation+1}: "
            f"Fitness={best_fitness:.6f}, "
            f"Mutation={mutation_rate}"
        )

    return best_solution, history, mutation_history, agent


# ==================================================
# STEP 13: EXECUTION
# ==================================================

best, history, mutation_history, agent = run_RL_GEP()

best_tree = decode(best)


# ==================================================
# STEP 14: DISPLAY EQUATION
# ==================================================

def expression_string(tree):

    if isinstance(tree, str):
        return tree

    op, left, right = tree

    return (
        "(" + expression_string(left) +
        " " + op + " " +
        expression_string(right) + ")"
    )


print("\n===== FINAL EQUATION =====")

print(expression_string(best_tree))


# ==================================================
# STEP 15: PREDICTION
# ==================================================

predictions = evaluate(best_tree, X_test)


# ==================================================
# STEP 16: PERFORMANCE METRICS (MANUAL)
# ==================================================

mse = np.mean((y_test - predictions)**2)

rmse = np.sqrt(mse)

ss_res = np.sum((y_test - predictions)**2)

ss_tot = np.sum((y_test - np.mean(y_test))**2)

r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')

print("\n===== PERFORMANCE RESULTS =====")

print("MSE:", mse)

print("RMSE:", rmse)

print("R2 SCORE:", r2)


# ==================================================
# STEP 17: VISUALIZATION
# ==================================================

order = np.argsort(X_test)

plt.figure(figsize=(14, 5))

plt.subplot(1, 3, 1)

plt.plot(history)

plt.title("RL-GEP Convergence")

plt.xlabel("Generation")

plt.ylabel("Fitness")

plt.grid()


plt.subplot(1, 3, 2)

plt.scatter(X_test, y_test, label="Actual")

plt.plot(
    X_test[order],
    predictions[order],
    color="red",
    label="Predicted"
)

plt.title("Actual vs Predicted")

plt.legend()

plt.grid()


plt.subplot(1, 3, 3)

plt.plot(mutation_history)

plt.title("RL Adaptive Mutation")

plt.xlabel("Generation")

plt.ylabel("Mutation Rate")

plt.grid()

plt.tight_layout()

plt.show()


# ==================================================
# STEP 18: DISPLAY Q TABLE
# ==================================================

print("\nFINAL Q TABLE")

print(agent.Q)

print("\nRL-GEP COMPLETED")
