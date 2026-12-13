import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
POPULATION = 30
GENERATIONS = 50
ELITES = 2
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.05


def load_data():
    data = pd.read_csv(BASE / 'data.csv')
    data = data.drop(columns=['id'], errors='ignore').dropna(axis=1, how='all')
    y = data.pop('diagnosis').map({'B': 0, 'M': 1}).to_numpy()
    if data.isna().any().any() or pd.isna(y).any():
        raise ValueError('Unexpected missing values or labels in data.csv')
    return data, y


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def make_fitness(X, y, folds):
    cache = {}
    def fitness(chromosome):
        mask = np.asarray(chromosome, dtype=bool)
        if not mask.any():
            return 0.0
        key = tuple(mask)
        if key not in cache:
            score = cross_val_score(model(), X[:, mask], y, cv=folds, scoring='accuracy').mean()
            cache[key] = 0.95 * score + 0.05 * (1 - mask.mean())
        return cache[key]
    return fitness


def initial_population(rng, n):
    pop = rng.integers(0, 2, size=(POPULATION, n))
    pop[0] = 1
    return pop


def selection(pop, scores, rng):
    candidates = rng.choice(len(pop), size=3, replace=False)
    return pop[candidates[np.argmax(scores[candidates])]].copy()


def crossover(a, b, rng):
    if rng.random() >= CROSSOVER_RATE:
        return a.copy(), b.copy()
    point = rng.integers(1, len(a))
    return np.r_[a[:point], b[point:]], np.r_[b[:point], a[point:]]


def mutation(child, rng):
    flips = rng.random(len(child)) < MUTATION_RATE
    child[flips] = 1 - child[flips]
    return child


def ga_scratch(fitness, n, seed, progress=None):
    rng = np.random.default_rng(seed)
    pop = initial_population(rng, n)
    history = []
    for generation in range(GENERATIONS + 1):
        scores = np.array([fitness(c) for c in pop])
        best = np.argmax(scores)
        history.append(float(scores[best]))
        if progress:
            progress(generation, history[-1], pop[best])
        if generation == GENERATIONS:
            return pop[best].astype(bool), history
        # Preserve the best chromosomes before producing offspring.
        next_pop = [c.copy() for c in pop[np.argsort(scores)[-ELITES:]]]
        while len(next_pop) < POPULATION:
            a = selection(pop, scores, rng)
            b = selection(pop, scores, rng)
            for child in crossover(a, b, rng):
                next_pop.append(mutation(child, rng))
                if len(next_pop) == POPULATION:
                    break
        pop = np.array(next_pop)


def ga_library(fitness, n, seed, progress=None):
    import pygad
    def score(ga, solution, index):
        return fitness(solution)
    # PyGAD's random mutation can reselect the current value; use exact bit flips.
    def bit_flip(offspring, ga):
        flips = np.random.random(offspring.shape) < MUTATION_RATE
        offspring[flips] = 1 - offspring[flips]
        return offspring
    def on_generation(ga):
        if progress:
            solution, value, _ = ga.best_solution(ga.last_generation_fitness)
            progress(ga.generations_completed, float(value), solution)
    ga = pygad.GA(num_generations=GENERATIONS, num_parents_mating=POPULATION - ELITES,
                  initial_population=initial_population(np.random.default_rng(seed), n),
                  fitness_func=score, gene_type=int, gene_space=[0, 1],
                  parent_selection_type='tournament', K_tournament=3,
                  crossover_type='single_point', crossover_probability=CROSSOVER_RATE,
                  mutation_type=bit_flip, keep_elitism=ELITES,
                  random_seed=seed, on_generation=on_generation)
    ga.run()
    solution, _, _ = ga.best_solution()
    return np.asarray(solution, dtype=bool), list(map(float, ga.best_solutions_fitness))


def evaluate(name, mask, X_train, X_test, y_train, y_test, search_time, fitness, names):
    clf = model()
    start = perf_counter()
    clf.fit(X_train[:, mask], y_train)
    train_time = perf_counter() - start
    start = perf_counter()
    for _ in range(100):
        pred = clf.predict(X_test[:, mask])
    predict_time = (perf_counter() - start) / 100
    return dict(method=name, features=int(mask.sum()), reduction_pct=100 * (1-mask.mean()),
                accuracy=accuracy_score(y_test, pred), precision=precision_score(y_test, pred, zero_division=0),
                recall=recall_score(y_test, pred, zero_division=0), f1=f1_score(y_test, pred, zero_division=0),
                fitness=fitness(mask), selection_seconds=search_time, training_seconds=train_time,
                prediction_ms=1000*predict_time, selected_features='; '.join(names[mask]),
                confusion_matrix=confusion_matrix(y_test, pred, labels=[0,1]).tolist())


def run(seed=42, skip_library=False, progress=None):
    data, y = load_data()
    names = data.columns.to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(data.to_numpy(), y, test_size=.2,
                                                        random_state=42, stratify=y)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X_train, y_train))
    rows, histories = [], {}
    def add(name, mask, elapsed, fitness):
        rows.append(evaluate(name, mask, X_train, X_test, y_train, y_test, elapsed, fitness, names))
    add('All features', np.ones(len(names), dtype=bool), 0, make_fitness(X_train, y_train, folds))
    for name, algorithm in [('GA from scratch', ga_scratch), ('GA with PyGAD', ga_library)]:
        if skip_library and algorithm is ga_library:
            continue
        fitness = make_fitness(X_train, y_train, folds)
        start = perf_counter()
        mask, history = algorithm(fitness, len(names), seed, (lambda g, v, m: progress(name, g, v, m)) if progress else None)
        elapsed = perf_counter() - start
        add(name, mask, elapsed, fitness)
        histories[name] = history
    # Match the scratch GA feature count for the conventional selectors.
    k = rows[1]['features']
    for name, selector in [('SelectKBest', SelectKBest(f_classif, k=k)),
                           ('RFE', RFE(LogisticRegression(max_iter=2000), n_features_to_select=k))]:
        start = perf_counter()
        selector.fit(StandardScaler().fit_transform(X_train), y_train)
        elapsed = perf_counter() - start
        add(name, selector.get_support(), elapsed, make_fitness(X_train, y_train, folds))
    return pd.DataFrame(rows), histories


def save_results(results, histories, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    results.to_csv(folder / 'comparison.csv', index=False)
    pd.DataFrame({k: pd.Series(v) for k, v in histories.items()}).to_csv(folder / 'fitness_history.csv', index_label='generation')
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, history in histories.items():
        ax.plot(range(len(history)), history, label=name)
    ax.set(xlabel='Generation', ylabel='Best fitness', title='GA convergence')
    ax.legend(); fig.tight_layout(); fig.savefig(folder / 'fitness.png', dpi=160); plt.close(fig)
    for metric in ['accuracy', 'features', 'selection_seconds', 'recall']:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(results.method, results[metric]); ax.set_xlabel(metric.replace('_', ' '))
        fig.tight_layout(); fig.savefig(folder / f'{metric}.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--skip-library', action='store_true')
    args = parser.parse_args()
    results, histories = run(args.seed, args.skip_library)
    save_results(results, histories, BASE / ('results_partial' if args.skip_library else 'results'))
    print(results.drop(columns=['selected_features', 'confusion_matrix']).round(4).to_string(index=False))
