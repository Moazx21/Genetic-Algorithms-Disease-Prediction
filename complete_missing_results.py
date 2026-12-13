"""Run only PyGAD and preserve the original four benchmark rows."""
import csv
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from project import BASE, load_data, make_fitness, ga_library, evaluate, save_results


def main():
    source = BASE / 'results_partial'
    target = BASE / 'results'
    old = pd.read_csv(source / 'comparison.csv')
    hist = pd.read_csv(source / 'fitness_history.csv', index_col='generation')
    assert list(old.method) == ['All features', 'GA from scratch', 'SelectKBest', 'RFE']
    data, y = load_data()
    names = data.columns.to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(data.to_numpy(), y, test_size=.2, random_state=42, stratify=y)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X_train, y_train))
    fitness = make_fitness(X_train, y_train, folds)
    start = perf_counter()
    mask, history = ga_library(fitness, len(names), 42)
    elapsed = perf_counter() - start
    row = evaluate('GA with PyGAD', mask, X_train, X_test, y_train, y_test, elapsed, fitness, names)
    assert len(history) == len(hist), 'Unexpected PyGAD history length; inspect before merging.'
    combined = pd.concat([old.iloc[:2], pd.DataFrame([row]), old.iloc[2:]], ignore_index=True)
    histories = {col: hist[col].tolist() for col in hist.columns}
    histories['GA with PyGAD'] = history
    save_results(combined, histories, target)
    # Preserve the exact original CSV text for all existing rows and fitness values.
    original = (source / 'comparison.csv').read_bytes().splitlines(keepends=True)
    import io
    buf = io.StringIO(newline='')
    csv.writer(buf, lineterminator='\n').writerow([row[col] for col in old.columns])
    (target / 'comparison.csv').write_bytes(b''.join(original[:3]) + buf.getvalue().encode() + b''.join(original[3:]))
    original_hist = (source / 'fitness_history.csv').read_text().splitlines()
    (target / 'fitness_history.csv').write_text(original_hist[0] + ',GA with PyGAD\n' + ''.join(f'{line},{value}\n' for line, value in zip(original_hist[1:], history)))
    print(combined[['method','features','accuracy','recall','f1']].to_string(index=False))
    print('Done. Original results_partial files are unchanged. Runtime comparisons across machines are not controlled.')


if __name__ == '__main__':
    main()
