from src import experiments, explore, figures, groups, interpret, report
from src.config import RESULTS
from src.data import load_split


def main():
    RESULTS.mkdir(exist_ok=True)
    explore.run()
    train, test = load_split()
    model_name, test_predicted = experiments.run(train, test)
    print(f"Chosen by cross-validation: {model_name}")
    interpret.run(model_name, train)
    groups.run(model_name, train, test, test_predicted)
    figures.run()
    report.run()


if __name__ == "__main__":
    main()
