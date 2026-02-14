from model_utils import (
    load_data, preprocess_data,
    split_data, train_model, evaluate_model,
    plot_all_results
)


def main():
    print("Loading dataset...")
    df = load_data("data/creditcard.csv")

    print("Preprocessing data...")
    X, y = preprocess_data(df)

    print("Splitting data...")
    X_train, X_test, y_train, y_test = split_data(X, y)

    print("Training Random Forest model...")
    model = train_model(X_train, y_train)

    print("Evaluating model...")
    results = evaluate_model(model, X_test, y_test)

    plot_all_results(df, model, X, results["Confusion Matrix"])

    print("\nModel Performance:")
    for key, value in results.items():
        print(f"{key}: \n{value}\n")


if __name__ == "__main__":
    main()
