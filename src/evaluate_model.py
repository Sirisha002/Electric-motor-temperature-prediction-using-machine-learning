import joblib
from sklearn.metrics import mean_absolute_error, r2_score
from data_preprocessing import load_and_preprocess_data

def evaluate():
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data(
        "data/motor_data.csv"
    )

    model = joblib.load("models/model.pkl")
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("MAE:", mae)
    print("R2 Score:", r2)

if __name__ == "__main__":
    evaluate()
