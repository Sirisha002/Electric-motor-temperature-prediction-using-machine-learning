import joblib
from sklearn.ensemble import RandomForestRegressor
from data_preprocessing import load_and_preprocess_data

def train():
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data(
        "data/motor_data.csv"
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    joblib.dump(model, "models/model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    print("Model trained and saved successfully!")

if __name__ == "__main__":
    train()
