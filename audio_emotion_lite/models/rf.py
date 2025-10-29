from sklearn.ensemble import RandomForestClassifier


def build_random_forest(n_estimators: int = 200, random_state: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
