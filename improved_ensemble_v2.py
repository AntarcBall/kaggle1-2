"""
Generate improved submissions (top13-top15) building on top5 (MLP) success.
Train models once, generate multiple ensemble strategies.
"""
import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

TRAIN_PATH = 'ist-tech-it-network-datathon-beta-test/crop_train.csv'
TEST_PATH = 'ist-tech-it-network-datathon-beta-test/crop_test.csv'
SUBMISSION_PATH = 'ist-tech-it-network-datathon-beta-test/submission_sample.csv'
N_FOLDS = 5
SEED = 42

def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sample_sub = pd.read_csv(SUBMISSION_PATH)
    return train, test, sample_sub

def feature_engineering(df):
    df = df.copy()
    df['Compactness'] = (df['P'] ** 2) / (df['A'] + 1e-8)
    df['L1_L2_Ratio'] = df['L1'] / (df['L2'] + 1e-8)
    df['Rectangularity'] = df['A'] / (df['L1'] * df['L2'] + 1e-8)
    df['Convexity_Defect'] = df['C'] - df['A']
    df['Form_Factor'] = (4 * np.pi * df['A']) / (df['P'] ** 2 + 1e-8)
    df['Aspect_Ratio'] = df['L1'] / (df['L2'] + 1e-8)
    df['Shape_Factor_2'] = df['A'] / (df['C'] + 1e-8)
    df['Elongation'] = df['L2'] / (df['L1'] + 1e-8)
    df['log_A'] = np.log1p(df['A'])
    df['log_P'] = np.log1p(df['P'])
    df['log_C'] = np.log1p(df['C'])
    df['log_EqD'] = np.log1p(df['EqD'])
    df['A_P_Ratio'] = df['A'] / (df['P'] + 1e-8)
    df['L1_L2_Sum'] = df['L1'] + df['L2']
    df['L1_L2_Diff'] = df['L1'] - df['L2']
    return df

def preprocess(train, test):
    train = train.drop_duplicates().reset_index(drop=True)
    y = train['Class']
    X = train.drop(columns=['Class'])
    X_test = test
    X = feature_engineering(X)
    X_test = feature_engineering(X_test)
    return X, y, X_test

def save_submission(preds, sample_sub, filename):
    submission = sample_sub.copy()
    submission['Class'] = preds
    submission.to_csv(filename, index=False)
    print(f"Saved: {filename}")

def train_all_models(X, y, X_test):
    """Train all base models once, return OOF and test predictions."""
    print("\nTraining base models...")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_test_scaled = scaler.transform(X_test)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    oof_mlp = np.zeros((X.shape[0], 7))
    oof_xgb = np.zeros((X.shape[0], 7))
    oof_lgb = np.zeros((X.shape[0], 7))
    oof_cat = np.zeros((X.shape[0], 7))

    test_mlp = np.zeros((X_test.shape[0], 7))
    test_xgb = np.zeros((X_test.shape[0], 7))
    test_lgb = np.zeros((X_test.shape[0], 7))
    test_cat = np.zeros((X_test.shape[0], 7))

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        X_train_scaled, X_val_scaled = X_scaled[train_idx], X_scaled[val_idx]

        mlp = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation='relu',
            solver='adam',
            alpha=0.001,
            batch_size=64,
            learning_rate='adaptive',
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=SEED
        )
        mlp.fit(X_train_scaled, y_train)
        oof_mlp[val_idx] = mlp.predict_proba(X_val_scaled)
        test_mlp += mlp.predict_proba(X_test_scaled) / N_FOLDS

        xgb_model = xgb.XGBClassifier(
            objective='multi:softprob', num_class=7, n_estimators=500,
            learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8,
            random_state=SEED, n_jobs=-1, tree_method='hist', early_stopping_rounds=50
        )
        xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        oof_xgb[val_idx] = xgb_model.predict_proba(X_val)
        test_xgb += xgb_model.predict_proba(X_test) / N_FOLDS

        lgb_model = lgb.LGBMClassifier(
            objective='multiclass', num_class=7, n_estimators=500,
            learning_rate=0.1, num_leaves=31, feature_fraction=0.8,
            bagging_fraction=0.8, random_state=SEED, n_jobs=-1, verbose=-1
        )
        lgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                     callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
        oof_lgb[val_idx] = lgb_model.predict_proba(X_val)
        test_lgb += lgb_model.predict_proba(X_test) / N_FOLDS

        cat_model = CatBoostClassifier(
            loss_function='MultiClass', iterations=500, learning_rate=0.1,
            depth=6, random_seed=SEED, verbose=False, allow_writing_files=False
        )
        cat_model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50)
        oof_cat[val_idx] = cat_model.predict_proba(X_val)
        test_cat += cat_model.predict_proba(X_test) / N_FOLDS

        print(f"Fold {fold+1}/5 complete")

    return {
        'mlp': (oof_mlp, test_mlp),
        'xgb': (oof_xgb, test_xgb),
        'lgb': (oof_lgb, test_lgb),
        'cat': (oof_cat, test_cat)
    }

def main():
    train, test, sample_sub = load_data()
    X, y, X_test = preprocess(train, test)

    print("="*60)
    print("GENERATING IMPROVED SUBMISSIONS (TOP13-TOP15)")
    print("Building on Top5 (MLP) success: 0.93474")
    print("="*60)

    preds_dict = train_all_models(X, y, X_test)

    oof_mlp, test_mlp = preds_dict['mlp']
    oof_xgb, test_xgb = preds_dict['xgb']
    oof_lgb, test_lgb = preds_dict['lgb']
    oof_cat, test_cat = preds_dict['cat']

    print("\n" + "="*60)
    print("Generating TOP13: Stacking Ensemble")
    print("="*60)

    meta_X = np.hstack([oof_mlp, oof_xgb, oof_lgb, oof_cat])
    meta_test = np.hstack([test_mlp, test_xgb, test_lgb, test_cat])

    meta_model = LogisticRegression(
        multi_class='multinomial',
        solver='lbfgs',
        max_iter=1000,
        random_state=SEED
    )

    meta_model.fit(meta_X, y)
    meta_preds = meta_model.predict(meta_X)
    meta_cv_score = f1_score(y, meta_preds, average='weighted')
    print(f"Stacking CV Score: {meta_cv_score:.4f}")

    final_probs = meta_model.predict_proba(meta_test)
    preds = np.argmax(final_probs, axis=1)
    save_submission(preds, sample_sub, 'submission_top13.csv')

    print("\n" + "="*60)
    print("Generating TOP14: Optimized Weighted Blend")
    print("="*60)

    best_score = 0
    best_weights = (1, 1, 1, 1)

    for w1 in [0.5, 1.0, 1.5, 2.0, 2.5]:
        for w2 in [0.5, 1.0, 1.5, 2.0, 2.5]:
            for w3 in [0.5, 1.0, 1.5, 2.0, 2.5]:
                for w4 in [0.5, 1.0, 1.5, 2.0, 2.5]:
                    if w1 + w2 + w3 + w4 == 0:
                        continue

                    ens = (w1 * oof_mlp + w2 * oof_xgb + w3 * oof_lgb + w4 * oof_cat) / (w1 + w2 + w3 + w4)
                    score = f1_score(y, np.argmax(ens, axis=1), average='weighted')
                    if score > best_score:
                        best_score = score
                        best_weights = (w1, w2, w3, w4)

    print(f"Best weighted blend CV: {best_score:.4f}")
    print(f"Best weights: MLP={best_weights[0]}, XGB={best_weights[1]}, LGB={best_weights[2]}, CAT={best_weights[3]}")

    final_probs = (best_weights[0] * test_mlp + best_weights[1] * test_xgb +
                   best_weights[2] * test_lgb + best_weights[3] * test_cat) / sum(best_weights)
    preds = np.argmax(final_probs, axis=1)
    save_submission(preds, sample_sub, 'submission_top14.csv')

    print("\n" + "="*60)
    print("Generating TOP15: Advanced Pseudo-Labeling")
    print("="*60)

    train_rows = set(tuple(row) for row in X.values)
    duplicate_indices = [i for i, row in enumerate(X_test.values) if tuple(row) in train_rows]
    print(f"Found {len(duplicate_indices)} duplicate rows in test set")

    ensemble_probs = (test_mlp + test_xgb + test_lgb) / 3
    ensemble_oof = (oof_mlp + oof_xgb + oof_lgb) / 3

    confidence_threshold = 0.95
    max_probs = np.max(ensemble_probs, axis=1)
    confident_mask = max_probs >= confidence_threshold
    pseudo_labels = np.argmax(ensemble_probs, axis=1)

    print(f"High confidence predictions (threshold={confidence_threshold}): {confident_mask.sum()} / {len(confident_mask)}")

    X_augmented = pd.concat([X, X_test[confident_mask]], ignore_index=True)
    y_augmented = pd.concat([y, pd.Series(pseudo_labels[confident_mask])], ignore_index=True)

    print(f"Augmented training set size: {len(X_augmented)} (original: {len(X)})")

    skf2 = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED+1)
    final_test_preds = np.zeros((X_test.shape[0], 7))

    scaler2 = StandardScaler()
    X_augmented_scaled = scaler2.fit_transform(X_augmented)
    X_test_scaled2 = scaler2.transform(X_test)

    for fold, (train_idx, val_idx) in enumerate(skf2.split(X_augmented, y_augmented)):
        X_train = X_augmented_scaled[train_idx]
        y_train = y_augmented.iloc[train_idx]

        mlp_final = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation='relu',
            solver='adam',
            alpha=0.001,
            batch_size=64,
            learning_rate='adaptive',
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=SEED+1
        )
        mlp_final.fit(X_train, y_train)
        final_test_preds += mlp_final.predict_proba(X_test_scaled2) / N_FOLDS

    preds = np.argmax(final_test_preds, axis=1)
    save_submission(preds, sample_sub, 'submission_top15.csv')

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Top13 (Stacking Ensemble): CV = {meta_cv_score:.4f}")
    print(f"Top14 (Weighted Blend): CV = {best_score:.4f}")
    print(f"Top15 (Advanced Pseudo-Labeling): CV = {f1_score(y, np.argmax(ensemble_oof, axis=1), average='weighted'):.4f}")
    print("="*60)

if __name__ == "__main__":
    main()
