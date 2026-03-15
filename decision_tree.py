
#Date: 2026-03-14
#Class: ICS 178
#Decision Tree Classifier

import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt


train=pd.read_csv('train_data.csv')
val=pd.read_csv('val_data.csv')
test=pd.read_csv('test_data.csv')
cols_to_ignore = ['encounter_id', 'patient_nbr', ]
target = 'readmitted'
random_state = 2026

X_train = train.drop(columns=cols_to_ignore + [target])
y_train = train[target]
X_val = val.drop(columns=cols_to_ignore + [target])
y_val = val[target]
X_test = test.drop(columns=cols_to_ignore + [target])
y_test = test[target]
results = []
#Parameters Set #1
depths = [5, 10, 15, 20, 25, 30]
min_samples = [5, 10, 15, 20, 25, 30]
max_leaves = [10, 50, 100, 500, None]

"""
for depth in depths:
    for min_sample in min_samples:
        for max_leaf in max_leaves:
            model = DecisionTreeClassifier(max_depth=depth, min_samples_split=min_sample, max_leaf_nodes=max_leaf, random_state=random_state)
            model.fit(X_train, y_train)
            t_acc = model.score(X_train, y_train)
            v_acc = model.score(X_val, y_val)
            print(f"Train Accuracy: {t_acc:.4f}, Validation Accuracy: {v_acc:.4f}")
            results.append((depth, min_sample, max_leaf, t_acc, v_acc))

df_results = pd.DataFrame(results, columns=['max_depth', 'min_samples_split', 'max_leaf_nodes', 'train_acc', 'val_acc'])
print(df_results.sort_values(by='val_acc', ascending=False).head(10))
"""
best_model= DecisionTreeClassifier(max_depth=10, min_samples_split=10,max_leaf_nodes=100, random_state=2026)
best_model.fit(X_train, y_train)
feat_importances = pd.Series(best_model.feature_importances_, index=X_train.columns)
t_acc = best_model.score(X_train, y_train)
v_acc = best_model.score(X_val, y_val)
test_acc = best_model.score(X_test, y_test)
print(f"Train Accuracy: {t_acc:.4f}, Validation Accuracy: {v_acc:.4f}, Test Accuracy: {test_acc:.4f}")


train_errors = []
val_errors = []
test_errors = []
for depth in depths:
    model = DecisionTreeClassifier(max_depth=depth, min_samples_split=10, max_leaf_nodes=100, random_state=2026)
    model.fit(X_train, y_train)
    train_errors.append(1 - model.score(X_train, y_train))
    val_errors.append(1 - model.score(X_val, y_val))
    test_errors.append(1 - model.score(X_test, y_test))
plt.figure(figsize=(10, 6))
plt.plot(depths, train_errors, label='Train Error', marker='o')
plt.plot(depths, val_errors, label='Validation Error', marker='o')
plt.plot(depths, test_errors, label='Test Error', marker='o')
plt.xlabel('Max Depth')
plt.ylabel('Error Rate')
plt.legend()
plt.title('Error Rates vs Max Depth for Decision Tree')
plt.savefig('error_rates_decision_tree.png')

plt.figure(figsize=(10, 6))
feat_importances.nlargest(10).plot(kind='barh', color='blue')
plt.xlabel('Feature Importance')
plt.title('Top 10 Feature Importances in Decision Tree')
plt.savefig('feature_importances_decision_tree.png')


